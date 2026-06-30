import math
import torch.nn as nn
import pytorch3d.transforms as pytorch3d_transforms
import dgl.geometry as dgl_geo
from einops import rearrange

from E3Flow.model.equiformer_v2.gaussian_rbf import GaussianRadialBasisLayer, \
    GaussianRadialBasisLayerFiniteCutoff
from E3Flow.model.equiformer_v2.edge_rot_mat import init_edge_rot_mat2
from E3Flow.model.equiformer_v2.layer_norm import get_normalization_layer
from E3Flow.model.equiformer_v2.so3 import (
    CoefficientMappingModule,
    SO3_Embedding,
    SO3_Grid,
    SO3_Rotation,
    SO3_LinearV2
)
from E3Flow.model.equiformer_v2.module_list import ModuleListInfo
from E3Flow.model.equiformer_v2.radial_function import RadialFunction
from E3Flow.model.equiformer_v2.equiformerv2_block import (
    TransBlock, FeedForwardNetwork,
)
from E3Flow.model.equiformer_v2.se3_transformation import rot_pcd
from E3Flow.model.equiformer_v2.connectivity import RadiusGraph, FpsPool, AdaptiveOriginPool, FpsKnnPool
import torch
import numpy as np
import einops
from robomimic.models.base_nets import SpatialSoftmax
from torchvision import models as vision_models
# from cvnets.models.vision_transformers.mobilevit import mobilevit_xxs
import E3Flow.model.vision.crop_randomizer as dmvc
from E3Flow.model.equiformer_v2.layer_norm import get_normalization_layer
from E3Flow.model.equiformer_v2.activation import SeparableS2Activation

debug = False

class Identity(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super(Identity, self).__init__()

    def forward(self, x):
        return x

class InHandEncoder(torch.nn.Module):
    def __init__(self, out_size):
        super().__init__()
        net = vision_models.resnet18(norm_layer=Identity)
        self.resnet = torch.nn.Sequential(*(list(net.children())[:-2]))
        self.spatial_softmax = SpatialSoftmax([512, 3, 3], num_kp=out_size//2)

    def forward(self, ih):
        batch_size = ih.shape[0]
        return self.spatial_softmax(self.resnet(ih)).reshape(batch_size, -1)

class CrossModalAttentionFusion(nn.Module):
    def __init__(self, img_dim=64, pcd_scalar_dim=128, output_dim=128):
        super().__init__()
        self.img_to_query = nn.Sequential(
            nn.Linear(img_dim, pcd_scalar_dim),
            nn.ReLU(),
            nn.Linear(pcd_scalar_dim, pcd_scalar_dim)
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=pcd_scalar_dim,
            num_heads=4,
            batch_first=True
        )
        self.gate = nn.Sequential(
            nn.Linear(img_dim + pcd_scalar_dim, pcd_scalar_dim),
            nn.Sigmoid()
        )
        self.output_proj = nn.Linear(pcd_scalar_dim * 2, output_dim)
        
    def forward(self, pcd_feat, img_feat):
        """
        Args:
            pcd_feat: (B, irrep_dim, pcd_dim) 
            img_feat: (B, img_dim) 
        Returns:
            fused_pcd_feat: (B, irrep_dim, output_dim) 
        """
        B, irrep_dim, pcd_dim = pcd_feat.shape
        
        pcd_scalar_feat = pcd_feat[:, 0, :]     
        pcd_higher_order_feat = pcd_feat[:, 1:, :] 
        img_query = self.img_to_query(img_feat).unsqueeze(1)  
        pcd_kv = pcd_scalar_feat.unsqueeze(1) 
        attn_out, _ = self.attn(
            query=img_query, 
            key=pcd_kv,      
            value=pcd_kv
        ) 
        
        gate_input = torch.cat([img_feat, pcd_scalar_feat], dim=-1)
        gate_weight = self.gate(gate_input).unsqueeze(1) 
        
        fused_scalar = gate_weight * attn_out + (1 - gate_weight) * pcd_kv 
        
        concat_scalar = torch.cat([fused_scalar.squeeze(1), pcd_scalar_feat], dim=-1) 
        output_scalar = self.output_proj(concat_scalar).unsqueeze(1) 
                  
        fused_pcd_feat = torch.cat([output_scalar, pcd_higher_order_feat], dim=1)
        return fused_pcd_feat


class EquiFormerHybridfusionEnc(nn.Module):

    def __init__(
            self,
            c_dim=64,  
            max_neighbors=(16, 16, 16, 16),  
            max_radius=(0.05, 0.2, 0.8, 3),  
            
            pool_ratio=(0.25, 0.25, 0.25),  
            sphere_channels=(16, 32, 64, 128),  
            attn_hidden_channels=(32, 64, 128, 256),  
            attn_alpha_channels=(8, 16, 32, 64),  
            attn_value_channels=(4, 8, 16, 32),  
            ffn_hidden_channels=(32, 64, 128, 256),  
            edge_channels=(16, 32, 64, 128),  
            num_distance_basis=(64, 64, 64, 64),  
            num_heads=4,  
            pcd_noise=0,  
            norm_type='rms_norm_sh',  
            deterministic=False,  
            lmax=2,  
            mmax=2,  
            norm=True,  
            grid_resolution=12,  
            use_m_share_rad=False,  
            distance_function="gaussian_soft",  
            use_attn_renorm=True,  
            use_grid_mlp=False,  
            use_sep_s2_act=True,  
            alpha_drop=0.1,  
            drop_path_rate=0.,  
            proj_drop=0.1,  
            weight_init='normal',  
            pool_method='fpsknn',  
            n_cam=1,  
            n_proprio=1  
    ):
        super().__init__()
        
        
        assert len(max_neighbors) == len(sphere_channels)
        self.max_neighbors = max_neighbors
        self.pool_ratio = pool_ratio
        self.sphere_channels = sphere_channels
        self.sphere_channels += (c_dim,)  
        self.c_dim = c_dim
        self.pcd_noise = pcd_noise
        self.attn_hidden_channels = attn_hidden_channels
        self.num_heads = num_heads
        self.attn_alpha_channels = attn_alpha_channels
        self.attn_value_channels = attn_value_channels
        self.ffn_hidden_channels = ffn_hidden_channels
        self.norm_type = norm_type
        self.lmax_list = [lmax, ]  
        self.mmax_list = [mmax, ]  
        self.grid_resolution = grid_resolution
        self.edge_channels = edge_channels
        self.use_m_share_rad = use_m_share_rad
        self.distance_function = distance_function
        self.num_distance_basis = num_distance_basis
        self.use_attn_renorm = use_attn_renorm
        self.use_grid_mlp = use_grid_mlp
        self.use_sep_s2_act = use_sep_s2_act
        self.alpha_drop = alpha_drop
        self.drop_path_rate = drop_path_rate
        self.proj_drop = proj_drop
        self.weight_init = weight_init
        assert self.weight_init in ['normal', 'uniform']
        self.max_radius = max_radius
        print('GNN graph radius', self.max_radius)

        self.deterministic = deterministic
        self.device = torch.cuda.current_device()
        self.n_scales = len(self.max_radius)  
        self.num_resolutions = len(self.lmax_list)  
        self.pcd_channels = 3  
        self.sphere_channels_all = self.num_resolutions * self.sphere_channels[0]

        self.n_cam = n_cam
        self.n_proprio = n_proprio

        self.enc_ih = InHandEncoder(64).to(self.device)

        assert self.distance_function in ['gaussian', 'gaussian_soft']


        self.SO3_rotation = nn.ModuleList()
        for i in range(self.num_resolutions):
            self.SO3_rotation.append(SO3_Rotation(self.lmax_list[i]))

        self.mappingReduced = CoefficientMappingModule(self.lmax_list, self.mmax_list)

        self.SO3_grid = ModuleListInfo('({}, {})'.format(max(self.lmax_list), max(self.lmax_list)))
        for l in range(max(self.lmax_list) + 1):
            SO3_m_grid = nn.ModuleList()
            for m in range(max(self.lmax_list) + 1):
                SO3_m_grid.append(
                    SO3_Grid(
                        l,
                        m,
                        resolution=self.grid_resolution,
                        normalization='component'
                    )
                )
            self.SO3_grid.append(SO3_m_grid)

        self.down_blocks = torch.nn.ModuleList()
        for n in range(len(self.max_neighbors)):
            edge_channels_list = [int(self.num_distance_basis[n])] + [self.edge_channels[n]] * 2

            block = torch.nn.ModuleDict()
            
            if n != len(self.max_neighbors) - 1:
                
                if pool_method == 'fps':
                    block['pool'] = FpsPool(ratio=self.pool_ratio[n], random_start=not self.deterministic,
                                            r=self.max_radius[n], max_num_neighbors=self.max_neighbors[n])
                elif pool_method == 'fpsknn':
                    block['pool'] = FpsKnnPool(ratio=self.pool_ratio[n], random_start=not self.deterministic,
                                               r=3, max_num_neighbors=self.max_neighbors[n])
            else:
                
                block['pool'] = AdaptiveOriginPool(random_start=not self.deterministic,
                                                   r=self.max_radius[n], max_num_neighbors=self.max_neighbors[n])

            
            if self.distance_function == 'gaussian':
                block['distance_expansion'] = GaussianRadialBasisLayer(num_basis=self.num_distance_basis[n],
                                                                       cutoff=self.max_radius[n])
            elif self.distance_function == 'gaussian_soft':
                block['distance_expansion'] = GaussianRadialBasisLayerFiniteCutoff(num_basis=self.num_distance_basis[n],
                                                                                   cutoff=self.max_radius[n] * 0.99)
            else:
                raise ValueError

            if debug:
                print('down block {}, {}->{} channels'.format(n, self.sphere_channels[n],
                                                              self.sphere_channels[n+1]))
            
            block['transblock'] = TransBlock(
                sphere_channels=self.sphere_channels[n],
                attn_hidden_channels=self.attn_hidden_channels[n],
                num_heads=self.num_heads,
                attn_alpha_channels=self.attn_alpha_channels[n],
                attn_value_channels=self.attn_value_channels[n],
                ffn_hidden_channels=self.ffn_hidden_channels[n],
                output_channels=self.sphere_channels[n+1],
                lmax_list=self.lmax_list,
                mmax_list=self.mmax_list,
                SO3_rotation=self.SO3_rotation,
                mappingReduced=self.mappingReduced,
                SO3_grid=self.SO3_grid,
                edge_channels_list=edge_channels_list,
                use_m_share_rad=self.use_m_share_rad,
                use_attn_renorm=self.use_attn_renorm,
                use_grid_mlp=self.use_grid_mlp,
                use_sep_s2_act=self.use_sep_s2_act,
                norm_type=self.norm_type,
                alpha_drop=self.alpha_drop,
                drop_path_rate=self.drop_path_rate,
                proj_drop=self.proj_drop
            )

            self.down_blocks.append(block)

        if norm:
            self.norm = get_normalization_layer(self.norm_type, lmax=max(self.lmax_list),
                                                num_channels=self.sphere_channels[-1])
        else:
            self.norm = None

        self.apply(self._init_weights)
        self.apply(self._uniform_init_rad_func_linear_weights)

        self.type0_linear = nn.Linear(self.pcd_channels, self.sphere_channels_all, bias=True)
        
        self.enc_ih = InHandEncoder(64).to(self.device)
        self.crop_randomizer = dmvc.CropRandomizer(
            input_shape=(3, 84, 84),
            crop_height=76,
            crop_width=76,
        )
        self.fusion = CrossModalAttentionFusion(        
                                img_dim=64,
                                pcd_scalar_dim=128,
                                # irrep_dim=9,
                                output_dim=128
                            ).to(self.device)

    def forward(self, nobs, sanitycheck=False, return_features=False):
        pc = nobs["point_cloud"]
        pc = pc[self.n_proprio-1::self.n_proprio, ...]
        
        if self.pcd_noise > 0:
            for tries in range(100):
                
                trans_noise = torch.rand_like(pc[..., :3].repeat(4, 1, 1))
                trans_noise -= 0.5
                trans_noise *= 2 * self.pcd_noise
                
                insider = trans_noise.norm(dim=-1, p=2) < self.pcd_noise
                trans_noise = trans_noise[insider[:, 0]]
                if trans_noise.shape[0] > pc.shape[0]:
                    trans_noise = trans_noise[:pc.shape[0]]
                    pc[..., :3] += trans_noise
                    break
            if tries == 99:
                raise Exception('Can not find valid PCD noise, tried={} times'.format(tries))

        
        ee_quat_xyzw = nobs["robot0_eef_quat"]  # [(b t) 4]
        ee_q = nobs["robot0_gripper_qpos"]  # [(b t) 2]
        ee_q = rearrange(ee_q, '(b t) n -> b (n t)', t=self.n_proprio)
        ee_pose = nobs["robot0_eef_pos"]  # [(b t) 3]
        ee_pose = rearrange(ee_pose, '(b t) d -> b d t', t=self.n_proprio).clone()
        
        
        batch_size, num_points, _ = pc.shape
        xyzrgb = rearrange(pc, "b npts d -> (b npts) d")
        
        ee_rot_vec = pytorch3d_transforms.quaternion_to_matrix(ee_quat_xyzw[:, (3, 0, 1, 2)])
        ee_rot_vec = rearrange(ee_rot_vec, "(b t) c d -> b c (t d)", t=self.n_proprio)
        
        eye_in_hand_image = nobs["robot0_eye_in_hand_image"][self.n_proprio-1::self.n_proprio, ...]
        eye_in_hand_image = self.crop_randomizer(eye_in_hand_image)


        self.dtype = xyzrgb.dtype
        self.device = xyzrgb.device
        node_coord = xyzrgb[..., :3]  # (b npts, 3)
        total_points = node_coord.shape[0]
        node_feature = xyzrgb[..., 3:]  
        batch = torch.arange(0, batch_size).repeat_interleave(num_points).to(self.device)

        node_src = None
        node_dst = None
        
        for n, block in enumerate(self.down_blocks):
            pool_graph = block['pool'](node_coord_src=node_coord, batch_src=batch)
            node_coord_dst, edge_src, edge_dst, degree, batch_dst, node_idx = pool_graph

            edge_vec = node_coord.index_select(0, edge_src) - node_coord_dst.index_select(0, edge_dst)
            if not self.deterministic:
                edge_vec += (torch.rand_like(edge_vec) - 0.5) * 1e-6
            edge_vec = edge_vec.detach()
            edge_length = torch.norm(edge_vec, dim=-1).detach()
            
        
            try:
                edge_length.min()
            except:
                print('Error: no valid edge, consider increase max_radius at level ', n)
                print(edge_length)

            
            edge_rot_mat = self._init_edge_rot_mat(edge_vec)

            
            for i in range(self.num_resolutions):
                self.SO3_rotation[i].set_wigner(edge_rot_mat)

            
            if node_src is None:
                node_src = SO3_Embedding(
                    total_points,
                    self.lmax_list,
                    self.sphere_channels[n],
                    self.device,
                    self.dtype,
                )

                offset_res = 0
                offset = 0
                for i in range(self.num_resolutions):
                    if self.num_resolutions == 1:
                        node_src.embedding[:, offset_res, :] = self.type0_linear(node_feature)
                    else:
                        node_src.embedding[:, offset_res, :] = self.type0_linear(node_feature)[:,
                                                               offset: offset + self.sphere_channels[0]]
                    offset = offset + self.sphere_channels[0]
                    offset_res = offset_res + int((self.lmax_list[i] + 1) ** 2)

            
            edge_attr = block['distance_expansion'](edge_length)
            
        
            node_dst = SO3_Embedding(
                batch_size,
                self.lmax_list,
                self.sphere_channels[n],
                self.device,
                self.dtype,
            )
            
            
            if n != len(self.max_neighbors) - 1:
                node_dst.set_embedding(node_src.embedding[node_idx])
            node_dst.set_lmax_mmax(self.lmax_list.copy(), self.mmax_list.copy())
            
            
            node_dst = block['transblock'](node_src,
                                           node_dst,
                                           edge_attr,
                                           edge_src,
                                           edge_dst,
                                           batch=batch)
            
        
            node_src = node_dst
            node_coord_src = node_coord.clone()
            node_coord = node_coord_dst
            batch = batch_dst
            
            if debug:
                print('down embedding', node_src.embedding.shape)
        
        
        if self.norm is not None:
            node_dst.embedding = self.norm(node_dst.embedding)
        
        
        s2_feat = node_dst.embedding 
        img_feat = self.enc_ih(eye_in_hand_image)
        
        fused_feat = self.fusion(s2_feat, img_feat)
        # s2_feat = torch.cat([fused_feat, proprio], dim=-1)

        proprio_channels = 4 * self.n_proprio
        proprio_embedding_obj = SO3_Embedding(
            length=batch_size,
            lmax_list=self.lmax_list,
            num_channels=proprio_channels,
            device=self.device,
            dtype=self.dtype
        )
        proprio = proprio_embedding_obj.embedding
        proprio_embedding_obj.set_embedding(proprio)

        proprio[:, 1:4, :3 * self.n_proprio] = ee_rot_vec

        proprio[:, 1:4, 3 * self.n_proprio:] = ee_pose

        proprio[:, 0, :2 * self.n_proprio] = ee_q
        
        s2_feat = torch.cat([fused_feat, proprio], dim=-1)

        if return_features:
            feature = s2_feat[:, 0, :]
            s2_feat = einops.rearrange(s2_feat, 'b irrep c -> b (c irrep)', b=batch_size)
            return s2_feat, feature
        elif not sanitycheck:
            s2_feat = einops.rearrange(s2_feat, 'b irrep c -> b (c irrep)', b=batch_size)
            return s2_feat
        else:
            vector = s2_feat.narrow(1, 1, 3)
            vector = einops.rearrange(vector, 'b d c -> b c d', b=batch_size)
            print("Sanity check output shape:", vector.shape)
            return vector

    def output_shape(self):
        return self.c_dim * self.n_cam + 4 * self.n_proprio  
        # return self.c_dim * self.n_cam 
    def _init_edge_rot_mat(self, edge_length_vec):
        return init_edge_rot_mat2(edge_length_vec)

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def _init_weights(self, m):

        if (isinstance(m, torch.nn.Linear) or isinstance(m, SO3_LinearV2)):
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
            if self.weight_init == 'normal':
                std = 1 / math.sqrt(m.in_features)
                torch.nn.init.normal_(m.weight, 0, std)
        elif isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)

    def _uniform_init_rad_func_linear_weights(self, m):

        if isinstance(m, RadialFunction):
            m.apply(self._uniform_init_linear_weights)

    def _uniform_init_linear_weights(self, m):

        if isinstance(m, torch.nn.Linear):
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
            std = 1 / math.sqrt(m.in_features)
            torch.nn.init.uniform_(m.weight, -std, std)

if __name__ == "__main__":
    device = 'cuda:0'
    atol = 1e-3
    torch.manual_seed(0)
    np.random.seed(0)
    bs = 8
    T = 2
    pc = torch.rand(bs * T, 1024, 6) - 0.5
    pc = pc.to(device)
    ih = torch.rand(bs * T, 3, 84, 84)
    ih = ih.to(device)
    euler = torch.rand(bs * T, 3) * 2 * torch.pi
    rot_mat = pytorch3d_transforms.euler_angles_to_matrix(euler, 'XYZ').to(device)
    ee_quat_xyzw = pytorch3d_transforms.matrix_to_quaternion(rot_mat)[:, [1, 2, 3, 0]]
    ee_pose = torch.rand(bs * T, 3) - 0.5
    ee_pose = ee_pose.to(device)
    ee_q = torch.ones(bs * T, 2).to(device)
    nobs = {"point_cloud": pc,  # [(b t) n_pts xyzrgb]
            "robot0_eef_quat": ee_quat_xyzw,  # [(b t) 4]
            "robot0_gripper_qpos": ee_q,  # [(b t) 2]
            "robot0_eef_pos": ee_pose,  # [(b t) 3]
            "robot0_eye_in_hand_image": ih }
    model = EquiFormerHybridfusionEnc(
        c_dim=128,
        lmax=2,
        mmax=2,
        deterministic=True,
        alpha_drop=0.,
        drop_path_rate=0.,
        proj_drop=0.,
        grid_resolution=12,
    ).to(device)
    c4_rots = torch.zeros((4, 3)).to(device)
    c4_rots[:, -1] = torch.arange(4) * np.pi / 2
    print("Vision params: %e" % model.num_params)

    out = model(nobs, sanitycheck=True)
    print("Output shape:", out.shape)
    success = True
    for i in range(c4_rots.shape[0]):
        pc_tfm = pc.clone()
        pc_tfm[..., :3] = rot_pcd(pc[..., :3], c4_rots[i]).reshape(bs * T, -1, 3)
        rot_mat_tfm = rot_pcd(rot_mat.transpose(1, 2), c4_rots[i]).transpose(1, 2)
        ee_quat_xyzw_tfm = pytorch3d_transforms.matrix_to_quaternion(rot_mat_tfm)[:, [1, 2, 3, 0]]
        ee_pose_tfm = rot_pcd(ee_pose.unsqueeze(1), c4_rots[i]).reshape(bs * T, 3)
        out_feats_tfm_after = rot_pcd(out, c4_rots[i])

        nobs_tfm = {"point_cloud": pc_tfm,  # [(b t) n_pts xyzrgb]
                    "robot0_eef_quat": ee_quat_xyzw_tfm,  # [(b t) 4]
                    "robot0_gripper_qpos": ee_q,  # [(b t) 2]
                    "robot0_eef_pos": ee_pose_tfm,  # [(b t) 3]
                    "robot0_eye_in_hand_image": ih}
        out_feats_tfm_before = model(nobs_tfm, sanitycheck=True)

        eerr = torch.linalg.norm(out_feats_tfm_before - out_feats_tfm_after, dim=1).max()
        err = torch.linalg.norm(out_feats_tfm_after - out, dim=1).max()
        if not torch.allclose(out_feats_tfm_before, out_feats_tfm_after, atol=atol):
            print(f"FAILED on {c4_rots[i]}: {eerr:.1E} > {atol}, {err}")
            success = False
        else:
            print(f"PASSED on {c4_rots[i]}: {eerr:.1E} < {atol}, {err}")
    if success:
        print('PASSED')
    print(1)
