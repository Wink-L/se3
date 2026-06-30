
# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import math
import torch.nn as nn
import pytorch3d.transforms as pytorch3d_transforms
import dgl.geometry as dgl_geo
from einops import rearrange


# 导入EquiFormer V2相关模块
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
from torchvision import models as vision_models

debug = False

class GaussianParameterPredictor(nn.Module):
    """
    从点云特征预测3D Gaussian Splatting参数
    为每个点预测：
    - scale: (3,) 三个轴的缩放
    - rotation: (3, 3) 旋转矩阵
    """
    def __init__(self, input_dim=6, hidden_dim=64):
        super().__init__()
        
        # 预测scale的MLP (输出3个正数)
        self.scale_predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
            nn.Softplus()  # 确保scale为正
        )
        
        # 预测rotation的MLP (通过6D连续表示预测旋转)
        # 使用6D表示更稳定: https://arxiv.org/abs/1812.07035
        self.rotation_predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 6)  # 6D rotation representation
        )
    
    def forward(self, point_features):
        """
        Args:
            point_features: (N, 6) - xyz + rgb
        Returns:
            scales: (N, 3) - 三个轴的缩放
            rotations: (N, 3, 3) - 旋转矩阵
        """
        # 预测scale
        scales = self.scale_predictor(point_features)
        # 添加最小scale防止退化
        scales = scales + 0.001
        
        # 预测rotation (6D -> 3x3旋转矩阵)
        rot_6d = self.rotation_predictor(point_features)
        rotations = self._6d_to_rotation_matrix(rot_6d)
        
        return scales, rotations

class Identity(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super(Identity, self).__init__()

    def forward(self, x):
        return x
    
class EquiFormerEnc(nn.Module):
    """
    EquiFormer V2编码器，用于处理3D点云数据和机器人状态信息
    主要功能：
    1. 将点云数据编码为球谐函数表示
    2. 通过多尺度图神经网络处理点云特征
    3. 融合机器人本体感受信息（位置、姿态、抓取器状态）
    4. 输出等变的特征表示
    """

    def __init__(
            self,
            c_dim=64,  # 输出特征维度
            max_neighbors=(16, 16, 16, 16),  # 每个尺度的最大邻居数
            max_radius=(0.05, 0.2, 0.8, 3),  # 每个尺度的最大半径
            # 点云数量变化: 1024 -> 256 -> 64 -> 16 -> 1
            pool_ratio=(0.25, 0.25, 0.25),  # 下采样比例，最后一层是自适应的
            sphere_channels=(16, 32, 64, 128),  # 球谐函数通道数，最后一层由c_dim定义
            attn_hidden_channels=(32, 64, 128, 256),  # 注意力机制的隐藏层通道数
            attn_alpha_channels=(8, 16, 32, 64),  # 注意力权重通道数
            attn_value_channels=(4, 8, 16, 32),  # 注意力值通道数
            ffn_hidden_channels=(32, 64, 128, 256),  # 前馈网络隐藏层通道数
            edge_channels=(16, 32, 64, 128),  # 边特征通道数
            num_distance_basis=(64, 64, 64, 64),  # 距离基函数数量
            num_heads=4,  # 注意力头数
            pcd_noise=0,  # 点云噪声（避免网格效应）
            norm_type='rms_norm_sh',  # 归一化类型
            deterministic=False,  # 是否确定性采样
            lmax=2,  # 球谐函数最大度数
            mmax=2,  # 球谐函数最大阶数
            norm=True,  # 是否使用归一化
            grid_resolution=12,  # 网格分辨率
            use_m_share_rad=False,  # 是否共享径向函数
            distance_function="gaussian_soft",  # 距离函数类型
            use_attn_renorm=True,  # 是否使用注意力重归一化
            use_grid_mlp=False,  # 是否使用网格MLP
            use_sep_s2_act=True,  # 是否使用分离的S2激活
            alpha_drop=0.1,  # alpha dropout率
            drop_path_rate=0.,  # drop path率
            proj_drop=0.1,  # 投影dropout率
            weight_init='normal',  # 权重初始化方式
            pool_method='fpsknn',  # 池化方法：fps或fpsknn
            n_cam=1,  # 相机数量
            n_proprio=1  # 本体感受信息的时间步数
    ):
        super().__init__()
        
        # ===== 参数设置 =====
        assert len(max_neighbors) == len(sphere_channels)
        self.max_neighbors = max_neighbors
        self.pool_ratio = pool_ratio
        self.sphere_channels = sphere_channels
        self.sphere_channels += (c_dim,)  # 添加最后一层的通道数
        self.c_dim = c_dim
        self.pcd_noise = pcd_noise
        self.attn_hidden_channels = attn_hidden_channels
        self.num_heads = num_heads
        self.attn_alpha_channels = attn_alpha_channels
        self.attn_value_channels = attn_value_channels
        self.ffn_hidden_channels = ffn_hidden_channels
        self.norm_type = norm_type
        self.lmax_list = [lmax, ]  # 球谐函数度数列表
        self.mmax_list = [mmax, ]  # 球谐函数阶数列表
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
        self.n_scales = len(self.max_radius)  # 多尺度层数
        self.num_resolutions = len(self.lmax_list)  # 分辨率数量
        self.pcd_channels = 3  # 点云RGB通道数
        self.sphere_channels_all = self.num_resolutions * self.sphere_channels[0]

        self.n_cam = n_cam
        self.n_proprio = n_proprio

        assert self.distance_function in ['gaussian', 'gaussian_soft']

        # ===== 初始化SO3相关模块 =====
        # 初始化计算WignerD矩阵和其他球谐函数计算值的模块
        self.SO3_rotation = nn.ModuleList()
        for i in range(self.num_resolutions):
            self.SO3_rotation.append(SO3_Rotation(self.lmax_list[i]))

        # 初始化度数l和阶数m布局之间的转换
        self.mappingReduced = CoefficientMappingModule(self.lmax_list, self.mmax_list)

        # 初始化球面和网格表示之间的转换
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

        # ===== 构建下采样块 =====
        self.down_blocks = torch.nn.ModuleList()
        for n in range(len(self.max_neighbors)):
            # 初始化径向函数的尺寸（输入通道和2个隐藏通道）
            edge_channels_list = [int(self.num_distance_basis[n])] + [self.edge_channels[n]] * 2

            block = torch.nn.ModuleDict()
            
            # 配置池化层
            if n != len(self.max_neighbors) - 1:
                # 非最后一层使用FPS或FPS+KNN池化
                if pool_method == 'fps':
                    block['pool'] = FpsPool(ratio=self.pool_ratio[n], random_start=not self.deterministic,
                                            r=self.max_radius[n], max_num_neighbors=self.max_neighbors[n])
                elif pool_method == 'fpsknn':
                    block['pool'] = FpsKnnPool(ratio=self.pool_ratio[n], random_start=not self.deterministic,
                                               r=3, max_num_neighbors=self.max_neighbors[n])
            else:
                # 最后一层使用自适应原点池化
                block['pool'] = AdaptiveOriginPool(random_start=not self.deterministic,
                                                   r=self.max_radius[n], max_num_neighbors=self.max_neighbors[n])

            # 初始化距离度量函数
            if self.distance_function == 'gaussian':
                block['distance_expansion'] = GaussianRadialBasisLayer(num_basis=self.num_distance_basis[n],
                                                                       cutoff=self.max_radius[n])
            elif self.distance_function == 'gaussian_soft':
                block['distance_expansion'] = GaussianRadialBasisLayerFiniteCutoff(num_basis=self.num_distance_basis[n],
                                                                                   cutoff=self.max_radius[n] * 0.99)
            else:
                raise ValueError

            # 调试信息
            if debug:
                print('down block {}, {}->{} channels'.format(n, self.sphere_channels[n],
                                                              self.sphere_channels[n+1]))
            
            # 构建Transformer块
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

        # ===== 归一化层 =====
        if norm:
            self.norm = get_normalization_layer(self.norm_type, lmax=max(self.lmax_list),
                                                num_channels=self.sphere_channels[-1])
        else:
            self.norm = None

        # ===== 权重初始化 =====
        self.apply(self._init_weights)
        self.apply(self._uniform_init_rad_func_linear_weights)

        # 消息初始化的权重
        self.type0_linear = nn.Linear(self.pcd_channels, self.sphere_channels_all, bias=True)
        
    def forward(self, nobs, sanitycheck=False):
        """
        前向传播函数
        Args:
            nobs: 观测数据字典，包含点云和机器人状态
            sanitycheck: 是否进行健全性检查（返回vector而非完整特征）
        Returns:
            嵌入的球谐函数特征，形状为 (b (lmax+1)**2 c)
        """
        # ===== 提取输入数据 =====
        # 提取点云数据 [batch, n_pts, xyzrgb]
        pc = nobs["point_cloud"][self.n_proprio-1::self.n_proprio, ...]
        # ===== 添加点云噪声以避免相机网格效应 =====
        if self.pcd_noise > 0:
            for tries in range(100):
                # 生成随机平移噪声
                trans_noise = torch.rand_like(pc[..., :3].repeat(4, 1, 1))
                trans_noise -= 0.5
                trans_noise *= 2 * self.pcd_noise
                # 确保噪声在球形区域内
                insider = trans_noise.norm(dim=-1, p=2) < self.pcd_noise
                trans_noise = trans_noise[insider[:, 0]]
                if trans_noise.shape[0] > pc.shape[0]:
                    trans_noise = trans_noise[:pc.shape[0]]
                    pc[..., :3] += trans_noise
                    break
            if tries == 99:
                raise Exception('Can not find valid PCD noise, tried={} times'.format(tries))
        # ===== 提取机器人状态信息 =====
        ee_quat_xyzw = nobs["robot0_eef_quat"]  # 末端执行器四元数 [(b t) 4]
        ee_q = nobs["robot0_gripper_qpos"]  # 抓取器位置 [(b t) 2]
        ee_q = rearrange(ee_q, '(b t) n -> b (n t)', t=self.n_proprio)
        ee_pose = nobs["robot0_eef_pos"]  # 末端执行器位置 [(b t) 3]
        ee_pose = rearrange(ee_pose, '(b t) d -> b d t', t=self.n_proprio).clone()
        
        # ===== 数据预处理 =====
        batch_size, num_points, _ = pc.shape
        xyzrgb = rearrange(pc, "b npts d -> (b npts) d")
        # 将四元数转换为旋转矩阵
        ee_rot_vec = pytorch3d_transforms.quaternion_to_matrix(ee_quat_xyzw[:, (3, 0, 1, 2)])
        ee_rot_vec = rearrange(ee_rot_vec, "(b t) c d -> b c (t d)", t=self.n_proprio)

        # 设置数据类型和设备
        self.dtype = xyzrgb.dtype
        self.device = xyzrgb.device
        node_coord = xyzrgb[..., :3]  # 节点坐标 (b npts, 3)
        total_points = node_coord.shape[0]
        node_feature = xyzrgb[..., 3:]  # 节点特征（RGB） (b npts, 3)
        batch = torch.arange(0, batch_size).repeat_interleave(num_points).to(self.device)

        node_src = None
        node_dst = None
        
        # ===== 多尺度下采样处理 =====
        for n, block in enumerate(self.down_blocks):
            # ==== 下采样 ====
            pool_graph = block['pool'](node_coord_src=node_coord, batch_src=batch)
            node_coord_dst, edge_src, edge_dst, degree, batch_dst, node_idx = pool_graph

            # 计算边向量
            edge_vec = node_coord.index_select(0, edge_src) - node_coord_dst.index_select(0, edge_dst)
            # 添加微小随机噪声避免edge_vec=0
            if not self.deterministic:
                edge_vec += (torch.rand_like(edge_vec) - 0.5) * 1e-6
            edge_vec = edge_vec.detach()
            edge_length = torch.norm(edge_vec, dim=-1).detach()
            
            # 检查边长度有效性
            try:
                edge_length.min()
            except:
                print('Error: no valid edge, consider increase max_radius at level ', n)
                print(edge_length)

            # 计算每条边的3x3旋转矩阵
            edge_rot_mat = self._init_edge_rot_mat(edge_vec)

            # 初始化球谐函数计算的WignerD矩阵和其他值
            for i in range(self.num_resolutions):
                self.SO3_rotation[i].set_wigner(edge_rot_mat)

            # 初始化源节点的SO3嵌入
            if node_src is None:
                node_src = SO3_Embedding(
                    total_points,
                    self.lmax_list,
                    self.sphere_channels[n],
                    self.device,
                    self.dtype,
                )

                # 初始化每个分辨率的l=0, m=0系数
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

            # 边编码（距离和原子边）
            edge_attr = block['distance_expansion'](edge_length)
            
            # 创建目标节点的SO3嵌入
            node_dst = SO3_Embedding(
                batch_size,
                self.lmax_list,
                self.sphere_channels[n],
                self.device,
                self.dtype,
            )
            
            # 设置目标节点嵌入（除了最后一层）
            if n != len(self.max_neighbors) - 1:
                node_dst.set_embedding(node_src.embedding[node_idx])
            node_dst.set_lmax_mmax(self.lmax_list.copy(), self.mmax_list.copy())
            
            # 通过Transformer块处理
            node_dst = block['transblock'](node_src,
                                           node_dst,
                                           edge_attr,
                                           edge_src,
                                           edge_dst,
                                           batch=batch)
            
            # 更新节点和批次信息
            node_src = node_dst
            node_coord_src = node_coord.clone()
            node_coord = node_coord_dst
            batch = batch_dst
            
            if debug:
                print('down embedding', node_src.embedding.shape)
        
        # ===== 归一化 =====
        if self.norm is not None:
            node_dst.embedding = self.norm(node_dst.embedding)
        
        # ===== 融合本体感受信息 =====
        s2_feat = node_dst.embedding
        # 创建本体感受特征张量
        proprio = torch.zeros_like(s2_feat[..., :4 * self.n_proprio])
        # 填充旋转矩阵到type1不可约表示
        proprio[:, 1:4, :3 * self.n_proprio] = ee_rot_vec  # 3x type1 irrep
        # 填充位置到type1不可约表示
        proprio[:, 1:4, -self.n_proprio:] = ee_pose  # 1x type1 irrep
        # 填充抓取器状态到type0不可约表示
        proprio[:, 0, :2 * self.n_proprio] = ee_q  # 2x type0 irrep
        # 连接点云特征和本体感受特征
        s2_feat = torch.cat([s2_feat, proprio], dim=-1)
        # ===== 输出处理 =====
        if not sanitycheck:
            # 正常输出：重新排列为 (batch, channels*irreps)
            s2_feat = einops.rearrange(s2_feat, 'b irrep c -> b (c irrep)', b=batch_size)
            # print("vector output shape:", vector.shape)
            return s2_feat
        else:
            # 健全性检查：输出vector（type1不可约表示）
            vector = s2_feat.narrow(1, 1, 3)
            vector = einops.rearrange(vector, 'b d c -> b c d', b=batch_size)
            print("Sanity check output shape:", vector.shape)
            return vector

    def output_shape(self):
        """返回输出特征的形状"""
        return self.c_dim * self.n_cam + 4 * self.n_proprio  # 加上旋转矩阵和位置通道

    def _init_edge_rot_mat(self, edge_length_vec):
        """初始化边的旋转矩阵"""
        return init_edge_rot_mat2(edge_length_vec)

    @property
    def num_params(self):
        """返回模型参数数量"""
        return sum(p.numel() for p in self.parameters())

    def _init_weights(self, m):
        """权重初始化函数"""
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
        """径向函数的均匀初始化"""
        if isinstance(m, RadialFunction):
            m.apply(self._uniform_init_linear_weights)

    def _uniform_init_linear_weights(self, m):
        """线性层的均匀初始化"""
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
    euler = torch.rand(bs * T, 3) * 2 * torch.pi
    rot_mat = pytorch3d_transforms.euler_angles_to_matrix(euler, 'XYZ').to(device)
    ee_quat_xyzw = pytorch3d_transforms.matrix_to_quaternion(rot_mat)[:, [1, 2, 3, 0]]
    ee_pose = torch.rand(bs * T, 3) - 0.5
    ee_pose = ee_pose.to(device)
    ee_q = torch.ones(bs * T, 2).to(device)
    nobs = {"point_cloud": pc,  # [(b t) n_pts xyzrgb]
            "robot0_eef_quat": ee_quat_xyzw,  # [(b t) 4]
            "robot0_gripper_qpos": ee_q,  # [(b t) 2]
            "robot0_eef_pos": ee_pose}  # [(b t) 3]
    model = EquiFormerEnc(
        c_dim=64,
        lmax=1,
        mmax=1,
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
                    "robot0_eef_pos": ee_pose_tfm}  # [(b t) 3]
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
