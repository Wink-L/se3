from typing import Union
import logging

import numpy as np
import torch
import torch.nn as nn
import einops
from einops.layers.torch import Rearrange
import pytorch3d.transforms as pytorch3d_transforms
from E3Flow.model.equivariant_diffusion.irreps_conv1d_components import (
    Downsample1d, Upsample1d, IrrepConv1dBlock, IrrepLinear)
from E3Flow.model.diffusion.positional_embedding import SinusoidalPosEmb
from E3Flow.model.equiformer_v2.equiformerv2_block import FeedForwardNetwork
from E3Flow.model.equiformer_v2.se3_transformation import rot_pcd
from E3Flow.model.equiformer_v2.module_list import ModuleListInfo
from E3Flow.model.equiformer_v2.so3 import (
    CoefficientMappingModule,
    SO3_Embedding,
    SO3_Grid,
    SO3_Rotation,
    SO3_LinearV2
)

logger = logging.getLogger(__name__)


class FlowNet(nn.Module):
    """Simple flow network based on IrrepConv1dBlock"""
    def __init__(self, 
                 input_dim,
                 output_dim, 
                 hidden_dims=[256, 512, 256],
                 max_lmax=2,
                 SO3_grid=None,
                 norm=True,
                 diffusion_step_embed_dim=128,
                 grid_resolution=14):
        super().__init__()
        self.diffusion_step_embed_dim = diffusion_step_embed_dim
        self.d_irrep = (max_lmax + 1) ** 2
        # Time step encoder (similar to right-side code)
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim),
        )
        all_dims = [input_dim] + hidden_dims + [output_dim]

        # Initialize the transformations between spherical and grid representations
        self.SO3_grid = ModuleListInfo('({}, {})'.format(max_lmax, max_lmax))
        for l in range(max_lmax + 1):
            SO3_m_grid = nn.ModuleList()
            for m in range(max_lmax + 1):
                SO3_m_grid.append(
                    SO3_Grid(
                        l,
                        m,
                        resolution=grid_resolution,
                        normalization='component'
                    )
                )
            self.SO3_grid.append(SO3_m_grid)


        self.layers = nn.ModuleList()
        
        for i in range(len(all_dims) - 1):
            activation = i < len(all_dims) - 2  # No activation for last layer
            self.layers.append(
                IrrepConv1dBlock(
                    all_dims[i], 
                    all_dims[i+1], 
                    kernel_size=3, 
                    SO3_grid=self.SO3_grid,
                    norm=norm and i < len(all_dims) - 2,  # No norm for last layer
                    max_lmax=max_lmax,
                    activation=activation
                )
            )
    def forward(self, 
                sample: torch.Tensor,
                timestep: Union[torch.Tensor, float, int]):
        bs = sample.shape[0]
        # Encode timestep (similar to right-side code)
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(x.device)
        # broadcast to batch dimension
        timesteps = timesteps.expand(x.shape[0])
        
        # Create time conditioning feature
        global_feature = torch.zeros(bs, self.diffusion_step_embed_dim, self.d_irrep).to(sample.device)
        global_feature[:, :, 0] = self.diffusion_step_encoder(timesteps)  # (B, dsed, irrep)
        global_feature = global_feature.reshape(bs, -1, 1)  # (B, dsed * d_irrep, 1)
        for layer in self.layers:
            x = layer(x)
        return x

class MLP(nn.Module):
    """Simple flow network based on IrrepConv1dBlock"""
    def __init__(self, 
                 input_dim,
                 output_dim, 
                 hidden_dims=[256, 512, 256],
                 max_lmax=2,
                 SO3_grid=None,
                 norm=True,
                 grid_resolution=14):
        super().__init__()
        
        all_dims = [input_dim] + hidden_dims + [output_dim]
        self.layers = nn.ModuleList()
        # Initialize the transformations between spherical and grid representations
        self.SO3_grid = ModuleListInfo('({}, {})'.format(max_lmax, max_lmax))
        for l in range(max_lmax + 1):
            SO3_m_grid = nn.ModuleList()
            for m in range(max_lmax + 1):
                SO3_m_grid.append(
                    SO3_Grid(
                        l,
                        m,
                        resolution=grid_resolution,
                        normalization='component'
                    )
                )
            self.SO3_grid.append(SO3_m_grid)

        for i in range(len(all_dims) - 1):
            activation = i < len(all_dims) - 2  # No activation for last layer
            self.layers.append(
                IrrepConv1dBlock(
                    all_dims[i], 
                    all_dims[i+1], 
                    kernel_size=3, 
                    SO3_grid=self.SO3_grid,
                    norm=norm and i < len(all_dims) - 2,  # No norm for last layer
                    max_lmax=max_lmax,
                    activation=activation
                )
            )
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class ActionEncoder(nn.Module):
    """Encode gt_action to latent distribution"""
    def __init__(self, 
                 action_dim,
                 latent_dim,
                 max_lmax=2,
                 cond_predict_scale=True,
                 SO3_grid=None,
                 norm=True,
                 grid_resolution=14):
        super().__init__()
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.d_irrep = (max_lmax + 1) ** 2
        
        # # Convert action to S2 representation
        # self.action_to_s2 = IrrepConv1dBlock(cond_dim, 2 * out_channels, 1, SO3_grid,
        #                                     norm=False, max_lmax=max_lmax, activation=False)

        # Initialize the transformations between spherical and grid representations
        self.SO3_grid = ModuleListInfo('({}, {})'.format(max_lmax, max_lmax))
        for l in range(max_lmax + 1):
            SO3_m_grid = nn.ModuleList()
            for m in range(max_lmax + 1):
                SO3_m_grid.append(
                    SO3_Grid(
                        l,
                        m,
                        resolution=grid_resolution,
                        normalization='component'
                    )
                )
            self.SO3_grid.append(SO3_m_grid)
        # Flow network for encoding
        self.flow_net = MLP(
            input_dim=action_dim,
            output_dim=latent_dim,
            hidden_dims=[256, 512, 256],
            max_lmax=max_lmax,
            SO3_grid=SO3_grid,
            norm=norm
        )
    
    def forward(self, action):
        """
        action: (B, T, action_dim)
        Returns: (B, T, latent_dim * d_irrep) -> (B, latent_dim * d_irrep, T)
        """        
        # Apply flow network
        latent_dist = self.flow_net(action)
        return latent_dist


class ActionDecoder(nn.Module):
    """Decode latent distribution to pred_action"""
    def __init__(self, 
                 latent_dim,
                 action_dim,
                 max_lmax=2,
                 SO3_grid=None,
                 norm=True):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.d_irrep = (max_lmax + 1) ** 2
        
        # Flow network for decoding
        self.flow_net = MLP(
            input_dim=latent_dim,
            output_dim=latent_dim,
            hidden_dims=[256, 512, 256],
            max_lmax=max_lmax,
            SO3_grid=SO3_grid,
            norm=norm
        )
        
        # Convert S2 back to action
        self.s2_to_action = nn.Linear(latent_dim * self.d_irrep, action_dim)
    
    def forward(self, latent_dist):
        """
        latent_dist: (B, latent_dim * d_irrep, T)
        Returns: (B, T, action_dim)
        """
        bs, _, n_hist = latent_dist.shape
        
        # Apply flow network
        decoded_s2 = self.flow_net(latent_dist)
        
        # Convert back to action space
        decoded_s2 = einops.rearrange(decoded_s2, 'b (c i) h -> b h (c i)', i=self.d_irrep)
        pred_action = self.s2_to_action(decoded_s2)

        return pred_action

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())