# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
import torch
import torch.nn as nn
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from functools import partial
from typing import List
from torch import Tensor
import copy
import os
from .biformer import BiLevelRoutingAttention
from ._common import Attention, AttentionLePE, DWConv # DWConv is already imported by biformer.py, but explicit here is fine.
from einops.layers.torch import Rearrange # Needed for topk=0 case

try:
    from mmdet.models.builder import BACKBONES as det_BACKBONES
    from mmdet.utils import get_root_logger
    from mmcv.runner import _load_checkpoint
    has_mmdet = True
except ImportError:
    print("If for detection, please install mmdetection first")
    has_mmdet = False


class Partial_conv3(nn.Module):

    def __init__(self, dim, n_div, forward):
        super().__init__()
        self.dim_conv3 = dim // n_div
        self.dim_untouched = dim - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(self.dim_conv3, self.dim_conv3, 3, 1, 1, bias=False)

        if forward == 'slicing':
            self.forward = self.forward_slicing
        elif forward == 'split_cat':
            self.forward = self.forward_split_cat
        else:
            raise NotImplementedError

    def forward_slicing(self, x: Tensor) -> Tensor:
        # only for inference
        x = x.clone()   # !!! Keep the original input intact for the residual connection later
        x[:, :self.dim_conv3, :, :] = self.partial_conv3(x[:, :self.dim_conv3, :, :])

        return x

    def forward_split_cat(self, x: Tensor) -> Tensor:
        # for training/inference
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
        x = torch.cat((x1, x2), 1)

        return x


class MLPBlock(nn.Module):
    """
    A flexible MLP block that can use various spatial mixing techniques
    based on the 'topk' parameter. If topk is set to a special value (-100),
    it uses Partial Conv (PConv). Otherwise, it uses BiFormer's attention variants.
    """
    def __init__(self,
                 dim,
                 mlp_ratio,
                 drop_path,
                 layer_scale_init_value,
                 act_layer,
                 norm_layer,
                 # Shared and BiFormer specific parameters
                 num_heads=None,
                 n_win=None,
                 qk_dim=None,
                 topk=None,
                 side_dwconv=None,
                 qk_scale=None,
                 kv_per_win=2,
                 kv_downsample_ratio=2,
                 kv_downsample_kernel=None,
                 kv_downsample_mode='ada_avgpool',
                 param_attention="qkvo",
                 param_routing=False,
                 diff_routing=False,
                 soft_routing=False,
                 auto_pad=True,
                 # PConv specific parameters
                 pconv_n_div=4,
                 pconv_fw_type='split_cat'
                 ):

        super().__init__()
        self.dim = dim
        self.mlp_ratio = mlp_ratio
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        mlp_hidden_dim = int(dim * mlp_ratio)

        mlp_layer: List[nn.Module] = [
            nn.Conv2d(dim, mlp_hidden_dim, 1, bias=False),
            norm_layer(mlp_hidden_dim),
            act_layer(),
            nn.Conv2d(mlp_hidden_dim, dim, 1, bias=False)
        ]
        self.mlp = nn.Sequential(*mlp_layer)

        # The 'topk' parameter now acts as a switch for the spatial mixing layer
        self.topk = topk
        if topk == -100:  # Special value to signify PConv
            self.spatial_mixing = Partial_conv3(dim, n_div=pconv_n_div, forward=pconv_fw_type)
        elif topk > 0:
            self.spatial_mixing = BiLevelRoutingAttention(
                dim=dim, num_heads=num_heads, n_win=n_win, qk_dim=qk_dim, qk_scale=qk_scale,
                kv_per_win=kv_per_win, kv_downsample_ratio=kv_downsample_ratio,
                kv_downsample_kernel=kv_downsample_kernel, kv_downsample_mode=kv_downsample_mode,
                topk=topk, param_attention=param_attention, param_routing=param_routing,
                diff_routing=diff_routing, soft_routing=soft_routing, side_dwconv=side_dwconv, auto_pad=auto_pad
            )
        elif topk == -1:
            self.spatial_mixing = Attention(dim=dim, num_heads=num_heads, qkv_bias=False)
        elif topk == -2:
            self.spatial_mixing = AttentionLePE(dim=dim, num_heads=num_heads, qkv_bias=False, side_dwconv=side_dwconv)
        else:
            raise ValueError(f"Unsupported topk value for MLPBlock: {topk}")

        if layer_scale_init_value > 0:
            self.layer_scale = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
            self.forward = self.forward_layer_scale
        else:
            self.forward = self.forward_vanilla

    def forward_vanilla(self, x: Tensor) -> Tensor:
        shortcut = x
        
        # PConv expects NCHW. Attention mechanisms expect NHWC.
        if self.topk == -100: # PConv path
            x_mixed = self.spatial_mixing(x)
        else: # Attention path
            x_nhwc = x.permute(0, 2, 3, 1)
            x_mixed_nhwc = self.spatial_mixing(x_nhwc)
            x_mixed = x_mixed_nhwc.permute(0, 3, 1, 2)
            
        x = shortcut + self.drop_path(self.mlp(x_mixed))
        return x

    def forward_layer_scale(self, x: Tensor) -> Tensor:
        shortcut = x

        if self.topk == -100: # PConv path
            x_mixed = self.spatial_mixing(x)
        else: # Attention path
            x_nhwc = x.permute(0, 2, 3, 1)
            x_mixed_nhwc = self.spatial_mixing(x_nhwc)
            x_mixed = x_mixed_nhwc.permute(0, 3, 1, 2)

        x = shortcut + self.drop_path(
            self.layer_scale.unsqueeze(-1).unsqueeze(-1) * self.mlp(x_mixed)
        )
        return x
        
    def forward(self, x: Tensor) -> Tensor:
        # A unified forward method
        return self.forward_vanilla(x)


class BasicStage(nn.Module):

    def __init__(self,
                 dim,
                 depth,
                 mlp_ratio,
                 drop_path,
                 layer_scale_init_value,
                 norm_layer,
                 act_layer,
                 # Control flags and parameters for parallel paths
                 use_parallel_bra=False,
                 bra_fusion_weight=0.5,
                 # PConv parameters for the main path
                 pconv_n_div=4,
                 pconv_fw_type='split_cat',
                 # BiFormer specific parameters for the parallel path
                 bra_num_heads=None,
                 bra_n_win=None,
                 bra_qk_dim=None,
                 bra_topk=None,
                 bra_side_dwconv=None,
                 # Pass the rest of bra_config as kwargs
                 **bra_kwargs
                 ):
        super().__init__()
        self.use_parallel_bra = use_parallel_bra

        # Main path with PConv blocks
        self.pconv_blocks = nn.Sequential(*[
            MLPBlock(
                dim=dim, mlp_ratio=mlp_ratio, drop_path=drop_path[i],
                layer_scale_init_value=layer_scale_init_value, norm_layer=norm_layer, act_layer=act_layer,
                topk=-100,  # Use special value for PConv
                pconv_n_div=pconv_n_div, pconv_fw_type=pconv_fw_type
            ) for i in range(depth)
        ])

        # Optional parallel path with BRA blocks
        if self.use_parallel_bra:
            self.bra_blocks = nn.Sequential(*[
                MLPBlock(
                    dim=dim, mlp_ratio=mlp_ratio, drop_path=drop_path[i],
                    layer_scale_init_value=layer_scale_init_value, norm_layer=norm_layer, act_layer=act_layer,
                    # Pass BRA specific parameters
                    num_heads=bra_num_heads, n_win=bra_n_win, qk_dim=bra_qk_dim,
                    topk=bra_topk, side_dwconv=bra_side_dwconv, **bra_kwargs
                ) for i in range(depth)
            ])
            self.fusion_weight = nn.Parameter(torch.tensor(bra_fusion_weight))

    def forward(self, x: Tensor) -> Tensor:
        x_pconv = self.pconv_blocks(x)
        if self.use_parallel_bra:
            x_bra = self.bra_blocks(x)
            # Fuse the outputs of the two paths
            return x_pconv + self.fusion_weight * x_bra
        return x_pconv


class PatchEmbed(nn.Module):

    def __init__(self, patch_size, patch_stride, in_chans, embed_dim, norm_layer):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_stride, bias=False)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(self.proj(x))
        return x


class PatchMerging(nn.Module):

    def __init__(self, patch_size2, patch_stride2, dim, norm_layer):
        super().__init__()
        self.reduction = nn.Conv2d(dim, 2 * dim, kernel_size=patch_size2, stride=patch_stride2, bias=False)
        if norm_layer is not None:
            self.norm = norm_layer(2 * dim)
        else:
            self.norm = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(self.reduction(x))
        return x


class FasterNet(nn.Module):

    def __init__(self,
                 in_chans=3,
                 num_classes=1000,
                 embed_dim=96,
                 depths=(1, 2, 8, 2),
                 mlp_ratio=2.,
                 patch_size=4,
                 patch_stride=4,
                 patch_size2=2,
                 patch_stride2=2,
                 patch_norm=True,
                 feature_dim=1280,
                 drop_path_rate=0.1,
                 layer_scale_init_value=0,
                 norm_layer='BN',
                 act_layer='RELU',
                 fork_feat=False,
                 init_cfg=None,
                 pretrained=None,
                 # --- New Parameters for Parallel Architecture ---
                 # PConv specific
                 pconv_n_div=4,
                 pconv_fw_type='split_cat',
                 # BRA parallel path control
                 use_parallel_bra_stages=[2, 3], # list of stage indices to use parallel BRA
                 bra_fusion_weight=0.5,        # initial fusion weight
                 # BRA configuration (passed as a single dictionary)
                 bra_config=None,
                 **kwargs):
        super().__init__()

        if norm_layer == 'BN':
            norm_layer = nn.BatchNorm2d
        else:
            raise NotImplementedError

        if act_layer == 'GELU':
            act_layer = nn.GELU
        elif act_layer == 'RELU':
            act_layer = partial(nn.ReLU, inplace=True)
        else:
            raise NotImplementedError

        if not fork_feat:
            self.num_classes = num_classes
        self.num_stages = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_stages - 1))
        self.mlp_ratio = mlp_ratio
        self.depths = depths

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            patch_stride=patch_stride,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None
        )

        # stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # build stages
        self.stages = nn.ModuleList()
        for i_stage in range(self.num_stages):
            stage_dim = int(embed_dim * 2 ** i_stage)
            
            # Determine if this stage should have a parallel BRA path
            use_parallel_bra = i_stage in use_parallel_bra_stages

            # Prepare BRA config if used
            stage_bra_config = {}
            if use_parallel_bra:
                if bra_config is None:
                    raise ValueError(f"bra_config must be provided for stage {i_stage}")
                # Default values can be set here if not in bra_config
                stage_bra_config['bra_num_heads'] = bra_config.get('num_heads_list', [6, 12, 24, 48])[i_stage]
                stage_bra_config['bra_n_win'] = bra_config.get('n_wins_list', [7, 7, 7, 7])[i_stage]
                stage_bra_config['bra_qk_dim'] = bra_config.get('qk_dims_list', [192, 384, 768, 1536])[i_stage]
                stage_bra_config['bra_topk'] = bra_config.get('topks_list', [1, 4, 16, -2])[i_stage]
                stage_bra_config['bra_side_dwconv'] = bra_config.get('side_dwconvs_list', [5, 5, 5, 5])[i_stage]
                # Pass any other relevant params from bra_config
                stage_bra_config.update({k: v for k, v in bra_config.items() if k not in ['num_heads_list', 'n_wins_list', 'qk_dims_list', 'topks_list', 'side_dwconvs_list']})

            stage = BasicStage(
                dim=stage_dim,
                depth=depths[i_stage],
                mlp_ratio=self.mlp_ratio,
                drop_path=dpr[sum(depths[:i_stage]):sum(depths[:i_stage + 1])],
                layer_scale_init_value=layer_scale_init_value,
                norm_layer=norm_layer,
                act_layer=act_layer,
                # Control parallel execution
                use_parallel_bra=use_parallel_bra,
                bra_fusion_weight=bra_fusion_weight,
                # PConv configs for main path
                pconv_n_div=pconv_n_div,
                pconv_fw_type=pconv_fw_type,
                # Unpack BRA configs for parallel path
                **stage_bra_config
            )
            
            # Build a "stage block" that includes the stage and its subsequent merging layer
            stage_with_merging = nn.Sequential(
                stage,
                PatchMerging(patch_size2=patch_size2, patch_stride2=patch_stride2, dim=stage_dim, norm_layer=norm_layer)
                if i_stage < self.num_stages - 1 else nn.Identity()
            )
            self.stages.append(stage_with_merging)

        self.fork_feat = fork_feat

        if self.fork_feat:
            self.forward = self.forward_det
            self.out_indices = [0, 1, 2, 3] # Corresponding to each stage_with_merging output
            for i_emb, i_stage in enumerate(self.out_indices):
                layer = norm_layer(int(embed_dim * 2 ** (i_stage + 1)))
                layer_name = f'norm{i_stage}'
                self.add_module(layer_name, layer)
        else:
            self.forward = self.forward_cls
            self.avgpool_pre_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(self.num_features, feature_dim, 1, bias=False),
                act_layer()
            )
            self.head = nn.Linear(feature_dim, num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self.cls_init_weights)
        self.init_cfg = copy.deepcopy(init_cfg)
        if self.fork_feat and (self.init_cfg is not None or pretrained is not None):
            self.init_weights()

    def cls_init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def init_weights(self, pretrained=None):
        logger = get_root_logger()
        if self.init_cfg is None and pretrained is None:
            logger.warn(f'No pre-trained weights for {self.__class__.__name__}, training start from scratch')
            pass
        else:
            ckpt_path = pretrained or self.init_cfg.get('checkpoint')
            if ckpt_path is None: return # No checkpoint provided

            ckpt = _load_checkpoint(ckpt_path, logger=logger, map_location='cpu')
            _state_dict = ckpt.get('state_dict', ckpt.get('model', ckpt))
            
            missing_keys, unexpected_keys = self.load_state_dict(_state_dict, strict=False)
            print('missing_keys: ', missing_keys)
            print('unexpected_keys: ', unexpected_keys)

    def forward_cls(self, x):
        x = self.patch_embed(x)
        for stage in self.stages:
            x = stage(x)
        x = self.avgpool_pre_head(x)
        x = torch.flatten(x, 1)
        x = self.head(x)
        return x

    def forward_det(self, x: Tensor) -> Tensor:
        x = self.patch_embed(x)
        outs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if self.fork_feat and i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                x_out = norm_layer(x)
                outs.append(x_out)
        return outs

# ---- Added for End-to-End Multi-Modal Fusion Task with Cross-Attention ----

class CrossAttentionFusion(nn.Module):
    """ A standard Cross-Attention module. """
    def __init__(self, image_dim, text_dim, nhead=8, dropout=0.1):
        super().__init__()
        # This layer projects text features to the same dimension as image features
        self.text_proj = nn.Linear(text_dim, image_dim)
        # The standard multi-head attention layer
        self.attention = nn.MultiheadAttention(embed_dim=image_dim, num_heads=nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(image_dim)

    def forward(self, image_feat, text_feat):
        # image_feat: [B, image_dim]
        # text_feat: [B, text_dim]
        
        # Project text features to create the Query
        text_q = self.text_proj(text_feat)
        
        # Reshape for attention which expects sequence length
        text_q = text_q.unsqueeze(1)         # Query: [B, 1, image_dim]
        image_kv = image_feat.unsqueeze(1)   # Key & Value: [B, 1, image_dim]
        
        # Text query "attends to" the image key/value
        attn_output, _ = self.attention(query=text_q, key=image_kv, value=image_kv)
        
        # Add & Norm with the original image features, then remove the sequence dimension
        fused_feat = self.norm(image_feat + attn_output.squeeze(1))
        return fused_feat

class EndToEndMultiModalNet(nn.Module):
    """
    An end-to-end multi-modal model supporting multiple fusion strategies.
    - 'cross_attention': Fuses features using a cross-attention mechanism.
    - 'concat': Fuses features by simple concatenation.
    """
    def __init__(self,
                 image_backbone: nn.Module,
                 text_feature_dim: int,
                 image_feature_dim: int = 1280,
                 text_hidden_dim: int = 64,
                 fusion_mode: str = 'cross_attention', # 'cross_attention' or 'concat'
                 fusion_nhead: int = 8,
                 fusion_hidden_dim: int = 512,
                 dropout_rate: float = 0.3):
        super().__init__()
        
        self.image_backbone = image_backbone
        self.fusion_mode = fusion_mode
        
        # --- Image Backbone Setup (Fine-tuning focused on the last stage) ---
        print("Freezing image backbone, unfreezing last stage (stages.3) for fine-tuning...")
        for name, param in self.image_backbone.named_parameters():
            if 'stages.3' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        self.image_backbone.head = nn.Identity()
        print("Image backbone setup complete.")

        # --- Text Branch ---
        self.text_branch = nn.Sequential(
            nn.Linear(text_feature_dim, text_hidden_dim),
            nn.LayerNorm(text_hidden_dim),
            nn.GELU()
        )
        
        # --- Fusion and Regression Head Definition (Conditional on fusion_mode) ---
        if self.fusion_mode == 'cross_attention':
            print("--- Using Cross-Attention Fusion ---")
            self.fusion_layer = CrossAttentionFusion(
                image_dim=image_feature_dim,
                text_dim=text_hidden_dim,
                nhead=fusion_nhead,
                dropout=dropout_rate
            )
            self.regression_head = nn.Sequential(
                nn.Linear(image_feature_dim * 2, fusion_hidden_dim), # Input: Original_Img + Fused_Img
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(fusion_hidden_dim, 1)
            )
        elif self.fusion_mode == 'concat':
            print("--- Using Simple Concatenation Fusion ---")
            self.fusion_layer = None # No specific fusion layer needed
            self.regression_head = nn.Sequential(
                nn.Linear(image_feature_dim + text_hidden_dim, fusion_hidden_dim), # Input: Img + Text
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(fusion_hidden_dim, 1)
            )
        else:
            raise ValueError(f"Unsupported fusion_mode: '{self.fusion_mode}'. Must be 'cross_attention' or 'concat'.")

    def forward(self, image_input, text_input, return_features=False):
        image_features = self.image_backbone(image_input)
        text_features_processed = self.text_branch(text_input)
        
        if self.fusion_mode == 'cross_attention':
            # Text-guided refinement of image features
            fused_features = self.fusion_layer(image_features, text_features_processed)
            # Concatenate original image features with the refined (fused) features
            final_combined_features = torch.cat([image_features, fused_features], dim=1)
        
        elif self.fusion_mode == 'concat':
            # Simple concatenation of image and text features
            final_combined_features = torch.cat([image_features, text_features_processed], dim=1)

        prediction = self.regression_head(final_combined_features)
        
        if return_features:
            return prediction.squeeze(-1), image_features, text_features_processed, final_combined_features
        else:
            return prediction.squeeze(-1)