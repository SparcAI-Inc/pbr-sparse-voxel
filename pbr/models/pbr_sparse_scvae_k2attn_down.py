"""SCVAE PBR VAE 变体: 下采样换成 attn conv k=2, s=2 (不改动原实现)。

对应 G-PAINTER configsp/pbr_sparse_voxel_dit_vae_res_pbr_patch_vae_6ch.json 的
``SparseK2AttnConvDownsampleRes`` 下采样语义:
  * 主路: k=2, s=2 的稀疏注意力卷积 (8 个 offset 各一个独立 Linear 作 value,
    key = LayerNorm(value), 按父体素对命中的 8 个子体素做 softmax 加权聚合),
    直接复用本包通用算子 SPAttnConv3d (stride=2 时 padding=0,
    输出坐标 = unique(input_coords // 2), 邻居配对缓存在 spatial_cache)。
  * skip: 与 SparseS2CResBlock3d / SparseK2AttnConvDownsampleRes 相同的无参数
    cross-resolution 残差 —— 子体素特征按父体素 pack 后 reshape+mean 到输出通道数。
  * 返回 (h, cache), cache 结构与原 S2C 完全一致 (coords/layout/inverse/child),
    decoder 的 SparseC2SResBlock3d 引导上采样无需任何改动。

stage 块 (SparseConvNeXtBlock3d) 与 decoder 全部复用原实现; 其中卷积仍走
sp.SparseConv3d 统一入口, 后端由 SPARSE_BACKEND 决定。下采样算子本身始终是
attn conv (与 G-PAINTER DiT VAE Res 的设计一致), 不受 SPARSE_BACKEND 影响。

算子超参默认与 conv_attn 后端一致 (SP_ATTN_QUERY_MODE / SP_ATTN_COMPUTE_DTYPE /
SP_ATTN_GRAD_W_MODE 环境变量, train_accelerate.py 的 --query-mode 等参数统一控制),
也可经 encoder 的 down_block_args 或块构造参数逐块覆盖。
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.utils.checkpoint

from ..modules import sparse as sp
from ..modules.sparse.conv.sp_attn_conv import SPAttnConv3d
from .pbr_sparse_scvae import (
    SparseConvNeXtBlock3d,
    SparsePBRSCVAEEncoder,
    SparsePBRSCVAEDecoder,
    SparsePBRSCVAEModel,
    _parent_coords_and_cache,
    _pack_children,
)

__all__ = [
    'SparseK2AttnConvDownResBlock3d',
    'SparsePBRSCVAEAttnDownEncoder',
    'SparsePBRSCVAEAttnDownModel',
]

# 与 conv_attn.ATTN_CONV 相同的环境变量默认值 (模块导入时读取, 训练入口先设 env 再导入)
_ATTN_CONV = {
    'query_mode': os.environ.get('SP_ATTN_QUERY_MODE', 'vector'),
    'compute_dtype': os.environ.get('SP_ATTN_COMPUTE_DTYPE', 'bf16'),
    'grad_w_mode': os.environ.get('SP_ATTN_GRAD_W_MODE', 'atomic'),
}


def _make_attn_conv(in_channels: int, out_channels: int, kernel_size: int, stride: int, kw: dict):
    """k2s2 下采样统一走通用算子 SPAttnConv3d (不修改原融合核代码)。

    注意: SPFusedAttnConv3d / SPFusedAttnConv3dHighC 的反向把 gfeats 按输出行数
    N_out 分配 (sp_attn_conv_fused.py 的 _bwd_fused/_bwd_atomic 与
    sp_attn_conv_fused_highc.py 的 FusedAttnConvHighC.backward), 仅在 stride==1
    (N_out==N_in) 时成立, stride=2 会报梯度形状不匹配, 故这里不使用。
    SPAttnConv3d 各路径均 stride 安全: C≤256 走 Triton 尾部融合核 (K=8≤32),
    C>256 自动走分块 checkpoint + 流式尾部核 (gfeats 按 feats.shape[0] 分配)。
    """
    kw = {k: v for k, v in kw.items() if k in ('query_mode', 'compute_dtype')}
    return SPAttnConv3d(in_channels, out_channels, kernel_size, stride, **kw)


class SparseK2AttnConvDownResBlock3d(nn.Module):
    """Attn conv k=2, s=2 下采样 + 无参数 packed-mean skip (返回 decoder 引导 cache)。

    与 SparseS2CResBlock3d 接口一致: forward(x) -> (h, cache);
    与 G-PAINTER SparseK2AttnConvDownsampleRes 语义一致: 无 pre-norm,
    主路为注意力加权聚合而非「卷积 + pack + 卷积」。
    """

    def __init__(self, channels: int, out_channels: int, use_checkpoint: bool = False,
                 query_mode: Optional[str] = None, compute_dtype: Optional[str] = None):
        super().__init__()
        if (channels * 8) % out_channels != 0:
            raise ValueError(f'Invalid S2C channel transition: {channels} -> {out_channels}')
        self.channels = int(channels)
        self.out_channels = int(out_channels)
        self.use_checkpoint = bool(use_checkpoint)
        kw = dict(_ATTN_CONV)
        if query_mode is not None:
            kw['query_mode'] = query_mode
        if compute_dtype is not None:
            kw['compute_dtype'] = compute_dtype
        self.down = _make_attn_conv(self.channels, self.out_channels, 2, 2, kw)

    def _forward(self, x: sp.SparseTensor):
        parent_coords, cache = _parent_coords_and_cache(x)
        h = self.down(x)
        # h.coords 与 parent_coords 均为父坐标的字典序 sorted unique, 行序一致
        # (SPAttnConv3d._output_coords 的编码 unique 与 torch.unique(dim=0, sorted=True) 同序)
        skip = _pack_children(x.feats, cache['inverse'], cache['child'], parent_coords.shape[0])
        skip = skip.reshape(parent_coords.shape[0], self.out_channels, -1).mean(dim=-1)
        return h.replace(h.feats + skip), cache

    def forward(self, x: sp.SparseTensor):
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class SparsePBRSCVAEAttnDownEncoder(SparsePBRSCVAEEncoder):
    """原 SCVAE encoder 的下采样替换版: downs 用 SparseK2AttnConvDownResBlock3d。

    stage 块 / input_layer / to_latent / encode / fp16 转换均复用父类实现,
    仅重建 __init__ (父类写死了 SparseS2CResBlock3d 及其校验)。
    """

    def __init__(
        self,
        in_channels: int = 6,
        model_channels: Sequence[int] = (32, 64, 128, 256, 512),
        latent_channels: int = 8,
        num_blocks: Sequence[int] = (0, 6, 8, 4, 2),
        block_type: Optional[Sequence[str]] = None,
        down_block_type: Optional[Sequence[str]] = None,
        block_args: Optional[Sequence[dict]] = None,
        down_block_args: Optional[dict] = None,
        use_fp16: bool = True,
    ):
        nn.Module.__init__(self)
        if len(model_channels) != 5 or len(num_blocks) != 5:
            raise ValueError('SparsePBRSCVAEAttnDownEncoder expects five resolution levels')
        self.in_channels = int(in_channels)
        self.model_channels = [int(channel) for channel in model_channels]
        self.latent_channels = int(latent_channels)
        self.dtype = torch.float16 if use_fp16 else torch.float32
        block_type = list(block_type or ['SparseConvNeXtBlock3d'] * 5)
        down_block_type = list(down_block_type or ['SparseK2AttnConvDownResBlock3d'] * 4)
        if block_type != ['SparseConvNeXtBlock3d'] * 5:
            raise ValueError(f'Unsupported encoder block_type: {block_type}')
        if down_block_type != ['SparseK2AttnConvDownResBlock3d'] * 4:
            raise ValueError(f'Unsupported encoder down_block_type: {down_block_type}')
        block_args = list(block_args or [{} for _ in range(5)])
        if len(block_args) != 5:
            raise ValueError('block_args must contain five entries')
        self.input_layer = sp.SparseLinear(self.in_channels, self.model_channels[0])
        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        for level in range(5):
            args = dict(block_args[level])
            self.stages.append(nn.ModuleList([
                SparseConvNeXtBlock3d(self.model_channels[level], **args)
                for _ in range(int(num_blocks[level]))
            ]))
            if level < 4:
                down_kwargs = dict(args)
                down_kwargs.update(down_block_args or {})
                self.downs.append(SparseK2AttnConvDownResBlock3d(
                    self.model_channels[level], self.model_channels[level + 1], **down_kwargs
                ))
        self.to_latent = sp.SparseLinear(self.model_channels[-1], 2 * self.latent_channels)
        self._initialize_weights()
        if use_fp16:
            self.convert_to_fp16()


class SparsePBRSCVAEAttnDownModel(SparsePBRSCVAEModel):
    """encoder 用 attn conv k2s2 下采样, decoder 复用原 SparsePBRSCVAEDecoder。

    forward / kl_loss / device 继承父类, 输出接口不变
    (``{recon, mu, logvar, z, kl_loss}``), 可直接接原 trainers。
    """

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 6,
        encoder: Optional[dict] = None,
        decoder: Optional[dict] = None,
        use_fp16: bool = False,
        **kwargs,
    ):
        nn.Module.__init__(self)
        if kwargs:
            print(f"[SparsePBRSCVAEAttnDownModel] ignored: {list(kwargs.keys())}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.use_fp16 = bool(use_fp16)

        enc_args = dict(encoder or {})
        enc_args.setdefault('in_channels', self.in_channels)
        dec_args = dict(decoder or {})
        dec_args.setdefault('out_channels', self.out_channels)
        enc_args['use_fp16'] = bool(use_fp16)
        dec_args['use_fp16'] = bool(use_fp16)
        self.encoder = SparsePBRSCVAEAttnDownEncoder(**enc_args)
        self.decoder = SparsePBRSCVAEDecoder(**dec_args)
        n_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(
            f"[SparsePBRSCVAEAttnDownModel] enc_channels={self.encoder.model_channels}, "
            f"latent={self.encoder.latent_channels}, dec_channels={self.decoder.model_channels}, "
            f"in={self.in_channels} out={self.out_channels}, params={n_params:.1f}M"
        )