"""Sparse 512^3 surface PBR voxel U-Net + DiT bottleneck (attn conv mean 版)。

SparsePBRUNetTapConvDiTModel / SparsePBRUNetSpConvDiTModel 的平行版本:
UNet 卷积全部换成 k2attn_down SCVAE config 同款 attn conv, query_mode 固定 'mean':
- k3s1 残差块: SparseAttnConvBlock (norm + attn conv k3s1), 分派与 conv_attn 后端
  一致 (Cout≤256 全融合核; 高通道默认分块 checkpoint, SP_ATTN_HIGHC_FUSED=1 全融合);
- k2s2 下采样: SparseAttnConvDownsample (norm + SPAttnConv3d k2s2)。融合核反向
  gfeats 按 N_out 分配仅 stride=1 安全, 故下采样恒走 SPAttnConv3d; 输出坐标 =
  unique(input_coords//2) sorted, 直接复用 _parent_coords_and_cache 建上采样 cache。
DiT bottleneck (ModulatedSparseTransformerCrossBlock) 与原版结构/参数名一致。

query_mode 恒 'mean' (不读 SP_ATTN_QUERY_MODE); compute_dtype 经 attn_compute_dtype
配置 (默认 bf16)。与 tap-a / 标准 spconv 版 checkpoint 不互载; DiT blocks.* 键名一致。
"""
from __future__ import annotations

import os
from typing import List, Literal, Optional, Union

import torch
import torch.nn as nn

from ..modules.norm import LayerNorm32
from ..modules import sparse as sp
from ..modules.sparse.conv.sp_attn_conv import SPAttnConv3d
from ..modules.sparse.conv.sp_attn_conv_fused import SPFusedAttnConv3d
from ..modules.sparse.conv.sp_attn_conv_fused_highc import SPFusedAttnConv3dHighC
from .pbr_sparse_scvae import _parent_coords_and_cache
from .pbr_sparse_unet_dit import SparsePBRUNetDiTModel

__all__ = [
    'SparseAttnConvBlock',
    'SparseAttnConvDownsample',
    'SparsePBRUNetAttnConvDiTModel',
]


def _run_attn(conv, h: sp.SparseTensor) -> sp.SparseTensor:
    """fp32 输入 + 关 autocast 跑 attn conv, 输出转回原 dtype。

    SPAttnConv3d 非 chunk 路径 v+bias 存在 fp16+fp32→fp32 提升而 vd 按输入
    dtype 分配的陷阱 (SCVAE ≤256 恒走融合核不踩); 统一 fp32 _scatter/tail,
    value GEMM 仍经 compute_dtype 内部 bf16。cast 可导, 梯度不断。
    """
    dt = h.feats.dtype
    h32 = h.replace(h.feats.float()) if dt != torch.float32 else h
    with torch.autocast('cuda', enabled=False):
        out = conv(h32)
    if out.feats.dtype != dt:
        out = out.replace(out.feats.to(dt))
    return out


def _make_attn_conv(in_channels: int, out_channels: int, kernel_size: int,
                    stride: int, compute_dtype: str):
    """mean 模式 attn conv; k3s1 分派同 conv_attn 后端, k2s2 恒 SPAttnConv3d。"""
    kw = {'query_mode': 'mean', 'compute_dtype': compute_dtype}
    if stride == 1 and out_channels <= 256:
        return SPFusedAttnConv3d(in_channels, out_channels, kernel_size, stride, bias=True,
                                 grad_w_mode=os.environ.get('SP_ATTN_GRAD_W_MODE', 'atomic'), **kw)
    if stride == 1 and os.environ.get('SP_ATTN_HIGHC_FUSED', '0') == '1':
        return SPFusedAttnConv3dHighC(in_channels, out_channels, kernel_size, stride, bias=True, **kw)
    return SPAttnConv3d(in_channels, out_channels, kernel_size, stride, bias=True, **kw)


class SparseAttnConvBlock(nn.Module):
    """norm + attn conv(mean, k3s1) 残差块。"""

    def __init__(self, channels: int, compute_dtype: str = 'bf16'):
        super().__init__()
        self.norm = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.conv = _make_attn_conv(channels, channels, 3, 1, compute_dtype)

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        h = x.replace(self.norm(x.feats))
        if h.feats.shape[0] == 0:
            dep = self.conv.weight.sum() * 0.0
            return x + h.replace(h.feats.new_zeros(0, self.conv.out_channels) + dep)
        return x + _run_attn(self.conv, h)


class SparseAttnConvDownsample(nn.Module):
    """norm + SPAttnConv3d(mean, k2s2) 下采样, 返回 (h, 上采样 cache)。

    输出坐标 = unique(input_coords//2) sorted, 与 _parent_coords_and_cache 同序,
    cache (coords/layout/inverse/child) 供 CachedChannelUpsample 复用。
    """

    def __init__(self, in_channels: int, out_channels: int, compute_dtype: str = 'bf16'):
        super().__init__()
        self.norm = LayerNorm32(in_channels, elementwise_affine=False, eps=1e-6)
        # 融合核反向仅 stride=1 安全, k2s2 恒走 SPAttnConv3d
        self.conv = SPAttnConv3d(in_channels, out_channels, 2, 2,
                                 query_mode='mean', compute_dtype=compute_dtype)

    def forward(self, x: sp.SparseTensor):
        h = x.replace(self.norm(x.feats))
        parent_coords, cache = _parent_coords_and_cache(x)
        if h.feats.shape[0] == 0:
            dep = self.conv.weight.sum() * 0.0
            out = h.replace(h.feats.new_zeros(0, self.conv.out_channels) + dep)
            return out, cache
        out = _run_attn(self.conv, h)
        assert torch.equal(out.coords, parent_coords), 'attn down 输出坐标与 parent 不一致'
        # SPAttnConv3d stride=2 输出继承输入 layout (原算子行为, 不改原代码):
        # token 数已变, 重建 SparseTensor 交由 coords 自动推导 layout,
        # 否则 DiT adaLN 按 layout 广播行数错
        out = sp.SparseTensor(out.feats, out.coords, out.shape)
        return out, cache


class SparsePBRUNetAttnConvDiTModel(SparsePBRUNetDiTModel):
    """U-Net/DiT 变体: UNet 卷积全部为 attn conv mean 模式。

    ``num_blocks`` 控制各分辨率残差块数 (如 [0, 4, 8, 16] 对应 512/256/128/64),
    ``dit_blocks`` 控制 DiT bottleneck 深度。
    """

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 6,
        model_channels: int = 768,
        stage_channels: Optional[List[int]] = None,
        cond_channels: int = 1024,
        num_blocks: Union[int, List[int]] = None,
        dit_blocks: int = 12,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4.0,
        pe_mode: Literal["rope"] = "rope",
        attn_mode: str = "windowed",
        window_size: int = 32,
        full_attn_threshold: int = 8192,
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        num_context_registers: int = 0,
        context_start_block: int = 0,
        attn_compute_dtype: str = 'bf16',
        **kwargs,
    ):
        if num_blocks is None:
            conv_blocks = [0, 4, 8, 16]
        elif isinstance(num_blocks, int):
            conv_blocks = [0, 0, 0, int(num_blocks)]
        else:
            conv_blocks = [int(x) for x in num_blocks]
        if len(conv_blocks) != 4:
            raise ValueError("num_blocks must be an int or a list of 4 conv-block counts.")
        self.conv_blocks_per_stage = conv_blocks
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            model_channels=model_channels,
            stage_channels=stage_channels,
            cond_channels=cond_channels,
            num_blocks=dit_blocks,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            mlp_ratio=mlp_ratio,
            pe_mode=pe_mode,
            attn_mode=attn_mode,
            window_size=window_size,
            full_attn_threshold=full_attn_threshold,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
            qk_rms_norm_cross=qk_rms_norm_cross,
            num_context_registers=num_context_registers,
            context_start_block=context_start_block,
            **kwargs,
        )
        c0, c1, c2, c3 = self.stage_channels
        self.stage0_blocks = nn.ModuleList([SparseAttnConvBlock(c0, attn_compute_dtype) for _ in range(conv_blocks[0])])
        self.stage1_blocks = nn.ModuleList([SparseAttnConvBlock(c1, attn_compute_dtype) for _ in range(conv_blocks[1])])
        self.stage2_blocks = nn.ModuleList([SparseAttnConvBlock(c2, attn_compute_dtype) for _ in range(conv_blocks[2])])
        self.stage3_blocks = nn.ModuleList([SparseAttnConvBlock(c3, attn_compute_dtype) for _ in range(conv_blocks[3])])
        self.up_stage2_blocks = nn.ModuleList([SparseAttnConvBlock(c2, attn_compute_dtype) for _ in range(conv_blocks[2])])
        self.up_stage1_blocks = nn.ModuleList([SparseAttnConvBlock(c1, attn_compute_dtype) for _ in range(conv_blocks[1])])
        self.up_stage0_blocks = nn.ModuleList([SparseAttnConvBlock(c0, attn_compute_dtype) for _ in range(conv_blocks[0])])
        self.down0 = SparseAttnConvDownsample(c0, c1, attn_compute_dtype)
        self.down1 = SparseAttnConvDownsample(c1, c2, attn_compute_dtype)
        self.down2 = SparseAttnConvDownsample(c2, c3, attn_compute_dtype)
        self.down_proj0 = nn.Identity()
        self.down_proj1 = nn.Identity()
        self.down_proj2 = nn.Identity()
        if use_fp16:
            self.convert_to_fp16()
        n_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"[SparsePBRUNetAttnConvDiTModel] conv_blocks={conv_blocks}, dit_blocks={dit_blocks}, "
              f"query_mode=mean, compute_dtype={attn_compute_dtype}, params={n_params:.1f}M")

    def _apply_blocks(self, x: sp.SparseTensor, blocks: nn.ModuleList) -> sp.SparseTensor:
        for block in blocks:
            x = block(x)
        return x

    def forward(self, x: sp.SparseTensor, t: torch.Tensor, cond: torch.Tensor, **kwargs) -> sp.SparseTensor:
        runtime_dtype = self._runtime_dtype(x.feats.device)
        if cond is not None:
            cond = cond.type(runtime_dtype)

        h0 = x.replace(self.input_proj(x.feats).type(runtime_dtype))
        h0 = self._apply_blocks(h0, self.stage0_blocks)
        h1, cache0 = self.down0(h0)
        h1 = self._apply_blocks(h1, self.stage1_blocks)
        h2, cache1 = self.down1(h1)
        h2 = self._apply_blocks(h2, self.stage2_blocks)
        h, cache2 = self.down2(h2)
        h = self._apply_blocks(h, self.stage3_blocks)

        t_emb = self.t_embedder(t * 1000).type(runtime_dtype)
        context = self._with_context_registers(cond, t.shape[0], runtime_dtype) if cond is not None else None
        for i, block in enumerate(self.blocks):
            ctx = context if (self.num_context_registers > 0 and i >= self.context_start_block) else cond
            h = block(h, t_emb, ctx)

        h = h.replace(self.final_norm(h.feats).type(runtime_dtype))
        h = self.up2(h, cache2)
        h = h.replace(self.up_refine2((h.feats + h2.feats).type(runtime_dtype)).type(runtime_dtype))
        h = self._apply_blocks(h, self.up_stage2_blocks)
        h = self.up1(h, cache1)
        h = h.replace(self.up_refine1((h.feats + h1.feats).type(runtime_dtype)).type(runtime_dtype))
        h = self._apply_blocks(h, self.up_stage1_blocks)
        h = self.up0(h, cache0)
        h = h.replace(self.up_refine0((h.feats + h0.feats).type(runtime_dtype)).type(runtime_dtype))
        h = self._apply_blocks(h, self.up_stage0_blocks)
        out = self.output(h.feats.type(x.dtype))
        return x.replace(out)