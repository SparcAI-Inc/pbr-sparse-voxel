"""Sparse 512^3 surface PBR voxel U-Net + DiT bottleneck (TapConv a 版)。

移植自 G-PAINTER ``gpainter/models/pbr_sparse_unet_dit.py`` 的
SparsePBRUNetDiTModel / SparsePBRUNetAttnConvDiTModel, 唯一算子差异:
原版 UNet 的 SparseAttnConv3d (逐 offset Linear + query softmax 注意力聚合)
全部替换为 pbr 的 SPTapConv3d scheme='a' (spconv 式逐 tap 相乘求和
+ 逐 tap bias, 主路默认走 spconv 原生核, SP_TAP_A_FLEX=1 可切 FlexGEMM):
- k3s1 残差块: SparseTapConvBlock (norm + SPTapConv3d k3s1);
- k2s2 下采样: SparseTapConvDownsample (norm + SPTapConv3d k2s2), 另建
  上采样 cache (coords/layout/inverse/child) 供 CachedChannelUpsample 复用。
DiT bottleneck (ModulatedSparseTransformerCrossBlock) 与原版结构/参数名一致。

注意: 卷积语义已从注意力加权聚合变为固定权重卷积, 与原版 attnconv checkpoint
不互载 (conv 参数形状/含义不同); DiT blocks.* 部分键名一致。
"""
from __future__ import annotations

from typing import List, Literal, Optional, Tuple, Union

import torch
import torch.nn as nn

from ..modules.norm import LayerNorm32
from ..modules.utils import convert_module_to_f16, convert_module_to_f32
from ..modules import sparse as sp
from ..modules.sparse.conv.sp_tap_conv import SPTapConv3d
from ..modules.sparse.transformer import ModulatedSparseTransformerCrossBlock
from .dense_flow import TimestepEmbedder

__all__ = [
    'SparseAverageDownsample',
    'CachedChannelUpsample',
    'SparseTapConvBlock',
    'SparseTapConvDownsample',
    'SparsePBRUNetDiTModel',
    'SparsePBRUNetTapConvDiTModel',
]


class SparseAverageDownsample(nn.Module):
    """Sparse factor-2 average downsample with explicit upsample cache."""

    def __init__(self, factor: int = 2):
        super().__init__()
        self.factor = int(factor)

    def forward(self, x: sp.SparseTensor):
        coords = x.coords
        batch = coords[:, 0]
        xyz = coords[:, 1:].long()
        parent_xyz = torch.div(xyz, self.factor, rounding_mode="floor")
        max_xyz = parent_xyz.max(dim=0).values + 1
        stride_yz = max_xyz[1] * max_xyz[2]
        stride_z = max_xyz[2]
        code = batch.long() * (max_xyz[0] * stride_yz) + parent_xyz[:, 0] * stride_yz + parent_xyz[:, 1] * stride_z + parent_xyz[:, 2]
        unique, inverse = torch.unique(code, sorted=True, return_inverse=True)

        new_feats = torch.zeros(unique.shape[0], x.feats.shape[1], dtype=x.feats.dtype, device=x.feats.device)
        new_feats.scatter_reduce_(
            0,
            inverse[:, None].expand(-1, x.feats.shape[1]),
            x.feats,
            reduce="mean",
            include_self=False,
        )
        new_batch = unique // (max_xyz[0] * stride_yz)
        rem = unique % (max_xyz[0] * stride_yz)
        new_x = rem // stride_yz
        rem = rem % stride_yz
        new_y = rem // stride_z
        new_z = rem % stride_z
        new_coords = torch.stack([new_batch, new_x, new_y, new_z], dim=1).to(dtype=coords.dtype)
        out = sp.SparseTensor(new_feats, new_coords, x.shape)
        cache = {
            "coords": x.coords,
            "layout": x.layout,
            "inverse": inverse,
            "child": (xyz % self.factor).to(torch.long),
        }
        return out, cache


class CachedChannelUpsample(nn.Module):
    """Upsample using downsample cache and project coarse channels to 8 child features."""

    def __init__(self, in_channels: int, out_channels: int, factor: int = 2):
        super().__init__()
        self.factor = int(factor)
        self.out_channels = int(out_channels)
        self.proj = nn.Linear(in_channels, (self.factor ** 3) * out_channels)

    def forward(self, x: sp.SparseTensor, cache: dict) -> sp.SparseTensor:
        child = cache["child"]
        child_idx = child[:, 0] + self.factor * child[:, 1] + (self.factor ** 2) * child[:, 2]
        packed = self.proj(x.feats).reshape(x.feats.shape[0], self.factor ** 3, self.out_channels)
        new_feats = packed[cache["inverse"], child_idx]
        out = sp.SparseTensor(new_feats, cache["coords"], x.shape, cache["layout"])
        return out


class SparseTapConvBlock(nn.Module):
    """norm + SPTapConv3d(a, k3s1) 残差块 (替换原 SparseAttnConvBlock)。"""

    def __init__(self, channels: int, compute_dtype: str = 'bf16'):
        super().__init__()
        self.norm = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.conv = SPTapConv3d(channels, channels, kernel_size=3, stride=1,
                                scheme='a', compute_dtype=compute_dtype)

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        h = x.replace(self.norm(x.feats))
        return x + self.conv(h)


class SparseTapConvDownsample(nn.Module):
    """norm + SPTapConv3d(a, k2s2) 下采样 (替换原 SparseAttnConvDownsample)。

    额外构建上采样 cache: 以 conv 实际输出坐标为准做 searchsorted 反查,
    不依赖输出行序假设。
    """

    def __init__(self, in_channels: int, out_channels: int, compute_dtype: str = 'bf16'):
        super().__init__()
        self.norm = LayerNorm32(in_channels, elementwise_affine=False, eps=1e-6)
        self.conv = SPTapConv3d(in_channels, out_channels, kernel_size=2, stride=2,
                                scheme='a', compute_dtype=compute_dtype)

    @staticmethod
    def _encode(coords: torch.Tensor, base: int) -> torch.Tensor:
        c = coords.long()
        return ((c[:, 0] * base + c[:, 1]) * base + c[:, 2]) * base + c[:, 3]

    def forward(self, x: sp.SparseTensor):
        h = x.replace(self.norm(x.feats))
        out = self.conv(h)
        in_coords = x.coords
        out_coords = out.coords
        base = int(torch.cat([in_coords[:, 1:], out_coords[:, 1:]]).max().item()) + 2
        out_code = self._encode(out_coords, base)
        in_parent = in_coords.clone()
        in_parent[:, 1:] = torch.div(in_parent[:, 1:], 2, rounding_mode="floor")
        pos = torch.searchsorted(out_code, self._encode(in_parent, base))
        assert torch.equal(out_code[pos], self._encode(in_parent, base)), 'tap down 坐标反查失败'
        cache = {
            "coords": in_coords,
            "layout": x.layout,
            "inverse": pos,
            "child": (in_coords[:, 1:].long() % 2),
        }
        return out, cache


class SparsePBRUNetDiTModel(nn.Module):
    """Sparse 512^3 surface PBR voxel U-Net + DiT bottleneck (均值下采样基线版)。

    512 -> 256 -> 128 -> 64 三次 factor-2 下采样, bottleneck 跑稀疏 DiT,
    cache 引导上采样回原稀疏支撑。
    """

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 6,
        model_channels: int = 768,
        stage_channels: Optional[List[int]] = None,
        cond_channels: int = 1024,
        num_blocks: int = 12,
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
        **kwargs,
    ):
        super().__init__()
        if kwargs:
            print(f"[SparsePBRUNetDiTModel] ignored: {list(kwargs.keys())}")
        if stage_channels is None:
            stage_channels = [model_channels // 4, model_channels // 2, model_channels, model_channels]
        if len(stage_channels) != 4:
            raise ValueError("stage_channels must have 4 values: [512, 256, 128, 64] channel widths.")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.model_channels = int(model_channels)
        self.stage_channels = [int(c) for c in stage_channels]
        self.cond_channels = int(cond_channels)
        self.num_heads = num_heads or model_channels // int(num_head_channels or 64)
        self.use_fp16 = bool(use_fp16)
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.num_context_registers = int(num_context_registers)
        self.context_start_block = int(context_start_block)

        c0, c1, c2, c3 = self.stage_channels
        self.input_proj = nn.Linear(self.in_channels, c0)
        self.down0 = SparseAverageDownsample(2)
        self.down_proj0 = nn.Linear(c0, c1)
        self.down1 = SparseAverageDownsample(2)
        self.down_proj1 = nn.Linear(c1, c2)
        self.down2 = SparseAverageDownsample(2)
        self.down_proj2 = nn.Linear(c2, c3)

        self.t_embedder = TimestepEmbedder(c3)
        self.blocks = nn.ModuleList([
            ModulatedSparseTransformerCrossBlock(
                c3,
                cond_channels,
                num_heads=self.num_heads,
                mlp_ratio=mlp_ratio,
                attn_mode=attn_mode,
                window_size=window_size,
                shift_window=(
                    (0, 0, 0) if i % 2 == 0 else (window_size // 2, window_size // 2, window_size // 2)
                ) if attn_mode == "windowed" else None,
                full_attn_threshold=full_attn_threshold,
                use_checkpoint=use_checkpoint,
                use_rope=(pe_mode == "rope"),
                qk_rms_norm=qk_rms_norm,
                qk_rms_norm_cross=qk_rms_norm_cross,
            ) for i in range(num_blocks)
        ])
        self.final_norm = LayerNorm32(c3, elementwise_affine=False, eps=1e-6)

        self.up2 = CachedChannelUpsample(c3, c2, 2)
        self.up_refine2 = nn.Sequential(nn.Linear(c2, c2), nn.GELU(), nn.Linear(c2, c2))
        self.up1 = CachedChannelUpsample(c2, c1, 2)
        self.up_refine1 = nn.Sequential(nn.Linear(c1, c1), nn.GELU(), nn.Linear(c1, c1))
        self.up0 = CachedChannelUpsample(c1, c0, 2)
        self.up_refine0 = nn.Sequential(nn.Linear(c0, c0), nn.GELU(), nn.Linear(c0, c0))
        self.output = nn.Sequential(nn.Linear(c0, c0), nn.GELU(), nn.Linear(c0, self.out_channels))

        if self.num_context_registers > 0:
            self.context_registers = nn.Parameter(torch.randn(1, self.num_context_registers, cond_channels) * 0.02)
            self.context_register_pos = nn.Parameter(torch.randn(1, self.num_context_registers, cond_channels) * 0.02)

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()
        n_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(
            f"[SparsePBRUNetDiTModel] channels={self.stage_channels}, bottleneck={c3}, "
            f"blocks={num_blocks}, heads={self.num_heads}, attn={attn_mode}, w={window_size}, "
            f"fp16={use_fp16}, params={n_params:.1f}M"
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _runtime_dtype(self, device: torch.device) -> torch.dtype:
        if self.use_fp16:
            return self.dtype
        if device.type == "cuda":
            try:
                if torch.is_autocast_enabled("cuda"):
                    return torch.get_autocast_dtype("cuda")
            except TypeError:
                if torch.is_autocast_enabled():
                    return torch.get_autocast_gpu_dtype()
        return torch.float32

    def convert_to_fp16(self) -> None:
        self.blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        self.blocks.apply(convert_module_to_f32)

    def initialize_weights(self) -> None:
        def init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(init)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def _with_context_registers(self, cond: torch.Tensor, batch_size: int, dtype: torch.dtype) -> torch.Tensor:
        if self.num_context_registers <= 0:
            return cond
        registers = (self.context_registers + self.context_register_pos).expand(batch_size, -1, -1).type(dtype)
        return torch.cat([registers, cond], dim=1)

    def forward(self, x: sp.SparseTensor, t: torch.Tensor, cond: torch.Tensor, **kwargs) -> sp.SparseTensor:
        runtime_dtype = self._runtime_dtype(x.feats.device)
        if cond is not None:
            cond = cond.type(runtime_dtype)

        h0 = x.replace(self.input_proj(x.feats).type(runtime_dtype))
        d1, cache0 = self.down0(h0)
        h1 = d1.replace(self.down_proj0(d1.feats).type(runtime_dtype))
        d2, cache1 = self.down1(h1)
        h2 = d2.replace(self.down_proj1(d2.feats).type(runtime_dtype))
        d3, cache2 = self.down2(h2)
        h = d3.replace(self.down_proj2(d3.feats).type(runtime_dtype))

        t_emb = self.t_embedder(t * 1000).type(runtime_dtype)
        context = self._with_context_registers(cond, t.shape[0], runtime_dtype) if cond is not None else None
        for i, block in enumerate(self.blocks):
            ctx = context if (self.num_context_registers > 0 and i >= self.context_start_block) else cond
            h = block(h, t_emb, ctx)

        h = h.replace(self.final_norm(h.feats).type(runtime_dtype))
        h = self.up2(h, cache2)
        h = h.replace(self.up_refine2((h.feats + h2.feats).type(runtime_dtype)).type(runtime_dtype))
        h = self.up1(h, cache1)
        h = h.replace(self.up_refine1((h.feats + h1.feats).type(runtime_dtype)).type(runtime_dtype))
        h = self.up0(h, cache0)
        h = h.replace(self.up_refine0((h.feats + h0.feats).type(runtime_dtype)).type(runtime_dtype))
        out = self.output(h.feats.type(x.dtype))
        return x.replace(out)


class SparsePBRUNetTapConvDiTModel(SparsePBRUNetDiTModel):
    """U-Net/DiT 变体: UNet 卷积全部为 SPTapConv3d scheme='a' (spconv 式)。

    ``num_blocks`` 控制各分辨率残差块数 (如 [0, 4, 8, 16] 对应 512/256/128/64),
    ``dit_blocks`` 控制 DiT bottleneck 深度。主路分派由环境变量控制:
    SP_TAP_A_FAST=1 (默认) spconv 原生核; SP_TAP_A_FLEX=1 且 cin≥128 走 FlexGEMM。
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
        tap_compute_dtype: str = 'bf16',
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
        self.stage0_blocks = nn.ModuleList([SparseTapConvBlock(c0, tap_compute_dtype) for _ in range(conv_blocks[0])])
        self.stage1_blocks = nn.ModuleList([SparseTapConvBlock(c1, tap_compute_dtype) for _ in range(conv_blocks[1])])
        self.stage2_blocks = nn.ModuleList([SparseTapConvBlock(c2, tap_compute_dtype) for _ in range(conv_blocks[2])])
        self.stage3_blocks = nn.ModuleList([SparseTapConvBlock(c3, tap_compute_dtype) for _ in range(conv_blocks[3])])
        self.up_stage2_blocks = nn.ModuleList([SparseTapConvBlock(c2, tap_compute_dtype) for _ in range(conv_blocks[2])])
        self.up_stage1_blocks = nn.ModuleList([SparseTapConvBlock(c1, tap_compute_dtype) for _ in range(conv_blocks[1])])
        self.up_stage0_blocks = nn.ModuleList([SparseTapConvBlock(c0, tap_compute_dtype) for _ in range(conv_blocks[0])])
        self.down0 = SparseTapConvDownsample(c0, c1, tap_compute_dtype)
        self.down1 = SparseTapConvDownsample(c1, c2, tap_compute_dtype)
        self.down2 = SparseTapConvDownsample(c2, c3, tap_compute_dtype)
        self.down_proj0 = nn.Identity()
        self.down_proj1 = nn.Identity()
        self.down_proj2 = nn.Identity()
        if use_fp16:
            self.convert_to_fp16()
        n_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"[SparsePBRUNetTapConvDiTModel] conv_blocks={conv_blocks}, dit_blocks={dit_blocks}, params={n_params:.1f}M")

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