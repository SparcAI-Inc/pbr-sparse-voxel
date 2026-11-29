"""Modulated Sparse Transformer Cross Block (UNet DiT bottleneck 用)。

从 G-PAINTER ``gpainter/modules/sparse/transformer/modulated.py`` +
``transformer/blocks.py`` + ``attention/modules.py`` 精简移植:
- self-attn 复用 window_attn.SparseMultiHeadAttention (SDPA 版, full/windowed);
- cross-attn 用 SDPA 逐 batch 全注意力 (query=稀疏 token, key/value=dense
  context [B, L, Ctx]), 替代 flash_attn varlen;
- FFN 为 SwiGLU (w_gate/w_up/w_down, hidden=round8(2/3·mlp_ratio·C));
- adaLN_modulation: SiLU + Linear(C, 9C), 9 组 shift/scale/gate。

参数名与 gpainter 原实现一致 (self_attn.to_qkv / cross_attn.to_q / to_kv /
mlp.w_gate / adaLN_modulation.1 等), DiT 部分 state_dict 可互载。
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .basic import SparseTensor
from .window_attn import SparseMultiHeadAttention, SparseMultiHeadRMSNorm
from ..norm import LayerNorm32

__all__ = [
    'SparseSwiGLUFFN',
    'SparseCrossAttention',
    'ModulatedSparseTransformerCrossBlock',
]


class SparseSwiGLUFFN(nn.Module):
    """SwiGLU(x) = SiLU(W_gate·x) ⊙ (W_up·x) → W_down (参数量 ≈ 普通 GELU FFN)。"""

    def __init__(self, channels: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(channels * mlp_ratio * 2 / 3)
        hidden = ((hidden + 7) // 8) * 8
        self.w_gate = nn.Linear(channels, hidden)
        self.w_up = nn.Linear(channels, hidden)
        self.w_down = nn.Linear(hidden, channels)

    def forward(self, x: SparseTensor) -> SparseTensor:
        gate = self.w_gate(x.feats)
        up = self.w_up(x.feats)
        return x.replace(self.w_down(F.silu(gate) * up))


class SparseCrossAttention(nn.Module):
    """稀疏 query × dense context 的全注意力 (SDPA 版, 逐 batch)。

    x.feats: [T, C]; context: [B, L, Ctx]。参数名与 gpainter cross 分支一致:
    to_q / to_kv / to_out / q_rms_norm / k_rms_norm。
    """

    def __init__(
        self,
        channels: int,
        ctx_channels: int,
        num_heads: int,
        qkv_bias: bool = True,
        qk_rms_norm: bool = False,
    ):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.qk_rms_norm = qk_rms_norm
        self.to_q = nn.Linear(channels, channels, bias=qkv_bias)
        self.to_kv = nn.Linear(ctx_channels, channels * 2, bias=qkv_bias)
        if qk_rms_norm:
            self.q_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)
        self.to_out = nn.Linear(channels, channels)

    def forward(self, x: SparseTensor, context: torch.Tensor) -> SparseTensor:
        B = x.shape[0]
        q = self.to_q(x.feats).reshape(-1, self.num_heads, self.head_dim)   # [T, H, C]
        kv = self.to_kv(context).reshape(B, -1, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)                                             # [B, L, H, C]
        if self.qk_rms_norm:
            q = self.q_rms_norm(q)
            k = self.k_rms_norm(k)
        outs = []
        for i in range(B):
            sl = x.layout[i]
            qi = q[sl].transpose(0, 1).unsqueeze(0)                         # [1, H, Lq, C]
            ki = k[i].transpose(0, 1).unsqueeze(0)                          # [1, H, Lk, C]
            vi = v[i].transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(qi, ki, vi)
            outs.append(o.squeeze(0).transpose(0, 1))                       # [Lq, H, C]
        h = torch.cat(outs, dim=0).reshape(-1, self.channels)
        return x.replace(self.to_out(h))


class ModulatedSparseTransformerCrossBlock(nn.Module):
    """MSA + MCA + SwiGLU FFN, adaLN 调制 (t_emb), 可选 checkpoint。

    与 gpainter 同名块结构/参数命名一致; serialize_mode / cross_attn_topk /
    use_moe 等高级选项目前不支持 (传入非默认值会报错), full_attn_threshold
    仅为兼容保留 (windowed 模式恒走窗口注意力, 与原版 forward 行为一致)。
    """

    def __init__(
        self,
        channels: int,
        ctx_channels: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_mode: str = "windowed",
        window_size: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        use_checkpoint: bool = False,
        use_rope: bool = False,
        use_rope_cross: bool = False,
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        qkv_bias: bool = True,
        share_mod: bool = False,
        full_attn_threshold: int = 8192,
        cross_attn_topk: int = 0,
        use_moe: bool = False,
        **kwargs,
    ):
        super().__init__()
        if use_moe or cross_attn_topk > 0:
            raise NotImplementedError("MoE / cross_attn_topk 未移植")
        if use_rope_cross:
            raise NotImplementedError("cross RoPE 未移植 (默认配置 use_rope_cross=False)")
        if attn_mode not in ("full", "windowed"):
            raise NotImplementedError(f"attn_mode={attn_mode} 未移植 (仅 full/windowed)")
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.norm1 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm3 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.self_attn = SparseMultiHeadAttention(
            channels,
            num_heads=num_heads,
            attn_mode=attn_mode,
            window_size=window_size,
            shift_window=shift_window,
            qkv_bias=qkv_bias,
            use_rope=use_rope,
            qk_rms_norm=qk_rms_norm,
        )
        self.cross_attn = SparseCrossAttention(
            channels,
            ctx_channels=ctx_channels,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_rms_norm=qk_rms_norm_cross,
        )
        self.mlp = SparseSwiGLUFFN(channels, mlp_ratio=mlp_ratio)
        if not share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(channels, 9 * channels, bias=True)
            )

    def _forward(self, x: SparseTensor, mod: torch.Tensor, context: torch.Tensor) -> SparseTensor:
        if self.share_mod:
            (shift_msa, scale_msa, gate_msa, shift_mca, scale_mca, gate_mca,
             shift_mlp, scale_mlp, gate_mlp) = mod.chunk(9, dim=1)
        else:
            (shift_msa, scale_msa, gate_msa, shift_mca, scale_mca, gate_mca,
             shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(mod).chunk(9, dim=1)
        h = x.replace(self.norm1(x.feats))
        h = h * (1 + scale_msa) + shift_msa
        h = self.self_attn(h)
        h = h * gate_msa
        x = x + h
        h = x.replace(self.norm2(x.feats))
        h = h * (1 + scale_mca) + shift_mca
        h = self.cross_attn(h, context)
        h = h * gate_mca
        x = x + h
        h = x.replace(self.norm3(x.feats))
        h = h * (1 + scale_mlp) + shift_mlp
        h = self.mlp(h)
        h = h * gate_mlp
        x = x + h
        return x

    def forward(self, x: SparseTensor, mod: torch.Tensor, context: torch.Tensor) -> SparseTensor:
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, mod, context, use_reentrant=False)
        return self._forward(x, mod, context)