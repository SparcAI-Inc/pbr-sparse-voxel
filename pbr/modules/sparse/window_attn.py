"""窗口化稀疏自注意力 + Transformer block (DiT VAE 的 K2DiTStage 组成)。

从 G-PAINTER ``gpainter/modules/sparse/attention`` 与 ``transformer/blocks.py``
精简而来 (与 code/texture_test/window_attn.py 同源)。核心改动: 用
``F.scaled_dot_product_attention`` (SDPA) 替代 flash_attn / xformers,
无需任何编译依赖, 数值上与 varlen flash attention 等价
(softmax 只在窗口内有效 token 上计算)。

保留的原实现要点:
- 窗口划分: 坐标加 shift 后整除 window_size 得到窗口 id, argsort 重排成
  窗口连续布局, 结果缓存进 spatial_cache 跨 block 复用;
- 相邻 block 交替 shift_window = (0,0,0) / (w//2,)*3 (Swin 风格);
- 3D RoPE (TRELLIS.2 风格, 按体素 xyz 坐标旋转 q/k);
- qk_rms_norm (逐 head 的 RMS 归一化)。

参数名与原实现一致 (to_qkv / q_rms_norm.gamma / to_out / norm1 / norm2 / mlp.mlp.*),
state_dict 可直接互载。
"""
from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .basic import SparseTensor
from ..norm import LayerNorm32

__all__ = [
    'calc_window_partition',
    'sparse_windowed_sdpa',
    'sparse_full_sdpa',
    'SparseRotaryPositionEmbedder',
    'SparseMultiHeadAttention',
    'SparseTransformerBlock',
    'K2DiTStage',
]


def calc_window_partition(
    tensor: SparseTensor,
    window_size: Union[int, Tuple[int, ...]],
    shift_window: Union[int, Tuple[int, ...]] = 0,
):
    """计算窗口划分: 返回 gather/scatter 索引、cu_seqlens、最大窗口长度等。"""
    DIM = tensor.coords.shape[1] - 1
    device = tensor.device
    shift_window = (shift_window,) * DIM if isinstance(shift_window, int) else shift_window
    window_size = (window_size,) * DIM if isinstance(window_size, int) else window_size
    shifted_coords = tensor.coords.clone().detach()
    shifted_coords[:, 1:] += torch.tensor(shift_window, device=device, dtype=torch.int32).unsqueeze(0)

    MAX_COORDS = shifted_coords[:, 1:].max(dim=0).values.tolist()
    NUM_WINDOWS = [math.ceil((mc + 1) / ws) for mc, ws in zip(MAX_COORDS, window_size)]
    OFFSET = torch.cumprod(torch.tensor([1] + NUM_WINDOWS[::-1]), dim=0).tolist()[::-1]

    shifted_coords[:, 1:] //= torch.tensor(window_size, device=device, dtype=torch.int32).unsqueeze(0)
    shifted_indices = (shifted_coords * torch.tensor(OFFSET, device=device, dtype=torch.int32).unsqueeze(0)).sum(dim=1)
    fwd_indices = torch.argsort(shifted_indices)
    bwd_indices = torch.empty_like(fwd_indices)
    bwd_indices[fwd_indices] = torch.arange(fwd_indices.shape[0], device=device)

    seq_lens_full = torch.bincount(shifted_indices)
    mask = seq_lens_full != 0
    seq_lens = seq_lens_full[mask]
    cu_seqlens = torch.zeros(seq_lens.shape[0] + 1, device=device, dtype=torch.int32)
    torch.cumsum(seq_lens, dim=0, out=cu_seqlens[1:])
    max_seqlen = int(seq_lens.max().item())
    return fwd_indices, bwd_indices, cu_seqlens, max_seqlen


def sparse_windowed_sdpa(
    qkv: SparseTensor,
    window_size: int,
    shift_window: Tuple[int, int, int] = (0, 0, 0),
) -> SparseTensor:
    """窗口化自注意力 (SDPA 版)。qkv.feats: [T, 3, H, C]。

    实现: gather 成窗口连续 → pad 到 [W, L, 3, H, C] → 带 mask 的 SDPA →
    取回有效 token → scatter 回原顺序。padding query 行允许 attend 自身,
    避免整行 -inf 导致 NaN 梯度。
    """
    assert len(qkv.shape) == 4 and qkv.shape[1] == 3, f"Invalid qkv shape: {qkv.shape}"
    cache_name = f'window_partition_{window_size}_{shift_window}'
    cache = qkv.get_spatial_cache(cache_name)
    if cache is None or cache[0].shape[0] != qkv.feats.shape[0]:
        cache = calc_window_partition(qkv, window_size, shift_window)
        qkv.register_spatial_cache(cache_name, cache)
    fwd_indices, bwd_indices, cu_seqlens, max_seqlen = cache

    T = qkv.feats.shape[0]
    H, C = qkv.feats.shape[2], qkv.feats.shape[3]
    W = cu_seqlens.shape[0] - 1
    L = max_seqlen
    device = qkv.feats.device

    # 每个 token 的窗口 id 与窗口内位置
    token_ids = torch.arange(T, device=device)
    window_id = torch.searchsorted(cu_seqlens, token_ids, right=True) - 1
    pos_in_window = token_ids - cu_seqlens[window_id].long()

    # gather + pad
    gathered = torch.index_select(qkv.feats, 0, fwd_indices)          # [T, 3, H, C]
    padded = gathered.new_zeros(W, L, 3, H, C)
    padded[window_id, pos_in_window] = gathered
    valid = torch.zeros(W, L, dtype=torch.bool, device=device)
    valid[window_id, pos_in_window] = True

    # mask: 有效 key 可 attend; padding query 行额外允许 attend 自身 (防 NaN)
    eye = torch.eye(L, dtype=torch.bool, device=device)
    allow = valid[:, None, :] | (eye & ~valid[:, :, None])            # [W, L, L]
    attn_mask = torch.zeros(W, L, L, dtype=padded.dtype, device=device)
    attn_mask.masked_fill_(~allow, float('-inf'))

    q, k, v = padded.unbind(dim=2)                                    # 各 [W, L, H, C]
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=attn_mask[:, None],
    ).transpose(1, 2)                                                 # [W, L, H, C]

    # 取回有效 token 并 scatter 回原顺序
    out = out.reshape(W * L, H, C)[window_id * L + pos_in_window]
    out = torch.index_select(out, 0, bwd_indices)
    return qkv.replace(out)


def sparse_full_sdpa(qkv: SparseTensor) -> SparseTensor:
    """逐 batch 的全局自注意力 (attn_mode='full' 时用)。qkv.feats: [T, 3, H, C]。"""
    outs = []
    for i in range(qkv.shape[0]):
        sl = qkv.layout[i]
        f = qkv.feats[sl]                       # [L, 3, H, C]
        q, k, v = f.unbind(dim=1)
        o = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0),
        ).squeeze(0).transpose(0, 1)            # [L, H, C]
        outs.append(o)
    return qkv.replace(torch.cat(outs, dim=0))


class SparseRotaryPositionEmbedder(nn.Module):
    """3D 坐标 RoPE: 把 xyz 展平后按频率旋转 q/k 的复数表示。"""

    def __init__(self, head_dim: int, dim: int = 3, rope_freq: Tuple[float, float] = (1.0, 10000.0)):
        super().__init__()
        assert head_dim % 2 == 0, "Head dim must be divisible by 2"
        self.head_dim = head_dim
        self.dim = dim
        self.rope_freq = rope_freq
        self.freq_dim = head_dim // 2 // dim
        self.freqs = torch.arange(self.freq_dim, dtype=torch.float32) / self.freq_dim
        self.freqs = rope_freq[0] / (rope_freq[1] ** self.freqs)

    def _get_phases(self, indices: torch.Tensor) -> torch.Tensor:
        self.freqs = self.freqs.to(indices.device)
        phases = torch.outer(indices, self.freqs)
        return torch.polar(torch.ones_like(phases), phases)

    def _rotary_embedding(self, x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        x_rotated = x_complex * phases.unsqueeze(-2)
        return torch.view_as_real(x_rotated).reshape(*x_rotated.shape[:-1], -1).to(x.dtype)

    def forward(self, q: SparseTensor, k: Optional[SparseTensor] = None, use_spatial_coords: bool = True):
        assert q.coords.shape[-1] == self.dim + 1
        cache_key = f'rope_phase_{self.dim}d_freq{self.rope_freq[0]}-{self.rope_freq[1]}_hd{self.head_dim}_spatial{use_spatial_coords}'
        phases = q.get_spatial_cache(cache_key)
        if phases is None or phases.shape[0] != q.feats.shape[0]:
            coords = q.coords[:, 1:].float()
            phases = self._get_phases(coords.reshape(-1)).reshape(*coords.shape[:-1], -1)
            if phases.shape[-1] < self.head_dim // 2:
                padn = self.head_dim // 2 - phases.shape[-1]
                phases = torch.cat([phases, torch.polar(
                    torch.ones(*phases.shape[:-1], padn, device=phases.device),
                    torch.zeros(*phases.shape[:-1], padn, device=phases.device),
                )], dim=-1)
            q.register_spatial_cache(cache_key, phases)
        q_embed = q.replace(self._rotary_embedding(q.feats, phases))
        if k is None:
            return q_embed
        return q_embed, k.replace(self._rotary_embedding(k.feats, phases))


class SparseMultiHeadRMSNorm(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: Union[SparseTensor, torch.Tensor]) -> Union[SparseTensor, torch.Tensor]:
        # 兼容 dense 张量 (cross-attn 的 k 为 [B, L, H, C])
        feats_in = x.feats if isinstance(x, SparseTensor) else x
        feats = F.normalize(feats_in.float(), dim=-1)
        feats = feats * self.gamma.to(device=feats.device, dtype=feats.dtype) * self.scale
        feats = feats.to(feats_in.dtype)
        return x.replace(feats) if isinstance(x, SparseTensor) else feats


class SparseMultiHeadAttention(nn.Module):
    """稀疏多头自注意力 (精简: 仅 self-attention, full / windowed 两种模式)。"""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        attn_mode: str = "full",
        window_size: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        qkv_bias: bool = True,
        use_rope: bool = False,
        rope_freq: Tuple[float, float] = (1.0, 10000.0),
        qk_rms_norm: bool = False,
    ):
        super().__init__()
        assert channels % num_heads == 0
        assert attn_mode in ["full", "windowed"], f"Invalid attention mode: {attn_mode}"
        self.channels = channels
        self.head_dim = channels // num_heads
        self.num_heads = num_heads
        self.attn_mode = attn_mode
        self.window_size = window_size
        self.shift_window = shift_window
        self.use_rope = use_rope
        self.qk_rms_norm = qk_rms_norm

        self.to_qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        if self.qk_rms_norm:
            self.q_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)
        self.to_out = nn.Linear(channels, channels)
        if use_rope:
            self.rope = SparseRotaryPositionEmbedder(head_dim=self.head_dim, dim=3, rope_freq=rope_freq)

    def forward(self, x: SparseTensor) -> SparseTensor:
        qkv = x.replace(self.to_qkv(x.feats))
        qkv = qkv.reshape(3, self.num_heads, -1)                 # [T, 3, H, C]
        if self.use_rope:
            q, k, v = qkv.unbind(dim=1)
            q, k = self.rope(q, k)
            qkv = qkv.replace(torch.stack([q.feats, k.feats, v.feats], dim=1))
        if self.qk_rms_norm:
            q, k, v = qkv.unbind(dim=1)
            q = self.q_rms_norm(q)
            k = self.k_rms_norm(k)
            qkv = qkv.replace(torch.stack([q.feats, k.feats, v.feats], dim=1))
        if self.attn_mode == "full":
            h = sparse_full_sdpa(qkv)
        else:
            h = sparse_windowed_sdpa(qkv, self.window_size, shift_window=self.shift_window)
        h = h.reshape(-1)
        return h.replace(self.to_out(h.feats))


class SparseFeedForwardNet(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(channels * mlp_ratio), channels),
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        return x.replace(self.mlp(x.feats))


class SparseTransformerBlock(nn.Module):
    """Pre-LN Transformer block: MSA + FFN, 残差连接, 可选 checkpoint。"""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_mode: str = "full",
        window_size: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        use_checkpoint: bool = False,
        use_rope: bool = False,
        qk_rms_norm: bool = False,
        qkv_bias: bool = True,
        ln_affine: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.norm1 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.attn = SparseMultiHeadAttention(
            channels, num_heads=num_heads, attn_mode=attn_mode,
            window_size=window_size, shift_window=shift_window,
            qkv_bias=qkv_bias, use_rope=use_rope, qk_rms_norm=qk_rms_norm,
        )
        self.mlp = SparseFeedForwardNet(channels, mlp_ratio=mlp_ratio)

    def _forward(self, x: SparseTensor) -> SparseTensor:
        h = x.replace(self.norm1(x.feats))
        h = self.attn(h)
        x = x + h
        h = x.replace(self.norm2(x.feats))
        h = self.mlp(h)
        x = x + h
        return x

    def forward(self, x: SparseTensor) -> SparseTensor:
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class K2DiTStage(nn.Module):
    """一个分辨率 stage 的 DiT block 堆叠; windowed 模式下相邻 block 交替 shift。"""

    def __init__(
        self,
        channels: int,
        num_blocks: int,
        num_heads: int,
        mlp_ratio: float,
        attn_mode: str,
        window_size: int,
        use_checkpoint: bool,
        use_rope: bool,
        qk_rms_norm: bool,
    ):
        super().__init__()
        blocks = []
        for block_idx in range(int(num_blocks)):
            shift_window = None
            if attn_mode == "windowed":
                shift_window = (0, 0, 0) if block_idx % 2 == 0 else (window_size // 2,) * 3
            blocks.append(SparseTransformerBlock(
                channels, num_heads=num_heads, mlp_ratio=mlp_ratio,
                attn_mode=attn_mode, window_size=window_size, shift_window=shift_window,
                use_checkpoint=use_checkpoint, use_rope=use_rope, qk_rms_norm=qk_rms_norm,
            ))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: SparseTensor) -> SparseTensor:
        for block in self.blocks:
            x = block(x)
        return x