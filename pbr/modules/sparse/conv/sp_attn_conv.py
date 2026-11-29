"""SP Attn Conv: 通用稀疏注意力卷积 (可配置 kernel_size / stride, 类比 spconv)。

算子语义 (与稀疏卷积同骨架, 聚合权重改为内容动态):
    out[i] = sum_k softmax_k(q_i · key_ik + offset_bias[k]) * value_ik
    value_ik = W_k · x[nbr(i, k)] + b_k        (每个 tap 一个独立 Linear, 等价卷积核权重)
    key_ik   = LayerNorm(value_ik)
    q_i      由 query_mode 决定 (见下)

三个版本 (query_mode), 在 __init__ 时绑定对应聚合方法, forward 内无分支:
  * 'mean'   : q_i = Linear(命中邻居特征均值)               —— 内容依赖 (原版语义)
  * 'matrix' : Q = query 权重 W_q ∈ R^{C_out×C_out}, 每行一个 query, 逐输出通道各一套 tap 权重
               logits[i,k,c] = <W_q[c,:], key_ik>           —— 静态 Q, 打分是一次大 GEMM
  * 'vector' : q = 单个静态共享向量 ∈ R^{C_out}, 全通道共享一套 tap 权重

通用性 / 稀疏自适应:
  - kernel_size k 任意 (tap 数 K = k³), stride s 任意; padding = k//2 (s==1, 同 SubMConv) 否则 0。
  - 输出坐标 = unique(input_coords // s); s==1 时输出即输入 (submanifold)。
  - 邻居配对 (out_id, tap_id, in_id) 一次性向量化构建并缓存进 spatial_cache (类比 spconv indice_key),
    跨 block / 跨 step 复用, 不在每次 forward 重算 sort/searchsorted。
  - value 投影按 tap 分组做 batched GEMM, 行数 = 实际命中对数 P (pad 到组内最大), 计算量随 P 缩放,
    而非稠密 padding 的固定 K·N。缺失 tap 经 mask 使 softmax 权重严格为 0。

设计取舍: 不含残差分支; 不含 DDP zero-param-dependency (空输入返回 0, 探索用算子)。
参数命名 offset_linears / key_norm / offset_bias 与原版一致; query 形状随 mode 变化。
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.utils.checkpoint

from ..basic import SparseTensor
from ...norm import LayerNorm32

try:
    from .sp_attn_conv_triton import fused_attn_pool
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

try:
    from .sp_attn_pool_highc import fused_attn_pool_highc
    _HAS_TRITON_HIGHC = True
except Exception:
    _HAS_TRITON_HIGHC = False

try:
    from .sp_attn_gather_scatter import gather_gemm
    _HAS_GATHER_GEMM = os.environ.get('SP_ATTN_GATHER_GEMM', '1') == '1'
except Exception:
    _HAS_GATHER_GEMM = False

__all__ = ['SPAttnConv3d']


class SPAttnConv3d(nn.Module):
    """通用稀疏注意力卷积 (kernel_size / stride 可配, 三模式 init 绑定, forward 无分支)。"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, query_mode: str = 'mean', bias: bool = True,
                 use_triton: bool = True, compute_dtype: str = 'fp32'):
        super().__init__()
        if query_mode not in ('mean', 'matrix', 'vector'):
            raise ValueError(f"query_mode must be 'mean'/'matrix'/'vector', got {query_mode}")
        if kernel_size < 1 or stride < 1:
            raise ValueError('kernel_size/stride must be >= 1')
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = self.kernel_size // 2 if self.stride == 1 else 0
        self.query_mode = query_mode
        self.num_taps = self.kernel_size ** 3

        k = self.kernel_size
        offsets = [(x, y, z) for x in range(k) for y in range(k) for z in range(k)]
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.offset_linears = nn.ModuleList([
            nn.Linear(self.in_channels, self.out_channels, bias=bias) for _ in offsets
        ])
        self.key_norm = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.offset_bias = nn.Parameter(torch.zeros(self.num_taps))
        if query_mode == 'mean':
            self.query = nn.Linear(self.in_channels, self.out_channels)
        elif query_mode == 'matrix':
            self.query = nn.Linear(self.out_channels, self.out_channels, bias=False)
        else:
            self.query = nn.Linear(self.out_channels, 1, bias=False)

        # init 时绑定聚合方法 → forward 内零分支
        self._aggregate = getattr(self, f'_agg_{query_mode}')
        # 尾部 (LN+打分+softmax+聚合) 后端: vector/mean 且 K≤32/C≤256 走 Triton 融合核
        self.use_triton = (bool(use_triton) and _HAS_TRITON
                           and query_mode in ('mean', 'vector')
                           and self.num_taps <= 32 and self.out_channels <= 256)
        if self.use_triton:
            self._tail = getattr(self, f'_tail_triton_{query_mode}')
        else:
            self._tail = self._tail_torch
        # value GEMM 精度后端 (init 绑定, forward 零分支): fp32 / tf32 / bf16
        if compute_dtype not in ('fp32', 'tf32', 'bf16'):
            raise ValueError(f"compute_dtype must be fp32/tf32/bf16, got {compute_dtype}")
        self.compute_dtype = compute_dtype
        self._value_gemm = getattr(self, f'_gemm_{compute_dtype}')
        # 高通道 (C>256, 融合核 SMEM 超限) 时按输出行分块 + checkpoint,
        # 避免 [N,K,C] values 跨层累积导致 OOM; 逐行独立计算, 与整批前向数学等价。
        self._chunk_rows = int(os.environ.get('SP_ATTN_CHUNK_ROWS', '16384'))
        self._use_chunk = self.out_channels > 256

    # ── 坐标编码 / 邻居索引缓存 ─────────────────────────────────
    @staticmethod
    def _encode(coords: torch.Tensor, max_dim: int) -> torch.Tensor:
        coords = coords.long()
        return (((coords[:, 0] * max_dim + coords[:, 1]) * max_dim + coords[:, 2]) * max_dim + coords[:, 3])

    def _output_coords(self, x: SparseTensor):
        coords = x.coords
        if self.stride == 1:
            return coords
        s = self.stride
        parent = coords.clone()
        parent[:, 1:] = torch.div(parent[:, 1:], s, rounding_mode='floor')
        max_dim = int(parent[:, 1:].max().item()) + 2
        code = self._encode(parent, max_dim)
        unique, _ = torch.unique(code, sorted=True, return_inverse=True)
        nb = unique // (max_dim ** 3)
        rem = unique % (max_dim ** 3)
        nx = rem // (max_dim ** 2)
        rem = rem % (max_dim ** 2)
        ny = rem // max_dim
        nz = rem % max_dim
        return torch.stack([nb, nx, ny, nz], dim=1).to(dtype=coords.dtype)

    def _build_cache(self, x: SparseTensor):
        device = x.feats.device
        coords = x.coords
        out_coords = self._output_coords(x)
        N_out = out_coords.shape[0]
        K = self.num_taps
        s, pad = self.stride, self.padding
        shift = pad  # 编码前平移, 避免 query 坐标出现负数

        max_dim = int(max(coords[:, 1:].max().item(),
                          out_coords[:, 1:].max().item() * s)) + shift + 2
        in_shift = coords.clone().long()
        in_shift[:, 1:] = in_shift[:, 1:] + shift          # 仅平移 xyz, 不动 batch 列
        in_code = self._encode(in_shift, max_dim)
        sorted_code, sort_idx = torch.sort(in_code)

        # 向量化构建全部 (out, tap) 查询坐标 → 一次 searchsorted
        base = out_coords.clone().long()
        base[:, 1:] = base[:, 1:] * s - pad + shift
        qxyz = base[:, None, 1:] + self.offsets[None, :, :]            # [N_out, K, 3]
        qb = out_coords[:, 0:1].long().expand(N_out, K)
        qcoords = torch.cat([qb[..., None], qxyz], dim=-1).reshape(-1, 4)
        qcode = self._encode(qcoords, max_dim)
        pos = torch.searchsorted(sorted_code, qcode).clamp(max=sorted_code.shape[0] - 1)
        matched = sorted_code[pos] == qcode
        in_flat = sort_idx[pos[matched]]                               # [P]
        out_flat = torch.arange(N_out, device=device)[:, None].expand(N_out, K).reshape(-1)[matched]
        tap_flat = torch.arange(K, device=device)[None, :].expand(N_out, K).reshape(-1)[matched]
        P = in_flat.shape[0]

        # 按 tap 分组, pad 到组内最大行数 M_max (计算量 ~ P)
        counts = torch.bincount(tap_flat, minlength=K)
        M_max = int(counts.max().item()) if P > 0 else 0
        order = torch.argsort(tap_flat, stable=True)
        t_sorted = tap_flat[order]
        starts = torch.cumsum(counts, 0) - counts
        rank = torch.arange(P, device=device) - starts[t_sorted]
        in_pad = torch.zeros(K, M_max, dtype=torch.long, device=device)
        out_pad = torch.zeros(K, M_max, dtype=torch.long, device=device)
        pair_mask = torch.zeros(K, M_max, dtype=torch.bool, device=device)
        if P > 0:
            in_pad[t_sorted, rank] = in_flat[order]
            out_pad[t_sorted, rank] = out_flat[order]
            pair_mask[t_sorted, rank] = True
        flat_dst = out_pad * K + torch.arange(K, device=device)[:, None]  # [K, M_max]

        hit = torch.zeros(N_out, K, dtype=torch.bool, device=device)
        nbr_idx = torch.zeros(N_out, K, dtype=torch.long, device=device)   # 逐体素邻居行索引 (融合核用)
        if P > 0:
            hit[out_flat, tap_flat] = True
            nbr_idx[out_flat, tap_flat] = in_flat
        count = hit.sum(dim=1)                                          # [N_out]

        return {
            'coords_ref': coords, 'out_coords': out_coords, 'N_out': N_out,
            'in_pad': in_pad, 'out_pad': out_pad, 'pair_mask': pair_mask,
            'flat_dst': flat_dst, 'hit': hit, 'count': count,
            'in_flat': in_flat, 'out_flat': out_flat, 'nbr_idx': nbr_idx,
        }

    def _get_cache(self, x: SparseTensor):
        key = f'sp_attn_conv_{self.kernel_size}_{self.stride}_{self.padding}'
        cache = x.get_spatial_cache(key)
        if cache is None or cache['coords_ref'] is not x.coords:
            cache = self._build_cache(x)
            x.register_spatial_cache(key, cache)
        return cache

    # ── 三种聚合 (init 绑定其一) ────────────────────────────────
    def _softmax_weights(self, logits, hit, has_hit):
        # 仅对「有命中」的行 mask 缺失 tap, 避免全 -inf 行产生 NaN
        mask = ~hit & has_hit[:, None]
        logits = logits.masked_fill(mask, float('-inf'))
        return torch.softmax(logits, dim=1)

    def _agg_mean(self, key, values, hit, has_hit, x, cache):
        C = self.out_channels
        q = self._mean_query(x, cache)                                    # [N_out, C]
        logits = (key * q[:, None, :]).sum(dim=-1) / math.sqrt(C)         # [N_out, K]
        logits = logits + self.offset_bias[None, :]
        w = self._softmax_weights(logits, hit, has_hit)                   # [N_out, K]
        out = (values * w[:, :, None]).sum(dim=1)
        return torch.where(has_hit[:, None], out, out.new_zeros(()))

    def _agg_vector(self, key, values, hit, has_hit, x, cache):
        C = self.out_channels
        q = self.query.weight.reshape(-1)                                 # [C]
        logits = (key * q).sum(dim=-1) / math.sqrt(C)                     # [N_out, K]
        logits = logits + self.offset_bias[None, :]
        w = self._softmax_weights(logits, hit, has_hit)
        out = (values * w[:, :, None]).sum(dim=1)
        return torch.where(has_hit[:, None], out, out.new_zeros(()))

    def _agg_matrix(self, key, values, hit, has_hit, x, cache):
        C = self.out_channels
        Q = self.query.weight                                             # [C, C]
        logits = torch.einsum('nkd,cd->nkc', key, Q) / math.sqrt(C)       # [N_out, K, C]
        logits = logits + self.offset_bias[None, :, None]
        mask = (~hit & has_hit[:, None])[:, :, None]
        logits = logits.masked_fill(mask, float('-inf'))
        w = torch.softmax(logits, dim=1)                                  # [N_out, K, C]
        out = (values * w).sum(dim=1)
        return torch.where(has_hit[:, None], out, out.new_zeros(()))

    # ── value GEMM 精度后端 ────────────────────────────────────
    def _gemm_fp32(self, g, Wt):
        return torch.bmm(g, Wt)

    def _gemm_bf16(self, g, Wt):
        return torch.bmm(g.to(torch.bfloat16), Wt.to(torch.bfloat16)).to(g.dtype)

    def _gemm_tf32(self, g, Wt):
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            return torch.bmm(g, Wt)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev

    # ── 尾部后端 (init 绑定其一) ────────────────────────────────
    def _mean_query(self, x, cache):
        N_out = cache['N_out']
        raw_sum = x.feats.new_zeros(N_out, self.in_channels)
        raw_sum.scatter_add_(0, cache['out_flat'][:, None].expand(-1, self.in_channels),
                             torch.index_select(x.feats, 0, cache['in_flat']))
        return self.query(raw_sum / cache['count'].clamp_min(1)[:, None])

    def _tail_torch(self, values, hit, has_hit, x, cache):
        key = self.key_norm(values)
        return self._aggregate(key, values, hit, has_hit, x, cache)

    def _tail_triton_mean(self, values, hit, has_hit, x, cache):
        q = self._mean_query(x, cache)
        return fused_attn_pool(values, hit.to(torch.int32), q, self.offset_bias, False, 1e-6)

    def _tail_triton_vector(self, values, hit, has_hit, x, cache):
        q = self.query.weight.reshape(-1)
        return fused_attn_pool(values, hit.to(torch.int32), q, self.offset_bias, True, 1e-6)

    # ── 前向 ───────────────────────────────────────────────────
    def forward(self, x: SparseTensor) -> SparseTensor:
        cache = self._get_cache(x)
        if self._use_chunk and torch.is_grad_enabled() and x.feats.requires_grad:
            return self._forward_chunked(x, cache)
        K, C = self.num_taps, self.out_channels
        N_out = cache['N_out']
        mask = cache['pair_mask']

        # gather + 按 tap 分组 batched GEMM (行数 ~ 命中对数 P)
        # 用 index_select (反向走高效 index_add), 避免多维高级索引的慢速 indexing_backward
        g = torch.index_select(x.feats, 0, cache['in_pad'].reshape(-1)).view(K, -1, self.in_channels)
        W = torch.stack([l.weight for l in self.offset_linears], 0)       # [K, C_out, C_in]
        v = self._value_gemm(g, W.transpose(1, 2))                        # [K, M_max, C_out]
        if self.offset_linears[0].bias is not None:
            b = torch.stack([l.bias for l in self.offset_linears], 0)
            v = v + b[:, None, :]
        v = v * mask[:, :, None]                                          # pad 行置 0

        # scatter 回规则 [N_out, K, C] 布局: 整数 index_add_ (反向为高效 gather, 避免布尔索引)
        vd = x.feats.new_zeros(N_out * K, C)
        vd.index_add_(0, cache['flat_dst'].reshape(-1), v.reshape(-1, C))
        values = vd.view(N_out, K, C)
        has_hit = cache['count'] > 0
        out_feats = self._tail(values, cache['hit'], has_hit, x, cache)
        return SparseTensor(out_feats, cache['out_coords'],
                            torch.Size([x.shape[0], C]), x.layout)

    # ── 高通道分块前向 (显存受控, 逐块 checkpoint) ────────────────
    def _forward_chunked(self, x: SparseTensor, cache) -> SparseTensor:
        N_out, K, C = cache['N_out'], self.num_taps, self.out_channels
        W = torch.stack([l.weight for l in self.offset_linears], 0)       # [K, C_out, C_in]
        # bf16 autocast 下 einsum 本就 cast bf16, 直接存 bf16 副本数值一致,
        # checkpoint 保存的 W 显存减半 (梯度经 cast 节点自动转回 fp32 参数)
        if self.compute_dtype == 'bf16' and torch.is_autocast_enabled('cuda'):
            W = W.to(torch.bfloat16)
        b = torch.stack([l.bias for l in self.offset_linears], 0) if self.offset_linears[0].bias is not None else None
        nbr, hit = cache['nbr_idx'], cache['hit']
        outs = []
        for s in range(0, N_out, self._chunk_rows):
            e = min(s + self._chunk_rows, N_out)
            if torch.is_grad_enabled():
                out = torch.utils.checkpoint.checkpoint(
                    self._chunk_forward, x.feats, nbr[s:e], hit[s:e], W, b,
                    use_reentrant=False)
            else:
                out = self._chunk_forward(x.feats, nbr[s:e], hit[s:e], W, b)
            outs.append(out)
        out_feats = torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]
        return SparseTensor(out_feats, cache['out_coords'],
                            torch.Size([x.shape[0], C]), x.layout)

    def _chunk_forward(self, feats, nbr, hit, W, b):
        # nbr: [n, K] 邻居行索引 (缺失 tap 为 0, 经 hit mask 置零)
        n, K = nbr.shape
        hitb = hit.bool()
        safe = torch.where(hitb, nbr, torch.zeros_like(nbr))
        hc = _HAS_TRITON_HIGHC and self.out_channels > 256
        if self.query_mode == 'vector' and hc:
            # gather-GEMM 融合核: 不物化 xg, 直接算 raw values (bias/mask 在尾部核内)
            # bf16 仅在 autocast 下启用, 与 einsum 的 autocast 语义对齐
            if _HAS_GATHER_GEMM:
                values = gather_gemm(feats, safe, W,
                                     self.compute_dtype == 'bf16' and torch.is_autocast_enabled('cuda'))
            else:
                xg = torch.index_select(feats, 0, safe.reshape(-1)).view(n, K, self.in_channels)
                values = torch.einsum('nkc,kdc->nkd', xg, W)
            q = self.query.weight.reshape(-1)
            return fused_attn_pool_highc(values, hitb.to(torch.int32), q, self.offset_bias, True, 1e-6,
                                         feats, nbr, W, b, self.compute_dtype)
        xg = torch.index_select(feats, 0, safe.reshape(-1)).view(n, K, self.in_channels)
        values = torch.einsum('nkc,kdc->nkd', xg, W)   # raw values, bias/hit mask 融合核内处理
        has_hit = hitb.any(1)
        if self.query_mode == 'mean':
            cnt = hitb.sum(1).clamp_min(1)
            q = self.query((xg * hitb[:, :, None]).sum(1) / cnt[:, None])
            if hc:
                return fused_attn_pool_highc(values, hitb.to(torch.int32), q, self.offset_bias, False, 1e-6,
                                             feats, nbr, W, b, self.compute_dtype)
        # torch / 低通道 triton 回退: 物化 bias + hit mask
        if b is not None:
            values = values + b[None]
        values = values * hitb[:, :, None]
        if self.query_mode == 'mean':
            if _HAS_TRITON:
                return fused_attn_pool(values, hitb.to(torch.int32), q, self.offset_bias, False, 1e-6)
            key = self.key_norm(values)
            logits = (key * q[:, None, :]).sum(dim=-1) / math.sqrt(self.out_channels)
            logits = logits + self.offset_bias[None, :]
            w = self._softmax_weights(logits, hitb, has_hit)
            out = (values * w[:, :, None]).sum(dim=1)
        elif self.query_mode == 'vector' and _HAS_TRITON:
            q = self.query.weight.reshape(-1)
            return fused_attn_pool(values, hitb.to(torch.int32), q, self.offset_bias, True, 1e-6)
        else:
            # matrix 逐通道打分仍走 torch; 低通道无 triton 时回退
            key = self.key_norm(values)
            out = self._aggregate(key, values, hitb, has_hit, None, None)
        return torch.where(has_hit[:, None], out, out.new_zeros(()))