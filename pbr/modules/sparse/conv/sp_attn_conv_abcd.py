"""ABCD 四方案稀疏注意力卷积 (两遍式优化实现, 全部新文件, 不改现有代码)。

四方案共同点: 打分权重 w 只依赖输入 x (不依赖 value GEMM 输出) → 解耦 scoring↔values:
  前向两遍: 廉价打分遍 (融合核: gather ln_x + 逐 tap 向量打分 + softmax → w[N,K])
            + 聚合遍 (大 tile gather-GEMM, 逐 tap dot 乘 w 累加, 无在线 softmax)
  反向:     gv = w·gout 直接可得; h_ik = gout·v_ik 的双线性形 gout·(W_k x) 融进
            bwd_gx 核顺带产出 → 无独立 value 重算遍、无逐对 LN-bwd;
            grad_W 核内原子归约 (不物化 gv_buf/xg), grad_x 原子 scatter。

方案定义 (logits 沿 tap 维 softmax, 缺失 tap 权重为 0, 打分统一缩放 1/sqrt(Cin)):
  A: v_ik = W_k x_n (逐 tap Linear), u_k = W_kᵀq/sqrt(Cin) (绑定, 无自由打分参数), 无 LN。
  B: v_ik = W_k x_n (逐 tap), 共享 key 向量 u (score_vec[0] 广播到所有 tap),
     logits_ik = (u·x_n)/sqrt(Cin) + bias_k。可选 LN(x) (逐源体素, 算一次)。
  C: v_n = V x_n (所有 tap 共享一个 Linear), u_k 逐 tap 自由 (score_vec[K,Cin])。
     out_i = V · Σ_k w_ik x_n —— 动态加权池化 + 稠密 GEMM, 无逐 tap 矩阵权重,
     grad_V 是干净 GEMM (autograd), 无 grad_W 外积归约。可选 LN(x)。
  D: v_ik = W_k x_n (逐 tap), u_k 逐 tap 自由且与 W_k 解耦。可选 LN(x)。

梯度分流: value 路 (v=W_k x) 梯度回原始 x; score 路 (s=u·ln_x) 梯度回 ln_x。
无 LN 时 ln_x 与 x 是同一张量, autograd 自动合并; A 的绑定 u 由 autograd 链式回传 W/q。

参数命名 (新算子, 与原版不互载):
  offset_linears.{k}.weight/bias  逐 tap value 投影 (A/B/D)
  value_proj.weight/bias          共享 value 投影 (C)
  query.weight                    静态 q [1,Cout] (A)
  score_vec                       [K,Cin] 打分向量 (B 用第 0 行广播; C/D 逐 tap)
  offset_bias                     [K] tap 偏置
  key_norm                        输入侧 LayerNorm32 (B/C/D, use_ln=True 时)

训练选择: models/pbr_sparse_scvae_abcd_down.py 的 SparsePBRSCVAEABCDDownModel,
经 config 的 encoder.down_block_args.scheme 或环境变量 SP_ATTN_ABCD_SCHEME=a/b/c/d 选择。
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn

from ..basic import SparseTensor
from ...norm import LayerNorm32
from . import sp_attn_conv_abcd_kernels as kern

__all__ = ['SPAttnConvABCD', 'build_abcd_cache']

_SCHEMES = ('a', 'b', 'c', 'd')


# ── 邻居索引缓存 (类比 spconv indice_key, 跨 step 复用) ─────────────────
def _encode(coords: torch.Tensor, max_dim: int) -> torch.Tensor:
    coords = coords.long()
    return (((coords[:, 0] * max_dim + coords[:, 1]) * max_dim + coords[:, 2]) * max_dim + coords[:, 3])


def build_abcd_cache(x: SparseTensor, kernel_size: int, stride: int, offsets: torch.Tensor,
                     cache_key: str) -> dict:
    """构建 (nbr_idx[N_out,K], hit[N_out,K], count[N_out]) + stride>1 的 inverse/child。"""
    cache = x.get_spatial_cache(cache_key)
    if cache is not None and cache['coords_ref'] is x.coords:
        return cache
    device = x.feats.device
    coords = x.coords
    K = offsets.shape[0]
    pad = kernel_size // 2 if stride == 1 else 0

    if stride == 1:
        out_coords = coords
        N_out = coords.shape[0]
        inverse = child = None
    else:
        parent = coords.clone()
        parent[:, 1:] = torch.div(parent[:, 1:], stride, rounding_mode='floor')
        max_dim_p = int(parent[:, 1:].max().item()) + 2
        pcode = _encode(parent, max_dim_p)
        unique, inverse = torch.unique(pcode, sorted=True, return_inverse=True)
        nb = unique // (max_dim_p ** 3)
        rem = unique % (max_dim_p ** 3)
        nx = rem // (max_dim_p ** 2)
        rem = rem % (max_dim_p ** 2)
        ny = rem // max_dim_p
        nz = rem % max_dim_p
        out_coords = torch.stack([nb, nx, ny, nz], dim=1).to(dtype=coords.dtype)
        N_out = out_coords.shape[0]
        child = (coords[:, 1:].long() % stride)

    shift = pad
    max_dim = int(max(coords[:, 1:].max().item(),
                      out_coords[:, 1:].max().item() * stride)) + shift + 2
    in_shift = coords.clone().long()
    in_shift[:, 1:] = in_shift[:, 1:] + shift          # 仅平移 xyz, 不动 batch 列
    in_code = _encode(in_shift, max_dim)
    sorted_code, sort_idx = torch.sort(in_code)

    base = out_coords.clone().long()
    base[:, 1:] = base[:, 1:] * stride - pad + shift
    qxyz = base[:, None, 1:] + offsets[None, :, :]
    qb = out_coords[:, 0:1].long().expand(N_out, K)
    qcoords = torch.cat([qb[..., None], qxyz], dim=-1).reshape(-1, 4)
    qcode = _encode(qcoords, max_dim)
    pos = torch.searchsorted(sorted_code, qcode).clamp(max=sorted_code.shape[0] - 1)
    matched = sorted_code[pos] == qcode
    in_flat = sort_idx[pos[matched]]
    out_flat = torch.arange(N_out, device=device)[:, None].expand(N_out, K).reshape(-1)[matched]
    tap_flat = torch.arange(K, device=device)[None, :].expand(N_out, K).reshape(-1)[matched]

    hit = torch.zeros(N_out, K, dtype=torch.bool, device=device)
    nbr_idx = torch.zeros(N_out, K, dtype=torch.long, device=device)
    if in_flat.shape[0] > 0:
        hit[out_flat, tap_flat] = True
        nbr_idx[out_flat, tap_flat] = in_flat
    count = hit.sum(dim=1)

    # 命中对紧凑索引 (按 tap 分组), 供稀疏路径只对命中行做 GEMM
    nz = hit.nonzero()                       # [M,2] (n,k)
    if nz.shape[0] > 0:
        order = torch.argsort(nz[:, 1], stable=True)
        hit_rows = nz[order, 0].contiguous()
        ks = nz[order, 1]
        tap_start = torch.searchsorted(ks, torch.arange(K + 1, device=device))
    else:
        hit_rows = torch.zeros(0, dtype=torch.long, device=device)
        tap_start = torch.zeros(K + 1, dtype=torch.long, device=device)

    cache = {
        'coords_ref': coords, 'out_coords': out_coords, 'N_out': N_out,
        'nbr_idx': nbr_idx, 'hit': hit, 'count': count,
        'hit_rows': hit_rows, 'tap_start': tap_start,
        'inverse': inverse, 'child': child,
    }
    x.register_spatial_cache(cache_key, cache)
    return cache


def _use_tap(cache: dict) -> bool:
    """命中密度低于阈值时走紧凑稀疏路径 (避免缺失 tap 空转 GEMM)。"""
    th = float(os.environ.get('ABCD_TAP_THRESH', '0.6'))
    if th <= 0:
        return False
    if th >= 1:
        return True
    N_out, K = cache['nbr_idx'].shape
    return cache['hit_rows'].shape[0] < th * N_out * K


# ── 自定义 autograd: 聚合 + 打分联合反向 (无独立 value 重算) ─────────────
class _ABCDFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ln_x, W, b, u, offset_bias, nbr_idx, hit, count,
                hit_rows, tap_start, scheme, use_ln, use_bf16, use_tap):
        w = kern.score_softmax_fwd(ln_x, u, offset_bias, nbr_idx, hit, count)
        if scheme == 'c':
            out = (kern.pool_fwd_tap(x, w, nbr_idx, hit_rows, tap_start) if use_tap
                   else kern.pool_fwd(x, w, nbr_idx, hit))
        else:
            out = (kern.agg_fwd_tap(x, w, W, b, nbr_idx, hit_rows, tap_start, use_bf16=use_bf16)
                   if use_tap else kern.agg_fwd(x, w, W, b, nbr_idx, hit, use_bf16=use_bf16))
        ctx.save_for_backward(x, ln_x, w, W, b, u, nbr_idx, hit, count)
        ctx.hit_rows = hit_rows
        ctx.tap_start = tap_start
        ctx.scheme = scheme
        ctx.use_bf16 = use_bf16
        ctx.use_tap = use_tap
        ctx.has_bias = b is not None
        ctx.ob_dtype = offset_bias.dtype
        return out

    @staticmethod
    def backward(ctx, gout):
        x, ln_x, w, W, b, u, nbr_idx, hit, count = ctx.saved_tensors
        scheme = ctx.scheme
        use_tap = ctx.use_tap
        hit_rows, tap_start = ctx.hit_rows, ctx.tap_start
        N_out = gout.shape[0]
        gout = gout.contiguous()
        # value 路梯度回 x; score 路梯度回 ln_x (无 LN 时两者同一张量, autograd 合并)
        x_grad_v = torch.zeros_like(x)
        x_grad_s = torch.zeros_like(x)
        gu = torch.zeros(u.shape, dtype=torch.float32, device=u.device)

        if scheme == 'c':
            # gout 即 agg 的梯度 (value_proj 的反向已由 autograd 完成)
            g = (kern.bwd_pool_value_tap(x, gout, w, nbr_idx, hit_rows, tap_start, x_grad_v)
                 if use_tap else kern.bwd_pool_value(x, gout, w, nbr_idx, hit, x_grad_v))
            gW = gb = None
        else:
            K, COUT, _ = W.shape
            # t[n,k] = gout·(W_k x_nbr) 融进 grad_x_value 核, 免独立 value 重算
            t = torch.zeros(N_out, K, dtype=torch.float32, device=x.device)
            if use_tap:
                kern.bwd_gx_tap(x, gout, w, W, nbr_idx, hit_rows, tap_start, x_grad_v, t,
                                use_bf16=ctx.use_bf16)
            else:
                kern.bwd_gx(x, gout, w, W, nbr_idx, hit, x_grad_v, t, use_bf16=ctx.use_bf16)
            # softmax_bwd 内部已乘 w: 传入 h_ik = gout·v_ik (不含 w)
            g = t
            if ctx.has_bias:
                g = g + torch.einsum('nc,kc->nk', gout, b.float())
            # 梯度缓冲恒 fp32 (原子加精度/支持), 返回时转回参数 dtype (fp16 权重场景)
            gW = torch.zeros(W.shape, dtype=torch.float32, device=W.device)
            if use_tap:
                kern.bwd_gw_tap(x, gout, w, nbr_idx, hit_rows, tap_start, gW, use_bf16=ctx.use_bf16)
            else:
                kern.bwd_gw(x, gout, w, nbr_idx, hit, gW, use_bf16=ctx.use_bf16)
            gb = torch.einsum('nk,nc->kc', w, gout) if ctx.has_bias else None

        # softmax 反向 + score 路 (grad_x_score, grad_u)
        gl = kern.softmax_bwd(w, g, hit, count)
        kern.bwd_score(ln_x, gl, u, nbr_idx, hit, x_grad_s, gu)

        # gu 对 A 经 u=(q@W)/sqrt(Cin) 自动链式回传 W/q; 对 B 经 expand 求和回共享行
        return (x_grad_v, x_grad_s,
                gW.to(W.dtype) if gW is not None else None,
                gb.to(b.dtype) if gb is not None else None,
                gu.to(u.dtype), gl.sum(0).to(ctx.ob_dtype),
                None, None, None, None, None, None, None, None, None)


# ── 主算子 ────────────────────────────────────────────────────────────
class SPAttnConvABCD(nn.Module):
    """四方案通用稀疏注意力卷积 (kernel_size/stride 可配, scheme init 绑定)。"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, scheme: str = 'd', bias: bool = True,
                 use_ln: bool = True, compute_dtype: str = 'fp32'):
        super().__init__()
        scheme = scheme.lower()
        if scheme not in _SCHEMES:
            raise ValueError(f"scheme must be a/b/c/d, got {scheme}")
        if kernel_size < 1 or stride < 1:
            raise ValueError('kernel_size/stride must be >= 1')
        if compute_dtype not in ('fp32', 'bf16'):
            raise ValueError(f"compute_dtype must be fp32/bf16, got {compute_dtype}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.scheme = scheme
        self.num_taps = self.kernel_size ** 3
        self.use_ln = bool(use_ln) and scheme != 'a'
        self.use_bf16 = compute_dtype == 'bf16'

        k = self.kernel_size
        offsets = [(x, y, z) for x in range(k) for y in range(k) for z in range(k)]
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.offset_bias = nn.Parameter(torch.zeros(self.num_taps))

        if scheme == 'c':
            self.value_proj = nn.Linear(self.in_channels, self.out_channels, bias=bias)
        else:
            self.offset_linears = nn.ModuleList([
                nn.Linear(self.in_channels, self.out_channels, bias=bias) for _ in offsets
            ])
        if scheme == 'a':
            self.query = nn.Linear(self.out_channels, 1, bias=False)
        else:
            self.score_vec = nn.Parameter(torch.zeros(self.num_taps, self.in_channels))
            nn.init.normal_(self.score_vec, std=1.0 / math.sqrt(self.in_channels))
        if self.use_ln:
            self.key_norm = LayerNorm32(self.in_channels, elementwise_affine=False, eps=1e-6)
        self._cache_key = f'abcd_conv_{scheme}_{self.kernel_size}_{self.stride}'

    def _score_u(self):
        """打分向量 u[K,Cin] (含 1/sqrt(Cin) 缩放); 非 C 方案顺带返回 stack 的 W。"""
        scale = 1.0 / math.sqrt(self.in_channels)
        if self.scheme == 'a':
            W = torch.stack([l.weight for l in self.offset_linears], 0)
            q = self.query.weight.reshape(-1)
            return (q @ W) * scale, W
        if self.scheme == 'b':
            return self.score_vec[0:1].expand(self.num_taps, -1) * scale, None
        return self.score_vec * scale, None

    def forward(self, x: SparseTensor) -> SparseTensor:
        cache = build_abcd_cache(x, self.kernel_size, self.stride, self.offsets, self._cache_key)
        N_out = cache['N_out']
        dt = x.feats.dtype
        if x.feats.shape[0] == 0 or N_out == 0:
            dep = self.offset_bias.sum() * 0.0
            out = x.feats.new_zeros(N_out, self.out_channels) + dep
            return SparseTensor(out, cache['out_coords'],
                                torch.Size([x.shape[0], self.out_channels]), x.layout)

        # 内部统一 fp32 (核 fp32 累加, bf16 仅 dot 输入), 输出转回原 dtype;
        # 使算子在 AMP autocast 下与 fp32 路径数值一致, 免核内 dtype 分支。
        feats = x.feats.float()
        u, W = self._score_u()
        ln_x = self.key_norm(feats) if self.use_ln else feats
        if self.scheme == 'c':
            b = None
        else:
            if W is None:
                W = torch.stack([l.weight for l in self.offset_linears], 0)
            b = (torch.stack([l.bias for l in self.offset_linears], 0)
                 if self.offset_linears[0].bias is not None else None)

        out_feats = _ABCDFunc.apply(feats, ln_x, W, b, u, self.offset_bias,
                                    cache['nbr_idx'], cache['hit'], cache['count'],
                                    cache['hit_rows'], cache['tap_start'],
                                    self.scheme, self.use_ln, self.use_bf16, _use_tap(cache))
        if self.scheme == 'c':
            out_feats = self.value_proj(out_feats.to(self.value_proj.weight.dtype))
        out_feats = out_feats.to(dt)
        return SparseTensor(out_feats, cache['out_coords'],
                            torch.Size([x.shape[0], self.out_channels]), x.layout)
