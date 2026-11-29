"""SPAttnConv3d (k3s1 submanifold, vector/mean) 的 FlexGEMM 式实现 (Cout ≤ 256)。

骨架取自 FlexGEMM (JeffreyXiang/FlexGEMM) 的 masked implicit GEMM:
  * 体素按 27-bit 邻居命中掩码的 Gray 码解码值排序 (sorted_idx), 相邻行掩码相近;
  * 每个 B1 行块只遍历块内命中掩码并集里的 tap (valid taps), 跳过整块缺失的 tap;
  * grad_W 按 tap 排列命中对 (T map), 每个 program 负责一个 tap 的一块输出, split-K
    分段归约后求和, 不做逐体素原子加。
预处理 (Gray 码 / 排序 / 块 tap 并集 / T map) 用 torch 向量化实现, 不依赖 flex_gemm
CUDA 扩展; 按分辨率缓存进 spatial cache, 同分辨率各层共享。

与普通卷积的差别: 每个 tap 的 v_ik 需整 Cout 做 LN 与打分, 故前向和反向 pass A 的
通道块必须覆盖全部 Cout (BC = next_pow2(Cout)), tap 循环在外、Cin 循环在内, 每个 tap
之后做 LN + online softmax 更新。

反向 (三个核, 均无大缓冲、grad_feats/grad_W 无原子):
  pass A (按输出行 i): 重算 v, 得 w / gl, 累加 gq_i, 写逐命中对标量
           S = (α, β, γ, δ, gl), 使 gv_ik = α·gout_i + β·q_i + γ·v_ik + δ
           (α = w, β = rstd·gl/√C, γ = -rstd²·m2, δ = -rstd·m1 + rstd²·m2·μ,
            m1 = gl·Σq/(C√C), m2 = gl·(logit - bias_k)/C);
  pass B (按输入行 j, 同 FlexGEMM bwd-input): 对每个 tap 取 i = nbr[j, v],
           k = K-1-v, 用本行 x_j 重算 v_ik 的通道块, 组装 gv 块, gx_j += gv·W_k;
  pass C (按 tap, 同 FlexGEMM bwd-weight + split-K): gW_k += gvᵀ X_k, gb_k += Σ gv。
gv 是 v 的逐通道仿射函数, 所以 pass B / C 可以自由切 Cout 块, 不需要 LN 统计。
"""
from __future__ import annotations

import math
import os
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .sp_attn_conv import SPAttnConv3d
from ..basic import SparseTensor

__all__ = ['SPFlexAttnConv3d', 'SPFlexAttnConv3dHighC', 'build_flex_cache', 'FlexAttnConv',
           'FlexAttnConvHighC', 'NbrMean', 'gather_wsum']

_NEG = tl.constexpr(-1.0e30)


def _next_pow2(x):
    return 1 << (int(x) - 1).bit_length()


# ── 预处理 ──────────────────────────────────────────────────────

class FlexCache:
    """按分辨率共享的邻居预处理结果; 块 tap 并集按 B1 惰性计算 (autotune 会试多个 B1)。"""

    def __init__(self, nbr: torch.Tensor, hit: torch.Tensor):
        N, K = nbr.shape
        dev = nbr.device
        self.N, self.K = N, K
        self.nbr32 = torch.where(hit, nbr, torch.full_like(nbr, -1)).to(torch.int32).contiguous()
        bits = torch.ones(K, dtype=torch.int64, device=dev) << torch.arange(K, device=dev)
        gray = (hit.to(torch.int64) * bits).sum(1)
        binary = gray.clone()
        for v in range(1, K):
            binary ^= gray >> v
        sorted_idx = torch.argsort(binary)
        self.sorted_idx = sorted_idx.to(torch.int32).contiguous()
        self.hit_sorted = hit[sorted_idx]
        # T map: 命中对按 tap 排序 (tap 内按输出行升序)
        kk, ii = hit.t().nonzero(as_tuple=True)
        self.pi = ii.to(torch.int32).contiguous()
        self.pj = nbr[ii, kk].to(torch.int32).contiguous()
        counts = torch.bincount(kk, minlength=K)
        seg = torch.zeros(K + 1, dtype=torch.int64, device=dev)
        seg[1:] = torch.cumsum(counts, 0)
        self.pseg = seg.to(torch.int32)
        self.P = int(seg[-1].item())
        self.offs = seg.tolist()
        self.pk = kk.to(torch.int32).contiguous()
        # mean query 用: 1 / 命中邻居数 (含自身, 恒 ≥ 1)
        self.inv_cnt = (1.0 / hit.sum(1).clamp_min(1).float()).contiguous()
        self._blk = {}
        self._pm = None

    def pair_maps(self):
        """[N, K] 命中对编号表 (缺失 -1), 供高通道路径做免原子 gather 求和:
        PM[i, k]        = (out i, tap k) 的命中对编号      → 按输出行聚合;
        PMT[j, K-1-k]   = 同一命中对 (输入 j 视角, 对称 tap) → 按输入行聚合 grad_feats。"""
        if self._pm is None:
            N, K, P = self.N, self.K, self.P
            dev = self.pi.device
            p = torch.arange(P, device=dev, dtype=torch.int32)
            pi, pj, pk = self.pi.long(), self.pj.long(), self.pk.long()
            pm = torch.full((N * K,), -1, dtype=torch.int32, device=dev)
            pm[pi * K + pk] = p
            pmt = torch.full((N * K,), -1, dtype=torch.int32, device=dev)
            pmt[pj * K + (K - 1 - pk)] = p
            self._pm = (pm.view(N, K), pmt.view(N, K), (pi * K + pk))
        return self._pm

    def _blocks(self, B1: int):
        if B1 not in self._blk:
            N, K = self.N, self.K
            nb = (N + B1 - 1) // B1
            h = F.pad(self.hit_sorted, (0, 0, 0, nb * B1 - N)).view(nb, B1, K).any(1)
            seg = torch.zeros(nb + 1, dtype=torch.int64, device=h.device)
            seg[1:] = torch.cumsum(h.sum(1), 0)
            taps = h.nonzero()[:, 1].to(torch.int32).contiguous()
            self._blk[B1] = (taps, seg.to(torch.int32))
        return self._blk[B1]

    def blk_taps(self, B1: int):
        return self._blocks(B1)[0]

    def blk_seg(self, B1: int):
        return self._blocks(B1)[1]


def build_flex_cache(nbr: torch.Tensor, hit: torch.Tensor) -> FlexCache:
    return FlexCache(nbr, hit.bool())


# 按 coords 张量身份共享 FlexCache: 每个卷积都返回带空 spatial cache 的新 SparseTensor,
# 原实现因此每层重建邻居索引 (VAE 一步 55 次); k3s1 输出坐标即输入 coords 对象, 以它为键可让
# 同分辨率各层共用一份。弱引用: coords 释放时条目随之删除; 条目内不持有 coords 本身。
_COORD_FLEX = {}


def _shared_flex_cache(mod: SPAttnConv3d, x: SparseTensor) -> FlexCache:
    coords = x.coords
    key = id(coords)
    ent = _COORD_FLEX.get(key)
    if ent is not None and ent[0]() is coords:
        return ent[1]
    nb = SPAttnConv3d._build_cache(mod, x)
    fc = build_flex_cache(nb['nbr_idx'], nb['hit'])
    del nb

    def _drop(ref, key=key):
        e = _COORD_FLEX.get(key)
        if e is not None and e[0] is ref:
            del _COORD_FLEX[key]
    _COORD_FLEX[key] = (weakref.ref(coords, _drop), fc)
    return fc


# ── autotune 配置 ──────────────────────────────────────────────

def _cfgs(names, rows):
    return [triton.Config(dict(zip(names, r[:-2])), num_warps=r[-2], num_stages=r[-1]) for r in rows]


# 精选配置 (每核 6~7 个); 首个为 SP_FLEX_AUTOTUNE=0 时的默认配置
_ROW_CFGS = _cfgs(('B1', 'BK'), [(64, 64, 8, 2), (32, 64, 4, 2), (64, 64, 4, 2), (64, 32, 8, 3),
                                 (128, 64, 8, 2), (128, 32, 8, 3)])
# Cin=256 时整行 x_j + 两份权重块驻留 SMEM, 2 级流水线会超 227KB, 另备 num_stages=1 配置
_GX_CFGS = _cfgs(('B1', 'BCO'), [(64, 64, 8, 2), (32, 64, 4, 2), (64, 64, 4, 2), (64, 128, 8, 2),
                                 (128, 64, 8, 2), (128, 128, 8, 2),
                                 (64, 64, 8, 1), (64, 32, 8, 1), (32, 64, 4, 1)])
_GW_CFGS = _cfgs(('BCO', 'BP'), [(64, 64, 8, 2), (32, 64, 4, 2), (64, 32, 4, 2), (64, 64, 4, 2),
                                 (64, 128, 8, 2), (128, 64, 8, 2), (128, 128, 8, 2),
                                 (64, 64, 8, 1), (32, 64, 4, 1), (64, 32, 4, 1)])
_AUTOTUNE = os.environ.get('SP_FLEX_AUTOTUNE', '1') == '1'

_BLK_HEUR = {
    'blk_taps': lambda a: a['blk_taps'](a['B1']),
    'blk_seg': lambda a: a['blk_seg'](a['B1']),
}


def _prune_row(configs, named_args, **kw):
    # 整 Cout 驻留寄存器: acc/vk/q (+gout) 各 [B1, BC] fp32, 大 B1 × 大 C 必然溢出
    bc = _next_pow2(named_args['Cout'])
    keep = [c for c in configs if c.kwargs['B1'] * bc <= 128 * 128] or configs[:1]
    return keep if _AUTOTUNE else keep[:1]


def _default(keep, cin):
    # 不 autotune 时: Cin<256 取首个配置; Cin≥256 只在 num_stages=1 的小配置里挑 (自动跳过超 SMEM 的)
    if cin < 256:
        return keep[:1]
    return [c for c in keep if c.num_stages == 1] or keep[:1]


def _prune_gx(configs, named_args, **kw):
    cin = _next_pow2(named_args['Cin'])
    cout = _next_pow2(named_args['Cout'])
    keep = [c for c in configs
            if c.kwargs['B1'] * cin <= 128 * 128 and c.kwargs['BCO'] <= cout] or configs[:1]
    return keep if _AUTOTUNE else _default(keep, cin)


def _prune_gw(configs, named_args, **kw):
    cin = _next_pow2(named_args['Cin'])
    cout = _next_pow2(named_args['Cout'])
    keep = [c for c in configs
            if c.kwargs['BCO'] * cin <= 128 * 128 and c.kwargs['BP'] * cin <= 128 * 256
            and c.kwargs['BCO'] <= cout] or configs[:1]
    return keep if _AUTOTUNE else _default(keep, cin)


# ── 前向: masked implicit GEMM + 逐 tap LN / online softmax ─────────

@triton.autotune(configs=_ROW_CFGS, key=['LOGN', 'Cin', 'Cout'],
                 prune_configs_by={'early_config_prune': _prune_row})
@triton.heuristics(_BLK_HEUR)
@triton.jit
def _flex_fwd(feats, Wt, b, q, bias, nbr, sorted_idx, out, m_out, l_out,
              N, LOGN, Cin, Cout, q_stride, sqrt_c, eps,
              blk_taps, blk_seg,
              K: tl.constexpr, BC: tl.constexpr, BF16: tl.constexpr,
              B1: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * B1 + tl.arange(0, B1)
    rm = r < N
    rows = tl.load(sorted_idx + r, mask=rm, other=0).to(tl.int64)
    c = tl.arange(0, BC)
    cm = c < Cout
    m2d = rm[:, None] & cm[None, :]
    qv = tl.load(q + rows[:, None] * q_stride + c[None, :], mask=m2d, other=0.0).to(tl.float32)
    t0 = tl.load(blk_seg + pid)
    t1 = tl.load(blk_seg + pid + 1)
    m_i = tl.full([B1], _NEG, dtype=tl.float32)
    l_i = tl.zeros([B1], dtype=tl.float32)
    acc = tl.zeros([B1, BC], dtype=tl.float32)
    for t in range(t0, t1):
        k = tl.load(blk_taps + t)
        nb = tl.load(nbr + rows * K + k, mask=rm, other=-1)
        hk = (nb >= 0) & rm
        nb64 = tl.where(hk, nb, 0).to(tl.int64)
        vk = tl.zeros([B1, BC], dtype=tl.float32)
        for ci0 in range(0, Cin, BK):
            ci = ci0 + tl.arange(0, BK)
            cim = ci < Cin
            x = tl.load(feats + nb64[:, None] * Cin + ci[None, :],
                        mask=hk[:, None] & cim[None, :], other=0.0)
            wt = tl.load(Wt + k * Cin * Cout + ci[:, None] * Cout + c[None, :],
                         mask=cim[:, None] & cm[None, :], other=0.0)
            if BF16:
                vk = tl.dot(x.to(tl.bfloat16), wt.to(tl.bfloat16), vk)
            else:
                vk = tl.dot(x, wt, vk, input_precision='ieee')
        valid = hk[:, None] & cm[None, :]
        bk = tl.load(b + k * Cout + c, mask=cm, other=0.0)
        vk = tl.where(valid, vk + bk[None, :], 0.0)
        mean = tl.sum(vk, axis=1) / Cout
        diff = tl.where(valid, vk - mean[:, None], 0.0)
        var = tl.sum(diff * diff, axis=1) / Cout
        rstd = 1.0 / tl.sqrt(var + eps)
        key = diff * rstd[:, None]
        logit = tl.sum(key * qv, axis=1) / sqrt_c + tl.load(bias + k)
        logit = tl.where(hk, logit, _NEG)
        m_new = tl.maximum(m_i, logit)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(hk, tl.exp(logit - m_new), 0.0)
        l_i = l_i * alpha + p
        acc = acc * alpha[:, None] + p[:, None] * vk
        m_i = m_new
    o = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    tl.store(out + rows[:, None] * Cout + c[None, :], o.to(out.dtype.element_ty), mask=m2d)
    tl.store(m_out + rows, m_i, mask=rm)
    tl.store(l_out + rows, l_i, mask=rm)


# ── 反向 pass A: 按输出行, 逐命中对标量 + gq ─────────────────────────

@triton.autotune(configs=_ROW_CFGS, key=['LOGN', 'Cin', 'Cout'],
                 prune_configs_by={'early_config_prune': _prune_row})
@triton.heuristics(_BLK_HEUR)
@triton.jit
def _flex_bwd_rows(feats, Wt, b, q, bias, nbr, sorted_idx, gout, D, m_in, l_in,
                   S, gq,
                   N, LOGN, Cin, Cout, q_stride, sqrt_c, eps,
                   blk_taps, blk_seg,
                   K: tl.constexpr, BC: tl.constexpr, BF16: tl.constexpr,
                   B1: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * B1 + tl.arange(0, B1)
    rm = r < N
    rows = tl.load(sorted_idx + r, mask=rm, other=0).to(tl.int64)
    c = tl.arange(0, BC)
    cm = c < Cout
    m2d = rm[:, None] & cm[None, :]
    qv = tl.load(q + rows[:, None] * q_stride + c[None, :], mask=m2d, other=0.0).to(tl.float32)
    qsum = tl.sum(qv, axis=1)
    g = tl.load(gout + rows[:, None] * Cout + c[None, :], mask=m2d, other=0.0).to(tl.float32)
    Di = tl.load(D + rows, mask=rm, other=0.0)
    mi = tl.load(m_in + rows, mask=rm, other=0.0)
    li = tl.load(l_in + rows, mask=rm, other=1.0)
    li = tl.where(li > 0, li, 1.0)
    NK = N * K
    gq_acc = tl.zeros([B1, BC], dtype=tl.float32)
    t0 = tl.load(blk_seg + pid)
    t1 = tl.load(blk_seg + pid + 1)
    for t in range(t0, t1):
        k = tl.load(blk_taps + t)
        nb = tl.load(nbr + rows * K + k, mask=rm, other=-1)
        hk = (nb >= 0) & rm
        nb64 = tl.where(hk, nb, 0).to(tl.int64)
        vk = tl.zeros([B1, BC], dtype=tl.float32)
        for ci0 in range(0, Cin, BK):
            ci = ci0 + tl.arange(0, BK)
            cim = ci < Cin
            x = tl.load(feats + nb64[:, None] * Cin + ci[None, :],
                        mask=hk[:, None] & cim[None, :], other=0.0)
            wt = tl.load(Wt + k * Cin * Cout + ci[:, None] * Cout + c[None, :],
                         mask=cim[:, None] & cm[None, :], other=0.0)
            if BF16:
                vk = tl.dot(x.to(tl.bfloat16), wt.to(tl.bfloat16), vk)
            else:
                vk = tl.dot(x, wt, vk, input_precision='ieee')
        valid = hk[:, None] & cm[None, :]
        bk = tl.load(b + k * Cout + c, mask=cm, other=0.0)
        vk = tl.where(valid, vk + bk[None, :], 0.0)
        mean = tl.sum(vk, axis=1) / Cout
        diff = tl.where(valid, vk - mean[:, None], 0.0)
        var = tl.sum(diff * diff, axis=1) / Cout
        rstd = 1.0 / tl.sqrt(var + eps)
        key = diff * rstd[:, None]
        bias_k = tl.load(bias + k)
        logit = tl.sum(key * qv, axis=1) / sqrt_c + bias_k
        w = tl.where(hk, tl.exp(logit - mi) / li, 0.0)
        gw = tl.sum(g * vk, axis=1)
        gl = tl.where(hk, w * (gw - Di), 0.0)
        gq_acc += gl[:, None] * key / sqrt_c
        m1 = gl * qsum / (Cout * sqrt_c)
        m2 = gl * (logit - bias_k) / Cout
        beta = rstd * gl / sqrt_c
        gamma = -rstd * rstd * m2
        delta = -rstd * m1 + rstd * rstd * m2 * mean
        sp = rows * K + k
        tl.store(S + sp, w, mask=hk)
        tl.store(S + NK + sp, beta, mask=hk)
        tl.store(S + 2 * NK + sp, gamma, mask=hk)
        tl.store(S + 3 * NK + sp, delta, mask=hk)
        tl.store(S + 4 * NK + sp, gl, mask=hk)
    tl.store(gq + rows[:, None] * Cout + c[None, :], gq_acc, mask=m2d)


# ── 反向 pass B: 按输入行 (FlexGEMM bwd-input), grad_feats ──────────

@triton.autotune(configs=_GX_CFGS, key=['LOGN', 'Cin', 'Cout'],
                 prune_configs_by={'early_config_prune': _prune_gx})
@triton.heuristics(_BLK_HEUR)
@triton.jit
def _flex_bwd_gx(feats, W, Wt, b, q, gout, nbr, sorted_idx, S, gfeats,
                 N, LOGN, Cin, Cout, q_stride,
                 blk_taps, blk_seg,
                 K: tl.constexpr, CINP: tl.constexpr, BF16: tl.constexpr, Q_SHARED: tl.constexpr,
                 B1: tl.constexpr, BCO: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * B1 + tl.arange(0, B1)
    rm = r < N
    rows = tl.load(sorted_idx + r, mask=rm, other=0).to(tl.int64)
    ci = tl.arange(0, CINP)
    cim = ci < Cin
    xj = tl.load(feats + rows[:, None] * Cin + ci[None, :], mask=rm[:, None] & cim[None, :], other=0.0)
    if BF16:
        xj = xj.to(tl.bfloat16)
    NK = N * K
    acc = tl.zeros([B1, CINP], dtype=tl.float32)
    t0 = tl.load(blk_seg + pid)
    t1 = tl.load(blk_seg + pid + 1)
    for t in range(t0, t1):
        v = tl.load(blk_taps + t)
        k = K - 1 - v
        nb = tl.load(nbr + rows * K + v, mask=rm, other=-1)
        hk = (nb >= 0) & rm
        i = tl.where(hk, nb, 0).to(tl.int64)
        sp = i * K + k
        a_ = tl.load(S + sp, mask=hk, other=0.0)
        b_ = tl.load(S + NK + sp, mask=hk, other=0.0)
        g_ = tl.load(S + 2 * NK + sp, mask=hk, other=0.0)
        d_ = tl.load(S + 3 * NK + sp, mask=hk, other=0.0)
        for co0 in range(0, Cout, BCO):
            co = co0 + tl.arange(0, BCO)
            com = co < Cout
            valid = hk[:, None] & com[None, :]
            wt = tl.load(Wt + k * Cin * Cout + ci[:, None] * Cout + co[None, :],
                         mask=cim[:, None] & com[None, :], other=0.0)
            if BF16:
                vt = tl.dot(xj, wt.to(tl.bfloat16))
            else:
                vt = tl.dot(xj, wt, input_precision='ieee')
            vt = vt + tl.load(b + k * Cout + co, mask=com, other=0.0)[None, :]
            gg = tl.load(gout + i[:, None] * Cout + co[None, :], mask=valid, other=0.0).to(tl.float32)
            if Q_SHARED:
                qq = tl.load(q + co, mask=com, other=0.0).to(tl.float32)[None, :]
            else:
                qq = tl.load(q + i[:, None] * q_stride + co[None, :], mask=valid, other=0.0).to(tl.float32)
            gv = a_[:, None] * gg + b_[:, None] * qq + g_[:, None] * vt + d_[:, None]
            gv = tl.where(valid, gv, 0.0)
            w2 = tl.load(W + k * Cout * Cin + co[:, None] * Cin + ci[None, :],
                         mask=com[:, None] & cim[None, :], other=0.0)
            if BF16:
                acc = tl.dot(gv.to(tl.bfloat16), w2.to(tl.bfloat16), acc)
            else:
                acc = tl.dot(gv, w2, acc, input_precision='ieee')
    tl.store(gfeats + rows[:, None] * Cin + ci[None, :], acc.to(gfeats.dtype.element_ty),
             mask=rm[:, None] & cim[None, :])


# ── 反向 pass C: 按 tap (FlexGEMM bwd-weight + split-K), grad_W / grad_b ──

@triton.autotune(configs=_GW_CFGS, key=['LOGN', 'Cin', 'Cout'],
                 prune_configs_by={'early_config_prune': _prune_gw})
@triton.jit
def _flex_bwd_gw(feats, Wt, b, q, gout, pi, pj, pseg, S, gW_part, gb_part,
                 N, LOGN, Cin, Cout, q_stride, SPLIT,
                 K: tl.constexpr, CINP: tl.constexpr, BF16: tl.constexpr, Q_SHARED: tl.constexpr,
                 BCO: tl.constexpr, BP: tl.constexpr):
    pid = tl.program_id(0)
    n_co = tl.cdiv(Cout, BCO)
    s = pid % SPLIT
    co_blk = (pid // SPLIT) % n_co
    k = pid // (SPLIT * n_co)
    seg0 = tl.load(pseg + k)
    seg1 = tl.load(pseg + k + 1)
    per = tl.cdiv(tl.cdiv(seg1 - seg0, SPLIT), BP) * BP
    p_start = seg0 + s * per
    p_end = tl.minimum(p_start + per, seg1)
    co = co_blk * BCO + tl.arange(0, BCO)
    com = co < Cout
    ci = tl.arange(0, CINP)
    cim = ci < Cin
    wt = tl.load(Wt + k * Cin * Cout + ci[:, None] * Cout + co[None, :],
                 mask=cim[:, None] & com[None, :], other=0.0)
    if BF16:
        wt = wt.to(tl.bfloat16)
    bk = tl.load(b + k * Cout + co, mask=com, other=0.0)
    NK = N * K
    acc = tl.zeros([BCO, CINP], dtype=tl.float32)
    gb = tl.zeros([BCO], dtype=tl.float32)
    for p0 in range(p_start, p_end, BP):
        p = p0 + tl.arange(0, BP)
        pm = p < p_end
        i = tl.load(pi + p, mask=pm, other=0).to(tl.int64)
        j = tl.load(pj + p, mask=pm, other=0).to(tl.int64)
        x = tl.load(feats + j[:, None] * Cin + ci[None, :], mask=pm[:, None] & cim[None, :], other=0.0)
        if BF16:
            x = x.to(tl.bfloat16)
            vt = tl.dot(x, wt)
        else:
            vt = tl.dot(x, wt, input_precision='ieee')
        vt = vt + bk[None, :]
        valid = pm[:, None] & com[None, :]
        sp = i * K + k
        a_ = tl.load(S + sp, mask=pm, other=0.0)
        b_ = tl.load(S + NK + sp, mask=pm, other=0.0)
        g_ = tl.load(S + 2 * NK + sp, mask=pm, other=0.0)
        d_ = tl.load(S + 3 * NK + sp, mask=pm, other=0.0)
        gg = tl.load(gout + i[:, None] * Cout + co[None, :], mask=valid, other=0.0).to(tl.float32)
        if Q_SHARED:
            qq = tl.load(q + co, mask=com, other=0.0).to(tl.float32)[None, :]
        else:
            qq = tl.load(q + i[:, None] * q_stride + co[None, :], mask=valid, other=0.0).to(tl.float32)
        gv = a_[:, None] * gg + b_[:, None] * qq + g_[:, None] * vt + d_[:, None]
        gv = tl.where(valid, gv, 0.0)
        gb += tl.sum(gv, axis=0)
        if BF16:
            acc = tl.dot(tl.trans(gv.to(tl.bfloat16)), x, acc)
        else:
            acc = tl.dot(tl.trans(gv), x, acc, input_precision='ieee')
    base = (s * K + k) * Cout
    tl.store(gW_part + (base + co[:, None]) * Cin + ci[None, :], acc, mask=com[:, None] & cim[None, :])
    tl.store(gb_part + base + co, gb, mask=com)


def _num_sms(dev):
    return torch.cuda.get_device_properties(dev).multi_processor_count


class FlexAttnConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feats, W, b, q, bias, q_shared, eps, compute_dtype, fc):
        N, Cin = feats.shape
        K, Cout = W.shape[0], W.shape[1]
        bf = compute_dtype == 'bf16'
        feats_s = (feats.to(torch.bfloat16) if bf else feats).contiguous()
        W_s = (W.to(torch.bfloat16) if bf else W).contiguous()
        Wt_s = W_s.transpose(1, 2).contiguous()
        b = b.float().contiguous()
        q = q.contiguous()
        out = torch.empty(N, Cout, device=feats.device, dtype=feats.dtype)
        m_buf = torch.empty(N, device=feats.device, dtype=torch.float32)
        l_buf = torch.empty(N, device=feats.device, dtype=torch.float32)
        q_stride = 0 if q_shared else Cout
        grid = lambda META: (triton.cdiv(N, META['B1']),)
        _flex_fwd[grid](feats_s, Wt_s, b, q, bias, fc.nbr32, fc.sorted_idx, out, m_buf, l_buf,
                        N, int(math.log2(max(N, 1))), Cin, Cout, q_stride, math.sqrt(Cout), eps,
                        blk_taps=fc.blk_taps, blk_seg=fc.blk_seg,
                        K=K, BC=_next_pow2(Cout), BF16=bf)
        ctx.save_for_backward(feats_s, W_s, Wt_s, b, q, bias, out, m_buf, l_buf)
        ctx.fc = fc
        ctx.q_shared = q_shared
        ctx.eps = eps
        ctx.bf = bf
        ctx.feats_dtype, ctx.W_dtype, ctx.b_dtype = feats.dtype, W.dtype, b.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        feats_s, W_s, Wt_s, b, q, bias, out, m_buf, l_buf = ctx.saved_tensors
        fc = ctx.fc
        N, Cin = feats_s.shape
        K, Cout = W_s.shape[0], W_s.shape[1]
        dev = feats_s.device
        bf = ctx.bf
        LOGN = int(math.log2(max(N, 1)))
        q_stride = 0 if ctx.q_shared else Cout
        gout = grad_out.contiguous()
        D = (gout.float() * out.float()).sum(1).contiguous()

        S = torch.zeros(5, N * K, device=dev, dtype=torch.float32)
        gq = torch.empty(N, Cout, device=dev, dtype=torch.float32)
        grid = lambda META: (triton.cdiv(N, META['B1']),)
        _flex_bwd_rows[grid](feats_s, Wt_s, b, q, bias, fc.nbr32, fc.sorted_idx, gout, D, m_buf, l_buf,
                             S, gq,
                             N, LOGN, Cin, Cout, q_stride, math.sqrt(Cout), ctx.eps,
                             blk_taps=fc.blk_taps, blk_seg=fc.blk_seg,
                             K=K, BC=_next_pow2(Cout), BF16=bf)
        gbias = S[4].view(N, K).sum(0)

        gfeats = torch.empty(N, Cin, device=dev, dtype=ctx.feats_dtype)
        _flex_bwd_gx[grid](feats_s, W_s, Wt_s, b, q, gout, fc.nbr32, fc.sorted_idx, S, gfeats,
                           N, LOGN, Cin, Cout, q_stride,
                           blk_taps=fc.blk_taps, blk_seg=fc.blk_seg,
                           K=K, CINP=_next_pow2(Cin), BF16=bf, Q_SHARED=ctx.q_shared)

        # split-K 份数: 让 K × (Cout/64) × SPLIT ≈ 4 × SM 数, 且每份至少几块 BP
        SPLIT = max(1, min(64, (4 * _num_sms(dev)) // (K * max(1, Cout // 64)),
                           fc.P // (K * 512) if fc.P >= K * 512 else 1))
        gW_part = torch.empty(SPLIT, K, Cout, Cin, device=dev, dtype=torch.float32)
        gb_part = torch.empty(SPLIT, K, Cout, device=dev, dtype=torch.float32)
        grid_w = lambda META: (K * triton.cdiv(Cout, META['BCO']) * SPLIT,)
        _flex_bwd_gw[grid_w](feats_s, Wt_s, b, q, gout, fc.pi, fc.pj, fc.pseg, S, gW_part, gb_part,
                             N, LOGN, Cin, Cout, q_stride, SPLIT,
                             K=K, CINP=_next_pow2(Cin), BF16=bf, Q_SHARED=ctx.q_shared)
        gW = gW_part.sum(0)
        gb = gb_part.sum(0)
        gq_out = gq.sum(0) if ctx.q_shared else gq
        return (gfeats, gW.to(ctx.W_dtype), gb.to(ctx.b_dtype), gq_out.to(q.dtype), gbias.to(bias.dtype),
                None, None, None, None)


class SPFlexAttnConv3d(SPAttnConv3d):
    """k3s1 submanifold attn conv (vector/mean, Cout ≤ 256) 的 FlexGEMM 式实现。

    参数 / 邻居缓存继承 SPAttnConv3d (state_dict 与 SPFusedAttnConv3d 互通)。
    """

    def __init__(self, *args, **kwargs):
        kwargs.pop('grad_w_mode', None)
        kwargs.pop('use_fused_bwd', None)
        kwargs.pop('atomic_bn', None)
        super().__init__(*args, **kwargs)
        if self.query_mode not in ('mean', 'vector'):
            raise ValueError('SPFlexAttnConv3d 仅支持 mean / vector')
        if self.stride != 1 or self.kernel_size != 3:
            raise ValueError('SPFlexAttnConv3d 仅支持 k3s1 submanifold')
        if self.out_channels > 256 or self.in_channels > 256:
            raise ValueError('SPFlexAttnConv3d 仅支持 Cin/Cout ≤ 256 (整通道驻留寄存器)')

    def forward(self, x: SparseTensor) -> SparseTensor:
        fc = _shared_flex_cache(self, x)
        W = torch.stack([l.weight for l in self.offset_linears], 0)
        b = torch.stack([l.bias for l in self.offset_linears], 0)
        if self.query_mode == 'mean':
            # 原 _mean_query 物化 [P, Cin] 再 scatter_add, 反向 index_add; 这里 gather 核直接求邻居均值
            q = self.query(NbrMean.apply(x.feats, fc.nbr32, fc.inv_cnt))
            q_shared = False
        else:
            q = self.query.weight.reshape(-1)
            q_shared = True
        out = self._run_conv(x, W, b, q, q_shared, fc)
        return SparseTensor(out, x.coords, torch.Size([x.shape[0], self.out_channels]), x.layout)

    def _run_conv(self, x, W, b, q, q_shared, fc):
        return FlexAttnConv.apply(x.feats.contiguous(), W, b, q, self.offset_bias, q_shared, 1e-6,
                                  self.compute_dtype, fc)


# ── 通用邻居 gather 加权求和 (mean query 与高通道路径共用, 无原子) ─────────

@triton.jit
def _gather_wsum_kernel(src, idx, scale, oscale, dst, N, C, lo, hi,
                        K: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_OSCALE: tl.constexpr,
                        ACCUM: tl.constexpr, B1: tl.constexpr, BCH: tl.constexpr):
    """dst[r] (+)= oscale[r] · Σ_k scale[s] · src[s - lo],  s = idx[r, k], 只取 lo ≤ s < hi。"""
    r = tl.program_id(0) * B1 + tl.arange(0, B1)
    rm = r < N
    c = tl.program_id(1) * BCH + tl.arange(0, BCH)
    cm = c < C
    acc = tl.zeros([B1, BCH], dtype=tl.float32)
    for k in range(K):
        s = tl.load(idx + r.to(tl.int64) * K + k, mask=rm, other=-1)
        hk = (s >= lo) & (s < hi) & rm
        s64 = tl.where(hk, s, lo).to(tl.int64)
        x = tl.load(src + (s64 - lo)[:, None] * C + c[None, :],
                    mask=hk[:, None] & cm[None, :], other=0.0).to(tl.float32)
        if HAS_SCALE:
            x = x * tl.load(scale + s64, mask=hk, other=0.0)[:, None]
        acc += x
    if HAS_OSCALE:
        acc = acc * tl.load(oscale + r, mask=rm, other=0.0)[:, None]
    dptr = dst + r.to(tl.int64)[:, None] * C + c[None, :]
    m2 = rm[:, None] & cm[None, :]
    if ACCUM:
        acc += tl.load(dptr, mask=m2, other=0.0).to(tl.float32)
    tl.store(dptr, acc.to(dst.dtype.element_ty), mask=m2)


def gather_wsum(src, idx, scale=None, oscale=None, out_dtype=None, lo=0, hi=None, out=None):
    """按 [N, K] 编号表 gather 加权求和 (无原子)。src 只含编号 [lo, hi) 的行 (分块时);
    scale 按全局编号索引; out 给定时累加进 out。"""
    N, K = idx.shape
    C = src.shape[1]
    if hi is None:
        hi = lo + src.shape[0]
    accum = out is not None
    dst = out if accum else torch.empty(N, C, device=src.device, dtype=out_dtype or src.dtype)
    B1, BCH = 32, 128
    grid = (triton.cdiv(N, B1), triton.cdiv(C, BCH))
    _gather_wsum_kernel[grid](src.contiguous(), idx, scale if scale is not None else src,
                              oscale if oscale is not None else src, dst, N, C, lo, hi,
                              K=K, HAS_SCALE=scale is not None, HAS_OSCALE=oscale is not None,
                              ACCUM=accum, B1=B1, BCH=BCH, num_warps=4)
    return dst


class NbrMean(torch.autograd.Function):
    """mean_i = Σ_{命中 k} x[nbr(i,k)] / cnt_i, 不物化 [P, Cin]。
    k3s1 submanifold 邻居关系对称 (j ∈ nbr(i) ⇔ i ∈ nbr(j)), 反向 gx_j = Σ_v g[i]/cnt_i,
    i = nbr(j, v), 与前向同一个 gather 核, 无原子。"""

    @staticmethod
    def forward(ctx, x, nbr32, inv_cnt):
        ctx.save_for_backward(nbr32, inv_cnt)
        return gather_wsum(x.contiguous(), nbr32, oscale=inv_cnt)

    @staticmethod
    def backward(ctx, g):
        nbr32, inv_cnt = ctx.saved_tensors
        return gather_wsum(g.contiguous(), nbr32, scale=inv_cnt), None, None


# ── 高通道 (Cout > 256): FlexGEMM explicit-GEMM 式, 按 tap cuBLAS + 逐对行核 ──────

@triton.jit
def _pair_stats_kernel(V, b, q, bias, pi, pk, mu_out, rstd_out, logit_out,
                       P, Cout, q_stride, sqrt_c, eps,
                       BP: tl.constexpr, BC: tl.constexpr):
    """逐命中对: v = V[p] + b[k]; μ / rstd (两遍) 与 logit = q_i·LN(v)/√C + bias_k。"""
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    pm = p < P
    p64 = p.to(tl.int64)
    i = tl.load(pi + p, mask=pm, other=0).to(tl.int64)
    k = tl.load(pk + p, mask=pm, other=0).to(tl.int64)
    s1 = tl.zeros([BP], dtype=tl.float32)
    sq = tl.zeros([BP], dtype=tl.float32)
    qs = tl.zeros([BP], dtype=tl.float32)
    for c0 in range(0, Cout, BC):
        c = c0 + tl.arange(0, BC)
        m2 = pm[:, None] & (c < Cout)[None, :]
        v = tl.load(V + p64[:, None] * Cout + c[None, :], mask=m2, other=0.0) + \
            tl.load(b + k[:, None] * Cout + c[None, :], mask=m2, other=0.0)
        qq = tl.load(q + i[:, None] * q_stride + c[None, :], mask=m2, other=0.0).to(tl.float32)
        s1 += tl.sum(v, axis=1)
        sq += tl.sum(qq * v, axis=1)
        qs += tl.sum(qq, axis=1)
    mean = s1 / Cout
    s2 = tl.zeros([BP], dtype=tl.float32)
    for c0 in range(0, Cout, BC):
        c = c0 + tl.arange(0, BC)
        m2 = pm[:, None] & (c < Cout)[None, :]
        v = tl.load(V + p64[:, None] * Cout + c[None, :], mask=m2, other=0.0) + \
            tl.load(b + k[:, None] * Cout + c[None, :], mask=m2, other=0.0)
        d = tl.where(m2, v - mean[:, None], 0.0)
        s2 += tl.sum(d * d, axis=1)
    rstd = 1.0 / tl.sqrt(s2 / Cout + eps)
    logit = rstd * (sq - mean * qs) / sqrt_c + tl.load(bias + k, mask=pm, other=0.0)
    tl.store(mu_out + p, mean, mask=pm)
    tl.store(rstd_out + p, rstd, mask=pm)
    tl.store(logit_out + p, logit, mask=pm)


@triton.jit
def _pair_bwd_kernel(V, b, q, gout, D, pi, pk, mu, rstd_in, logit_in, wp, bias,
                     GV, gl_out, cq_out,
                     P, Cout, q_stride, sqrt_c,
                     BP: tl.constexpr, BC: tl.constexpr):
    """逐命中对: gl = w (gout_i·v - D_i), 组装 gv = α gout_i + β q_i + γ v + δ (存 bf16)。"""
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    pm = p < P
    p64 = p.to(tl.int64)
    i = tl.load(pi + p, mask=pm, other=0).to(tl.int64)
    k = tl.load(pk + p, mask=pm, other=0).to(tl.int64)
    gw = tl.zeros([BP], dtype=tl.float32)
    qs = tl.zeros([BP], dtype=tl.float32)
    for c0 in range(0, Cout, BC):
        c = c0 + tl.arange(0, BC)
        m2 = pm[:, None] & (c < Cout)[None, :]
        v = tl.load(V + p64[:, None] * Cout + c[None, :], mask=m2, other=0.0) + \
            tl.load(b + k[:, None] * Cout + c[None, :], mask=m2, other=0.0)
        g = tl.load(gout + i[:, None] * Cout + c[None, :], mask=m2, other=0.0).to(tl.float32)
        qq = tl.load(q + i[:, None] * q_stride + c[None, :], mask=m2, other=0.0).to(tl.float32)
        gw += tl.sum(g * v, axis=1)
        qs += tl.sum(qq, axis=1)
    w = tl.load(wp + p, mask=pm, other=0.0)
    Di = tl.load(D + i, mask=pm, other=0.0)
    mean = tl.load(mu + p, mask=pm, other=0.0)
    rs = tl.load(rstd_in + p, mask=pm, other=0.0)
    lg = tl.load(logit_in + p, mask=pm, other=0.0)
    bk = tl.load(bias + k, mask=pm, other=0.0)
    gl = tl.where(pm, w * (gw - Di), 0.0)
    m1 = gl * qs / (Cout * sqrt_c)
    m2s = gl * (lg - bk) / Cout
    alpha = w
    beta = rs * gl / sqrt_c
    gamma = -rs * rs * m2s
    delta = -rs * m1 + rs * rs * m2s * mean
    for c0 in range(0, Cout, BC):
        c = c0 + tl.arange(0, BC)
        m2 = pm[:, None] & (c < Cout)[None, :]
        v = tl.load(V + p64[:, None] * Cout + c[None, :], mask=m2, other=0.0) + \
            tl.load(b + k[:, None] * Cout + c[None, :], mask=m2, other=0.0)
        g = tl.load(gout + i[:, None] * Cout + c[None, :], mask=m2, other=0.0).to(tl.float32)
        qq = tl.load(q + i[:, None] * q_stride + c[None, :], mask=m2, other=0.0).to(tl.float32)
        gv = alpha[:, None] * g + beta[:, None] * qq + gamma[:, None] * v + delta[:, None]
        tl.store(GV + p64[:, None] * Cout + c[None, :], gv.to(GV.dtype.element_ty), mask=m2)
    tl.store(gl_out + p, gl, mask=pm)
    tl.store(cq_out + p, gl * rs / sqrt_c, mask=pm)


_CHUNK_BYTES = int(float(os.environ.get('SP_FLEX_CHUNK_MB', '512')) * 2**20)


def _chunks(P, C):
    """命中对按编号切成连续块 [lo, hi), 使每块 [n, C] fp32 缓冲 ≤ SP_FLEX_CHUNK_MB。"""
    step = max(1024, _CHUNK_BYTES // (4 * max(C, 1)))
    return [(lo, min(P, lo + step)) for lo in range(0, P, step)] or [(0, 0)]


def _tap_mm(A, B_of_k, offs, lo, hi, out):
    """按 tap 分段 GEMM: out[s-lo:e-lo] = A[s-lo:e-lo] @ B_of_k(k), [s, e) = tap k 段 ∩ [lo, hi)。
    bf16 入 fp32 出 (fp32 入则走 TF32/FP32)。"""
    for k in range(len(offs) - 1):
        s, e = max(offs[k], lo), min(offs[k + 1], hi)
        if e > s:
            if A.dtype == torch.float32:
                torch.mm(A[s - lo:e - lo], B_of_k(k), out=out[s - lo:e - lo])
            else:
                torch.mm(A[s - lo:e - lo], B_of_k(k), out_dtype=torch.float32, out=out[s - lo:e - lo])
    return out


class FlexAttnConvHighC(torch.autograd.Function):
    # 内部 cuBLAS GEMM 自行控制精度 (bf16 入 fp32 出), 须避开外层 fp16 autocast 的自动转换
    @staticmethod
    def forward(ctx, feats, W, b, q, bias, q_shared, eps, compute_dtype, fc):
        with torch.autocast('cuda', enabled=False):
            return FlexAttnConvHighC._fwd(ctx, feats, W, b, q, bias, q_shared, eps, compute_dtype, fc)

    @staticmethod
    def backward(ctx, grad_out):
        with torch.autocast('cuda', enabled=False):
            return FlexAttnConvHighC._bwd(ctx, grad_out)

    @staticmethod
    def _fwd(ctx, feats, W, b, q, bias, q_shared, eps, compute_dtype, fc):
        N, Cin = feats.shape
        K, Cout = W.shape[0], W.shape[1]
        dev = feats.device
        bf = compute_dtype == 'bf16'
        cdt = torch.bfloat16 if bf else torch.float32
        feats_c = feats.to(cdt).contiguous()
        W_c = W.to(cdt).contiguous()
        b = b.float().contiguous()
        q = q.contiguous()
        pm_map, pmt_map, flat = fc.pair_maps()
        P, offs = fc.P, fc.offs
        pj = fc.pj.long()
        Wt_k = lambda k: W_c[k].t()
        q_stride = 0 if q_shared else Cout
        BP, BC = 32, 128
        mu = torch.empty(P, device=dev, dtype=torch.float32)
        rstd = torch.empty_like(mu)
        logit = torch.empty_like(mu)
        chunks = _chunks(P, Cout)
        Vs = []
        for lo, hi in chunks:                                            # pass 1: 逐对 μ / rstd / logit
            V = _tap_mm(feats_c.index_select(0, pj[lo:hi]), Wt_k, offs, lo, hi,
                        torch.empty(hi - lo, Cout, device=dev, dtype=torch.float32))
            n = hi - lo
            _pair_stats_kernel[(triton.cdiv(n, BP),)](V, b, q, bias, fc.pi[lo:hi], fc.pk[lo:hi],
                                                      mu[lo:hi], rstd[lo:hi], logit[lo:hi],
                                                      n, Cout, q_stride, math.sqrt(Cout), eps,
                                                      BP=BP, BC=BC, num_warps=4)
            if len(chunks) == 1:
                Vs.append(V)                                             # 单块: 留给 pass 2 免重算
            del V
        L = torch.full((N * K,), float('-inf'), device=dev, dtype=torch.float32)
        L[flat] = logit
        w = torch.softmax(L.view(N, K), 1)                               # 每行至少命中自身
        del L
        wp = w.view(-1)[flat].contiguous()
        out = torch.mm(w, b)                                             # Σ_k w_ik b_k
        for ci, (lo, hi) in enumerate(chunks):                           # pass 2: out += Σ w v (gather, 无原子)
            V = Vs.pop() if Vs else _tap_mm(feats_c.index_select(0, pj[lo:hi]), Wt_k, offs, lo, hi,
                                            torch.empty(hi - lo, Cout, device=dev, dtype=torch.float32))
            gather_wsum(V, pm_map, scale=wp, lo=lo, hi=hi, out=out)
            del V
        out = out.to(feats.dtype)
        ctx.save_for_backward(feats_c, W_c, b, q, bias, out, mu, rstd, logit, wp)
        ctx.fc, ctx.q_shared = fc, q_shared
        ctx.feats_dtype, ctx.W_dtype, ctx.b_dtype = feats.dtype, W.dtype, b.dtype
        return out

    @staticmethod
    def _bwd(ctx, grad_out):
        feats_c, W_c, b, q, bias, out, mu, rstd, logit, wp = ctx.saved_tensors
        fc = ctx.fc
        N, Cin = feats_c.shape
        K, Cout = W_c.shape[0], W_c.shape[1]
        P, offs = fc.P, fc.offs
        dev = feats_c.device
        pm_map, pmt_map, flat = fc.pair_maps()
        pj = fc.pj.long()
        gout = grad_out.contiguous()
        D = (gout.float() * out.float()).sum(1).contiguous()
        q_stride = 0 if ctx.q_shared else Cout
        BP, BC = 32, 128
        gl = torch.empty(P, device=dev, dtype=torch.float32)
        cq = torch.empty_like(gl)
        gW = torch.zeros(K, Cout, Cin, device=dev, dtype=torch.float32)
        gb = torch.zeros(K, Cout, device=dev, dtype=torch.float32)
        gq = torch.zeros(N, Cout, device=dev, dtype=torch.float32)
        gfeats = torch.zeros(N, Cin, device=dev, dtype=torch.float32)
        f32 = W_c.dtype == torch.float32
        for lo, hi in _chunks(P, max(Cout, Cin)):
            n = hi - lo
            Xp = feats_c.index_select(0, pj[lo:hi])
            V = _tap_mm(Xp, lambda k: W_c[k].t(), offs, lo, hi,
                        torch.empty(n, Cout, device=dev, dtype=torch.float32))
            GV = torch.empty(n, Cout, device=dev, dtype=W_c.dtype)
            _pair_bwd_kernel[(triton.cdiv(n, BP),)](V, b, q, gout, D, fc.pi[lo:hi], fc.pk[lo:hi],
                                                    mu[lo:hi], rstd[lo:hi], logit[lo:hi], wp[lo:hi], bias,
                                                    GV, gl[lo:hi], cq[lo:hi], n, Cout, q_stride, math.sqrt(Cout),
                                                    BP=BP, BC=BC, num_warps=4)
            gather_wsum(V, pm_map, scale=cq, lo=lo, hi=hi, out=gq)      # Σ_k cq · v_ik (不含 b)
            del V
            # 逐 tap cuBLAS: gW_k += GV_kᵀ X_k, GX_k = GV_k W_k; gb_k += Σ GV_k
            for k in range(K):
                s, e = max(offs[k], lo), min(offs[k + 1], hi)
                if e <= s:
                    continue
                g_k, x_k = GV[s - lo:e - lo], Xp[s - lo:e - lo]
                gW[k] += torch.mm(g_k.t(), x_k) if f32 else torch.mm(g_k.t(), x_k, out_dtype=torch.float32)
                gb[k] += g_k.float().sum(0)
            GX = _tap_mm(GV, lambda k: W_c[k], offs, lo, hi,
                         torch.empty(n, Cin, device=dev, dtype=torch.float32))
            del Xp, GV
            gather_wsum(GX, pmt_map, lo=lo, hi=hi, out=gfeats)           # 按输入行聚合, 无原子
            del GX
        # gq_i = Σ_k cq (v_ik + b_k - μ_ik): 补上 bias 与 μ 项
        CQ = torch.zeros(N * K, device=dev, dtype=torch.float32)
        CQ[flat] = cq
        CQm = torch.zeros(N * K, device=dev, dtype=torch.float32)
        CQm[flat] = cq * mu
        gq.addmm_(CQ.view(N, K), b).sub_(CQm.view(N, K).sum(1, keepdim=True))
        GL = torch.zeros(N * K, device=dev, dtype=torch.float32)
        GL[flat] = gl
        gbias = GL.view(N, K).sum(0)
        gq_out = gq.sum(0) if ctx.q_shared else gq
        return (gfeats.to(ctx.feats_dtype), gW.to(ctx.W_dtype), gb.to(ctx.b_dtype), gq_out.to(q.dtype),
                gbias.to(bias.dtype), None, None, None, None)


class SPFlexAttnConv3dHighC(SPFlexAttnConv3d):
    """k3s1 submanifold attn conv (vector/mean, 任意通道, 面向 Cout > 256)。

    FlexGEMM explicit-GEMM 式: 只对真实命中对按 tap 做 cuBLAS GEMM (bf16 入 fp32 出),
    LN/打分/gv 走逐对 Triton 行核 (通道分块), 输出 / grad_feats 用 [N,K] 命中对编号表
    gather 求和 (无原子); 前向只保存逐对 μ/rstd/logit/w 标量, 反向重算 V。
    """

    def __init__(self, *args, **kwargs):
        kwargs.pop('grad_w_mode', None)
        kwargs.pop('use_fused_bwd', None)
        kwargs.pop('atomic_bn', None)
        SPAttnConv3d.__init__(self, *args, **kwargs)
        if self.query_mode not in ('mean', 'vector'):
            raise ValueError('SPFlexAttnConv3dHighC 仅支持 mean / vector')
        if self.stride != 1 or self.kernel_size != 3:
            raise ValueError('SPFlexAttnConv3dHighC 仅支持 k3s1 submanifold')

    def _run_conv(self, x, W, b, q, q_shared, fc):
        return FlexAttnConvHighC.apply(x.feats.contiguous(), W, b, q, self.offset_bias, q_shared, 1e-6,
                                       self.compute_dtype, fc)
