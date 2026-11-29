"""ABCD 四方案 attn conv 的 Triton 融合核 (两遍式结构, 全部新文件, 不改现有代码)。

结构 (详见 sp_attn_conv_abcd.py):
  打分遍  score_softmax_fwd : gather ln_x + 逐 tap 向量打分 + mask + softmax → w[N,K]
  聚合遍  agg_fwd           : 大 tile gather-GEMM, 逐 tap dot(x_nbr, W_kᵀ) 乘 w 累加 (+bias)
          pool_fwd          : C 方案加权池化 agg = Σ_k w·x_nbr (无 GEMM, 纯带宽)
  反向    bwd_gx            : grad_x_value 原子 scatter (Σ_k w·gout @ W_k),
                              顺带产出双线性形 t[n,k] = gout·(W_k x_nbr) (免 value 重算)
          bwd_gw            : grad_W[k] += Σ_n w·gout[n] ⊗ x_nbr (dot 转置 + 原子), 不物化
          bwd_pool_value    : C 方案: grad_x_value += scatter(w·gagg); 产出 g[n,k] = gagg·x_nbr
          softmax_bwd       : gl = w·(g − Σ_k w·g), [N,K] 上
          bwd_score         : grad_x_score += scatter(gl·u_k); grad_u[k] += Σ gl·ln_x_nbr (原子)

梯度分流: value 路 (v=W_k x) 梯度回原始 x; score 路 (s=u·ln_x) 梯度回 ln_x。
无 LN 时 ln_x 与 x 是同一张量, autograd 自动合并两份梯度。
所有核 fp32 计算; bf16 仅用于 agg/bwd 的 tl.dot 输入 (USE_BF16), 梯度缓冲恒 fp32。
K 维张量一律 pad 到 KP=next_pow2(K) (Triton 要求 2 的幂), 越界 lane mask 置 0。
核内全局常量必须 tl.constexpr; @triton.jit 核必须在真实 .py 文件中 (inspect 取源码)。
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_NEG = tl.constexpr(-1.0e30)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# ── 打分遍: logits[n,k] = Σ_c ln_x[nbr(n,k),c]·u[k,c] (+bias_k), mask, softmax ──
@triton.jit
def _score_softmax_fwd(x_ptr, u_ptr, bias_ptr, nbr_ptr, hit_ptr, count_ptr, w_ptr,
                       N, CIN: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
                       HAS_BIAS: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    nm = offs_n < N
    cnt = tl.load(count_ptr + offs_n, mask=nm, other=0)
    has = cnt > 0
    offs_c = tl.arange(0, BC)
    offs_k = tl.arange(0, KP)
    km = offs_k < K
    logits = tl.zeros((BN, KP), dtype=tl.float32)
    for k in tl.static_range(K):
        nbr = tl.load(nbr_ptr + offs_n * K + k, mask=nm, other=0)
        acc = tl.zeros((BN,), dtype=tl.float32)
        for c0 in range(0, CIN, BC):
            cm = (c0 + offs_c) < CIN
            xv = tl.load(x_ptr + nbr[:, None] * CIN + (c0 + offs_c)[None, :],
                         mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            uv = tl.load(u_ptr + k * CIN + c0 + offs_c, mask=cm, other=0.0).to(tl.float32)
            acc += tl.sum(xv * uv[None, :], axis=1)
        logits = tl.where((offs_k == k)[None, :], acc[:, None], logits)
    if HAS_BIAS:
        bv = tl.load(bias_ptr + offs_k, mask=km, other=0.0).to(tl.float32)
        logits += bv[None, :]
    hit = tl.load(hit_ptr + offs_n[:, None] * K + offs_k[None, :],
                  mask=nm[:, None] & km[None, :], other=0)
    logits = tl.where(hit & has[:, None], logits, _NEG)
    m = tl.max(logits, axis=1)
    e = tl.exp(logits - m[:, None])
    s = tl.sum(e, axis=1)
    w = tl.where(has[:, None], e / tl.where(s > 0, s, 1.0)[:, None], 0.0)
    tl.store(w_ptr + offs_n[:, None] * K + offs_k[None, :], w,
             mask=nm[:, None] & km[None, :])


# ── 聚合遍前向: out[n,:] = Σ_k w[n,k]·(x[nbr] @ W[k]ᵀ + b[k]) ──
@triton.jit
def _agg_fwd(x_ptr, w_ptr, W_ptr, b_ptr, nbr_ptr, hit_ptr, out_ptr,
             N, CIN: tl.constexpr, COUT: tl.constexpr, K: tl.constexpr,
             HAS_BIAS: tl.constexpr, USE_BF16: tl.constexpr,
             BN: tl.constexpr, BC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    nm = offs_n < N
    offs_c = pid_c * BC + tl.arange(0, BC)
    cm = offs_c < COUT
    acc = tl.zeros((BN, BC), dtype=tl.float32)
    for k in tl.static_range(K):
        nbr = tl.load(nbr_ptr + offs_n * K + k, mask=nm, other=0)
        wk = tl.load(w_ptr + offs_n * K + k, mask=nm, other=0.0)
        hit = tl.load(hit_ptr + offs_n * K + k, mask=nm, other=0)
        wk = tl.where(hit, wk, 0.0)
        for c0 in range(0, CIN, BC):
            offs_d = c0 + tl.arange(0, BC)
            dm = offs_d < CIN
            xv = tl.load(x_ptr + nbr[:, None] * CIN + offs_d[None, :],
                         mask=nm[:, None] & dm[None, :], other=0.0)
            # W[k] 布局 [COUT, CIN], 取转置 tile [CIN, COUT]
            wt = tl.load(W_ptr + k * COUT * CIN + offs_c[None, :] * CIN + offs_d[:, None],
                         mask=dm[:, None] & cm[None, :], other=0.0)
            if USE_BF16:
                p = tl.dot(xv.to(tl.bfloat16), wt.to(tl.bfloat16), out_dtype=tl.float32)
            else:
                p = tl.dot(xv, wt, out_dtype=tl.float32, input_precision="ieee")
            acc += wk[:, None] * p
        if HAS_BIAS:
            bv = tl.load(b_ptr + k * COUT + offs_c, mask=cm, other=0.0)
            acc += wk[:, None] * bv[None, :]
    tl.store(out_ptr + offs_n[:, None] * COUT + offs_c[None, :], acc,
             mask=nm[:, None] & cm[None, :])


# ── C 方案池化前向: agg[n,:] = Σ_k w[n,k]·x[nbr] (无 GEMM) ──
@triton.jit
def _pool_fwd(x_ptr, w_ptr, nbr_ptr, hit_ptr, out_ptr,
              N, CIN: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    nm = offs_n < N
    offs_c = pid_c * BC + tl.arange(0, BC)
    cm = offs_c < CIN
    acc = tl.zeros((BN, BC), dtype=tl.float32)
    for k in tl.static_range(K):
        nbr = tl.load(nbr_ptr + offs_n * K + k, mask=nm, other=0)
        wk = tl.load(w_ptr + offs_n * K + k, mask=nm, other=0.0)
        hit = tl.load(hit_ptr + offs_n * K + k, mask=nm, other=0)
        wk = tl.where(hit, wk, 0.0)
        xv = tl.load(x_ptr + nbr[:, None] * CIN + offs_c[None, :],
                     mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
        acc += wk[:, None] * xv
    tl.store(out_ptr + offs_n[:, None] * CIN + offs_c[None, :], acc,
             mask=nm[:, None] & cm[None, :])


# ── 反向: grad_x_value[nbr] 原子 += w·gout @ W[k]; 顺带 t[n,k] = gout·(W_k x_nbr) ──
@triton.jit
def _bwd_gx(x_ptr, x_grad_ptr, gout_ptr, w_ptr, W_ptr, nbr_ptr, hit_ptr, t_ptr,
            N, CIN: tl.constexpr, COUT: tl.constexpr, K: tl.constexpr,
            USE_BF16: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    nm = offs_n < N
    offs_d = pid_c * BC + tl.arange(0, BC)
    dm = offs_d < CIN
    for k in tl.static_range(K):
        nbr = tl.load(nbr_ptr + offs_n * K + k, mask=nm, other=0)
        wk = tl.load(w_ptr + offs_n * K + k, mask=nm, other=0.0)
        hit = tl.load(hit_ptr + offs_n * K + k, mask=nm, other=0)
        wk = tl.where(hit, wk, 0.0)
        xv = tl.load(x_ptr + nbr[:, None] * CIN + offs_d[None, :],
                     mask=nm[:, None] & dm[None, :], other=0.0).to(tl.float32)
        acc = tl.zeros((BN, BC), dtype=tl.float32)
        t_acc = tl.zeros((BN,), dtype=tl.float32)
        for c0 in range(0, COUT, BC):
            offs_c = c0 + tl.arange(0, BC)
            cm = offs_c < COUT
            gv = tl.load(gout_ptr + offs_n[:, None] * COUT + offs_c[None, :],
                         mask=nm[:, None] & cm[None, :], other=0.0)
            # W[k][c,d] tile [COUT, CIN]
            wv = tl.load(W_ptr + k * COUT * CIN + offs_c[:, None] * CIN + offs_d[None, :],
                         mask=cm[:, None] & dm[None, :], other=0.0)
            if USE_BF16:
                p = tl.dot(gv.to(tl.bfloat16), wv.to(tl.bfloat16), out_dtype=tl.float32)
            else:
                p = tl.dot(gv, wv, out_dtype=tl.float32, input_precision="ieee")
            acc += p
            t_acc += tl.sum(p * xv, axis=1)
        tl.atomic_add(t_ptr + offs_n * K + k, t_acc, mask=nm)
        # 逐 tap scatter: 每个 k 的邻居不同, 必须在循环内原子累加
        tl.atomic_add(x_grad_ptr + nbr[:, None] * CIN + offs_d[None, :], wk[:, None] * acc,
                      mask=nm[:, None] & dm[None, :])


# ── 反向: grad_W[k,c,d] 原子 += Σ_n w·gout[n,c]·x[nbr,d] (不物化 gv_buf/xg) ──
@triton.jit
def _bwd_gw(x_ptr, gout_ptr, w_ptr, nbr_ptr, hit_ptr, gw_ptr,
            N, CIN: tl.constexpr, COUT: tl.constexpr, K: tl.constexpr,
            USE_BF16: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr, BD: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_n = pid_n * BN + tl.arange(0, BN)
    nm = offs_n < N
    offs_c = pid_c * BC + tl.arange(0, BC)
    cm = offs_c < COUT
    offs_d = pid_d * BD + tl.arange(0, BD)
    dm = offs_d < CIN
    for k in tl.static_range(K):
        nbr = tl.load(nbr_ptr + offs_n * K + k, mask=nm, other=0)
        wk = tl.load(w_ptr + offs_n * K + k, mask=nm, other=0.0)
        hit = tl.load(hit_ptr + offs_n * K + k, mask=nm, other=0)
        wk = tl.where(hit, wk, 0.0)
        xv = tl.load(x_ptr + nbr[:, None] * CIN + offs_d[None, :],
                     mask=nm[:, None] & dm[None, :], other=0.0)
        gv = tl.load(gout_ptr + offs_n[:, None] * COUT + offs_c[None, :],
                     mask=nm[:, None] & cm[None, :], other=0.0)
        gv = gv * wk[:, None]
        if USE_BF16:
            p = tl.dot(tl.trans(gv.to(tl.bfloat16)), xv.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            p = tl.dot(tl.trans(gv), xv, out_dtype=tl.float32, input_precision="ieee")
        tl.atomic_add(gw_ptr + k * COUT * CIN + offs_c[:, None] * CIN + offs_d[None, :], p,
                      mask=cm[:, None] & dm[None, :])


# ── C 方案池化反向 (value 路): grad_x_value[nbr] 原子 += w·gagg; g[n,k] = gagg·x_nbr ──
@triton.jit
def _bwd_pool_value(x_ptr, x_grad_ptr, gagg_ptr, w_ptr, nbr_ptr, hit_ptr, g_ptr,
                    N, CIN: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    nm = offs_n < N
    offs_c = tl.arange(0, BC)
    for k in tl.static_range(K):
        nbr = tl.load(nbr_ptr + offs_n * K + k, mask=nm, other=0)
        wk = tl.load(w_ptr + offs_n * K + k, mask=nm, other=0.0)
        hit = tl.load(hit_ptr + offs_n * K + k, mask=nm, other=0)
        wk = tl.where(hit, wk, 0.0)
        g_acc = tl.zeros((BN,), dtype=tl.float32)
        for c0 in range(0, CIN, BC):
            cm = (c0 + offs_c) < CIN
            xv = tl.load(x_ptr + nbr[:, None] * CIN + (c0 + offs_c)[None, :],
                         mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            ga = tl.load(gagg_ptr + offs_n[:, None] * CIN + (c0 + offs_c)[None, :],
                         mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            tl.atomic_add(x_grad_ptr + nbr[:, None] * CIN + (c0 + offs_c)[None, :],
                          wk[:, None] * ga, mask=nm[:, None] & cm[None, :])
            g_acc += tl.sum(ga * xv, axis=1)
        tl.store(g_ptr + offs_n * K + k, g_acc, mask=nm)


# ── softmax 反向: gl = w·(g − Σ_k w·g), 缺失 tap 置 0 ──
@triton.jit
def _softmax_bwd(w_ptr, g_ptr, hit_ptr, count_ptr, gl_ptr,
                 N, K: tl.constexpr, KP: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    nm = offs_n < N
    offs_k = tl.arange(0, KP)
    km = offs_k < K
    m2 = nm[:, None] & km[None, :]
    w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :], mask=m2, other=0.0)
    g = tl.load(g_ptr + offs_n[:, None] * K + offs_k[None, :], mask=m2, other=0.0)
    hit = tl.load(hit_ptr + offs_n[:, None] * K + offs_k[None, :], mask=m2, other=0)
    cnt = tl.load(count_ptr + offs_n, mask=nm, other=0)
    g = tl.where(hit & (cnt > 0)[:, None], g, 0.0)
    s = tl.sum(w * g, axis=1)
    gl = w * (g - s[:, None])
    tl.store(gl_ptr + offs_n[:, None] * K + offs_k[None, :], gl, mask=m2)


# ── 打分反向: grad_x_score[nbr] 原子 += gl·u_k; grad_u[k] 原子 += Σ_n gl·ln_x[nbr] ──
@triton.jit
def _bwd_score(x_ptr, x_grad_ptr, gl_ptr, u_ptr, nbr_ptr, hit_ptr, gu_ptr,
               N, CIN: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    nm = offs_n < N
    offs_c = tl.arange(0, BC)
    for k in tl.static_range(K):
        nbr = tl.load(nbr_ptr + offs_n * K + k, mask=nm, other=0)
        gl = tl.load(gl_ptr + offs_n * K + k, mask=nm, other=0.0)
        hit = tl.load(hit_ptr + offs_n * K + k, mask=nm, other=0)
        gl = tl.where(hit, gl, 0.0)
        for c0 in range(0, CIN, BC):
            cm = (c0 + offs_c) < CIN
            xv = tl.load(x_ptr + nbr[:, None] * CIN + (c0 + offs_c)[None, :],
                         mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            uv = tl.load(u_ptr + k * CIN + c0 + offs_c, mask=cm, other=0.0).to(tl.float32)
            tl.atomic_add(x_grad_ptr + nbr[:, None] * CIN + (c0 + offs_c)[None, :],
                          gl[:, None] * uv[None, :], mask=nm[:, None] & cm[None, :])
            tl.atomic_add(gu_ptr + k * CIN + c0 + offs_c, tl.sum(gl[:, None] * xv, axis=0),
                          mask=cm)


# ── 稀疏路径 (命中对驱动, 按 tap 紧凑索引): 只对命中行做 GEMM, 避免缺失 tap 空转 ──
# rows_ptr[M]: 命中行号按 tap 分组; ts_ptr[K+1]: 各 tap 起止。grid=(K, cdiv(N,BN), ...)
@triton.jit
def _agg_fwd_tap(x_ptr, w_ptr, W_ptr, b_ptr, nbr_ptr, rows_ptr, ts_ptr, out_ptr,
                 N, CIN: tl.constexpr, COUT: tl.constexpr, K: tl.constexpr,
                 HAS_BIAS: tl.constexpr, USE_BF16: tl.constexpr,
                 BN: tl.constexpr, BC: tl.constexpr):
    k = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_c = tl.program_id(2)
    s = tl.load(ts_ptr + k)
    e = tl.load(ts_ptr + k + 1)
    m = pid_n * BN + tl.arange(0, BN)
    valid = (s + m) < e
    rows = tl.load(rows_ptr + s + m, mask=valid, other=0)
    offs_c = pid_c * BC + tl.arange(0, BC)
    cm = offs_c < COUT
    nbr = tl.load(nbr_ptr + rows * K + k, mask=valid, other=0)
    wk = tl.load(w_ptr + rows * K + k, mask=valid, other=0.0)
    acc = tl.zeros((BN, BC), dtype=tl.float32)
    for c0 in range(0, CIN, BC):
        offs_d = c0 + tl.arange(0, BC)
        dm = offs_d < CIN
        xv = tl.load(x_ptr + nbr[:, None] * CIN + offs_d[None, :],
                     mask=valid[:, None] & dm[None, :], other=0.0)
        wt = tl.load(W_ptr + k * COUT * CIN + offs_c[None, :] * CIN + offs_d[:, None],
                     mask=dm[:, None] & cm[None, :], other=0.0)
        if USE_BF16:
            p = tl.dot(xv.to(tl.bfloat16), wt.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            p = tl.dot(xv, wt, out_dtype=tl.float32, input_precision="ieee")
        acc += wk[:, None] * p
    if HAS_BIAS:
        bv = tl.load(b_ptr + k * COUT + offs_c, mask=cm, other=0.0)
        acc += wk[:, None] * bv[None, :]
    tl.atomic_add(out_ptr + rows[:, None] * COUT + offs_c[None, :], acc,
                  mask=valid[:, None] & cm[None, :])


@triton.jit
def _bwd_gx_tap(x_ptr, x_grad_ptr, gout_ptr, w_ptr, W_ptr, nbr_ptr, rows_ptr, ts_ptr, t_ptr,
                N, CIN: tl.constexpr, COUT: tl.constexpr, K: tl.constexpr,
                USE_BF16: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr):
    k = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_c = tl.program_id(2)
    s = tl.load(ts_ptr + k)
    e = tl.load(ts_ptr + k + 1)
    m = pid_n * BN + tl.arange(0, BN)
    valid = (s + m) < e
    rows = tl.load(rows_ptr + s + m, mask=valid, other=0)
    offs_d = pid_c * BC + tl.arange(0, BC)
    dm = offs_d < CIN
    nbr = tl.load(nbr_ptr + rows * K + k, mask=valid, other=0)
    wk = tl.load(w_ptr + rows * K + k, mask=valid, other=0.0)
    xv = tl.load(x_ptr + nbr[:, None] * CIN + offs_d[None, :],
                 mask=valid[:, None] & dm[None, :], other=0.0).to(tl.float32)
    acc = tl.zeros((BN, BC), dtype=tl.float32)
    t_acc = tl.zeros((BN,), dtype=tl.float32)
    for c0 in range(0, COUT, BC):
        offs_c = c0 + tl.arange(0, BC)
        cm = offs_c < COUT
        gv = tl.load(gout_ptr + rows[:, None] * COUT + offs_c[None, :],
                     mask=valid[:, None] & cm[None, :], other=0.0)
        wv = tl.load(W_ptr + k * COUT * CIN + offs_c[:, None] * CIN + offs_d[None, :],
                     mask=cm[:, None] & dm[None, :], other=0.0)
        if USE_BF16:
            p = tl.dot(gv.to(tl.bfloat16), wv.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            p = tl.dot(gv, wv, out_dtype=tl.float32, input_precision="ieee")
        acc += p
        t_acc += tl.sum(p * xv, axis=1)
    tl.atomic_add(t_ptr + rows * K + k, t_acc, mask=valid)
    tl.atomic_add(x_grad_ptr + nbr[:, None] * CIN + offs_d[None, :], wk[:, None] * acc,
                  mask=valid[:, None] & dm[None, :])


@triton.jit
def _bwd_gw_tap(x_ptr, gout_ptr, w_ptr, nbr_ptr, rows_ptr, ts_ptr, gw_ptr,
                N, CIN: tl.constexpr, COUT: tl.constexpr, K: tl.constexpr,
                USE_BF16: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr,
                BD: tl.constexpr, ND: tl.constexpr):
    k = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_cd = tl.program_id(2)
    pid_c = pid_cd // ND
    pid_d = pid_cd % ND
    s = tl.load(ts_ptr + k)
    e = tl.load(ts_ptr + k + 1)
    m = pid_n * BN + tl.arange(0, BN)
    valid = (s + m) < e
    rows = tl.load(rows_ptr + s + m, mask=valid, other=0)
    offs_c = pid_c * BC + tl.arange(0, BC)
    cm = offs_c < COUT
    offs_d = pid_d * BD + tl.arange(0, BD)
    dm = offs_d < CIN
    nbr = tl.load(nbr_ptr + rows * K + k, mask=valid, other=0)
    wk = tl.load(w_ptr + rows * K + k, mask=valid, other=0.0)
    xv = tl.load(x_ptr + nbr[:, None] * CIN + offs_d[None, :],
                 mask=valid[:, None] & dm[None, :], other=0.0)
    gv = tl.load(gout_ptr + rows[:, None] * COUT + offs_c[None, :],
                 mask=valid[:, None] & cm[None, :], other=0.0)
    gv = gv * wk[:, None]
    if USE_BF16:
        p = tl.dot(tl.trans(gv.to(tl.bfloat16)), xv.to(tl.bfloat16), out_dtype=tl.float32)
    else:
        p = tl.dot(tl.trans(gv), xv, out_dtype=tl.float32, input_precision="ieee")
    tl.atomic_add(gw_ptr + k * COUT * CIN + offs_c[:, None] * CIN + offs_d[None, :], p,
                  mask=cm[:, None] & dm[None, :])


@triton.jit
def _pool_fwd_tap(x_ptr, w_ptr, nbr_ptr, rows_ptr, ts_ptr, out_ptr,
                  N, CIN: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr):
    k = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_c = tl.program_id(2)
    s = tl.load(ts_ptr + k)
    e = tl.load(ts_ptr + k + 1)
    m = pid_n * BN + tl.arange(0, BN)
    valid = (s + m) < e
    rows = tl.load(rows_ptr + s + m, mask=valid, other=0)
    offs_c = pid_c * BC + tl.arange(0, BC)
    cm = offs_c < CIN
    nbr = tl.load(nbr_ptr + rows * K + k, mask=valid, other=0)
    wk = tl.load(w_ptr + rows * K + k, mask=valid, other=0.0)
    xv = tl.load(x_ptr + nbr[:, None] * CIN + offs_c[None, :],
                 mask=valid[:, None] & cm[None, :], other=0.0).to(tl.float32)
    tl.atomic_add(out_ptr + rows[:, None] * CIN + offs_c[None, :], wk[:, None] * xv,
                  mask=valid[:, None] & cm[None, :])


@triton.jit
def _bwd_pool_value_tap(x_ptr, x_grad_ptr, gagg_ptr, w_ptr, nbr_ptr, rows_ptr, ts_ptr, g_ptr,
                        N, CIN: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr):
    k = tl.program_id(0)
    pid_n = tl.program_id(1)
    s = tl.load(ts_ptr + k)
    e = tl.load(ts_ptr + k + 1)
    m = pid_n * BN + tl.arange(0, BN)
    valid = (s + m) < e
    rows = tl.load(rows_ptr + s + m, mask=valid, other=0)
    nbr = tl.load(nbr_ptr + rows * K + k, mask=valid, other=0)
    wk = tl.load(w_ptr + rows * K + k, mask=valid, other=0.0)
    offs_c = tl.arange(0, BC)
    g_acc = tl.zeros((BN,), dtype=tl.float32)
    for c0 in range(0, CIN, BC):
        cm = (c0 + offs_c) < CIN
        xv = tl.load(x_ptr + nbr[:, None] * CIN + (c0 + offs_c)[None, :],
                     mask=valid[:, None] & cm[None, :], other=0.0).to(tl.float32)
        ga = tl.load(gagg_ptr + rows[:, None] * CIN + (c0 + offs_c)[None, :],
                     mask=valid[:, None] & cm[None, :], other=0.0).to(tl.float32)
        tl.atomic_add(x_grad_ptr + nbr[:, None] * CIN + (c0 + offs_c)[None, :],
                      wk[:, None] * ga, mask=valid[:, None] & cm[None, :])
        g_acc += tl.sum(ga * xv, axis=1)
    tl.atomic_add(g_ptr + rows * K + k, g_acc, mask=valid)


# ── Python 侧 launch 封装 ─────────────────────────────────────────────
def score_softmax_fwd(x, u, bias, nbr_idx, hit, count):
    """x[N_in,Cin] (LN 后或原始), u[K,Cin], bias[K]或None → w[N_out,K] fp32。"""
    N = nbr_idx.shape[0]
    CIN = x.shape[1]
    K = u.shape[0]
    w = torch.empty(N, K, dtype=torch.float32, device=x.device)
    if N == 0:
        return w
    BN = _env_int('ABCD_SCORE_BN', 128)
    BC = min(triton.next_power_of_2(CIN), 64)
    _score_softmax_fwd[(triton.cdiv(N, BN),)](
        x, u, bias if bias is not None else x, nbr_idx, hit.to(torch.int32), count, w,
        N, CIN=CIN, K=K, KP=triton.next_power_of_2(K),
        HAS_BIAS=bias is not None, BN=BN, BC=BC, num_warps=4)
    return w


def agg_fwd(x, w, W, b, nbr_idx, hit, use_bf16=False, out=None):
    """out[n] = Σ_k w[n,k]·(x[nbr]@W[k]ᵀ + b[k]); W[K,Cout,Cin], b[K,Cout]或None。"""
    N = w.shape[0]
    CIN = x.shape[1]
    K, COUT, _ = W.shape
    if out is None:
        out = torch.empty(N, COUT, dtype=torch.float32, device=x.device)
    if N == 0:
        return out
    BN = _env_int('ABCD_AGG_BN', 32)
    BC = _env_int('ABCD_AGG_BC', 64)
    grid = (triton.cdiv(N, BN), triton.cdiv(COUT, BC))
    _agg_fwd[grid](x, w, W, b if b is not None else x, nbr_idx, hit.to(torch.int32), out,
                   N, CIN=CIN, COUT=COUT, K=K, HAS_BIAS=b is not None, USE_BF16=use_bf16,
                   BN=BN, BC=BC, num_warps=4)
    return out


def pool_fwd(x, w, nbr_idx, hit, out=None):
    """C 方案: agg[n] = Σ_k w[n,k]·x[nbr] → [N_out,Cin] fp32。"""
    N = w.shape[0]
    CIN = x.shape[1]
    K = w.shape[1]
    if out is None:
        out = torch.empty(N, CIN, dtype=torch.float32, device=x.device)
    if N == 0:
        return out
    BN = _env_int('ABCD_POOL_BN', 64)
    BC = min(triton.next_power_of_2(CIN), 128)
    grid = (triton.cdiv(N, BN), triton.cdiv(CIN, BC))
    _pool_fwd[grid](x, w, nbr_idx, hit.to(torch.int32), out,
                    N, CIN=CIN, K=K, BN=BN, BC=BC, num_warps=4)
    return out


def bwd_gx(x, gout, w, W, nbr_idx, hit, x_grad, t, use_bf16=False):
    """grad_x_value 原子累加; t[N,K] 原子累加 gout·(W_k x_nbr) (须预置 0)。"""
    N, COUT = gout.shape
    K, _, CIN = W.shape
    if N == 0:
        return
    BN = _env_int('ABCD_GX_BN', 32)
    BC = _env_int('ABCD_GX_BC', 64)
    grid = (triton.cdiv(N, BN), triton.cdiv(CIN, BC))
    _bwd_gx[grid](x, x_grad, gout, w, W, nbr_idx, hit.to(torch.int32), t,
                  N, CIN=CIN, COUT=COUT, K=K, USE_BF16=use_bf16, BN=BN, BC=BC, num_warps=4)


def bwd_gw(x, gout, w, nbr_idx, hit, gw, use_bf16=False):
    N = w.shape[0]
    CIN = x.shape[1]
    K, COUT, _ = gw.shape
    if N == 0:
        return
    BN = _env_int('ABCD_GW_BN', 16)
    BC = _env_int('ABCD_GW_BC', 64)
    BD = _env_int('ABCD_GW_BD', 64)
    grid = (triton.cdiv(N, BN), triton.cdiv(COUT, BC), triton.cdiv(CIN, BD))
    _bwd_gw[grid](x, gout, w, nbr_idx, hit.to(torch.int32), gw,
                  N, CIN=CIN, COUT=COUT, K=K, USE_BF16=use_bf16,
                  BN=BN, BC=BC, BD=BD, num_warps=4)


def bwd_pool_value(x, gagg, w, nbr_idx, hit, x_grad):
    """C 方案 value 路: grad_x_value 原子累加; 返回 g[N_out,K] = gagg·x_nbr。"""
    N = w.shape[0]
    CIN = x.shape[1]
    K = w.shape[1]
    g = torch.empty(N, K, dtype=torch.float32, device=x.device)
    if N == 0:
        return g
    BN = _env_int('ABCD_SCORE_BN', 128)
    BC = min(triton.next_power_of_2(CIN), 64)
    _bwd_pool_value[(triton.cdiv(N, BN),)](x, x_grad, gagg, w, nbr_idx, hit.to(torch.int32), g,
                                           N, CIN=CIN, K=K, BN=BN, BC=BC, num_warps=4)
    return g


def softmax_bwd(w, g, hit, count):
    N, K = w.shape
    gl = torch.empty_like(w)
    if N == 0:
        return gl
    BN = _env_int('ABCD_SM_BN', 256)
    _softmax_bwd[(triton.cdiv(N, BN),)](w, g, hit.to(torch.int32), count, gl,
                                        N, K=K, KP=triton.next_power_of_2(K), BN=BN, num_warps=4)
    return gl


def bwd_score(ln_x, gl, u, nbr_idx, hit, x_grad_score, gu):
    """score 路: grad_x_score 原子累加 gl·u_k; gu[K,Cin] 原子累加 Σ gl·ln_x_nbr。"""
    N = gl.shape[0]
    CIN = ln_x.shape[1]
    K = u.shape[0]
    if N == 0:
        return
    BN = _env_int('ABCD_SCORE_BN', 128)
    BC = min(triton.next_power_of_2(CIN), 64)
    _bwd_score[(triton.cdiv(N, BN),)](ln_x, x_grad_score, gl, u, nbr_idx, hit.to(torch.int32), gu,
                                      N, CIN=CIN, K=K, BN=BN, BC=BC, num_warps=4)


# ── 稀疏路径封装 (hit_rows[M] 按 tap 分组, tap_start[K+1]) ──────────────
def _max_tap(tap_start):
    """各 tap 最大命中行数 (收紧 grid, 避免空程序)。"""
    return int((tap_start[1:] - tap_start[:-1]).max().item())


_GRID_YZ_MAX = 65535  # CUDA gridDim.y/z 上限; tap 核行块在 grid Y


def _tap_row_chunks(hit_rows, tap_start, bn):
    """行分块: 保证每段 cdiv(max_tap, bn) <= 65535 (大 N 时 grid Y 不超限)。

    tap 核全部原子累加且行块独立, 分段多次 launch 与单次完全等价。
    小 N 时仅一段, 直接返回原张量 (零拷贝)。
    """
    max_rows = _GRID_YZ_MAX * bn
    counts = tap_start[1:] - tap_start[:-1]
    if int(counts.max().item()) <= max_rows:
        yield hit_rows, tap_start
        return
    n_chunk = triton.cdiv(int(counts.max().item()), max_rows)
    starts = tap_start[:-1]
    for j in range(n_chunk):
        lo = starts + j * max_rows
        hi = torch.minimum(lo + max_rows, tap_start[1:])
        seg_len = (hi - lo).clamp_min(0)
        pieces = [hit_rows[int(s):int(s + l)] for s, l in zip(lo.tolist(), seg_len.tolist()) if l > 0]
        rows = torch.cat(pieces) if pieces else hit_rows[:0]
        ts = torch.zeros_like(tap_start)
        torch.cumsum(seg_len, 0, out=ts[1:])
        yield rows, ts


def agg_fwd_tap(x, w, W, b, nbr_idx, hit_rows, tap_start, use_bf16=False):
    N = w.shape[0]
    CIN = x.shape[1]
    K, COUT, _ = W.shape
    out = torch.zeros(N, COUT, dtype=torch.float32, device=x.device)
    if N == 0 or hit_rows.shape[0] == 0:
        return out
    BN = _env_int('ABCD_AGG_BN', 32)
    BC = _env_int('ABCD_AGG_BC', 64)
    for rows, ts in _tap_row_chunks(hit_rows, tap_start, BN):
        grid = (K, triton.cdiv(_max_tap(ts), BN), triton.cdiv(COUT, BC))
        _agg_fwd_tap[grid](x, w, W, b if b is not None else x, nbr_idx, rows, ts, out,
                           N, CIN=CIN, COUT=COUT, K=K, HAS_BIAS=b is not None, USE_BF16=use_bf16,
                           BN=BN, BC=BC, num_warps=4)
    return out


def bwd_gx_tap(x, gout, w, W, nbr_idx, hit_rows, tap_start, x_grad, t, use_bf16=False):
    N = gout.shape[0]
    K, _, CIN = W.shape
    if N == 0 or hit_rows.shape[0] == 0:
        return
    BN = _env_int('ABCD_GX_BN', 32)
    BC = _env_int('ABCD_GX_BC', 64)
    for rows, ts in _tap_row_chunks(hit_rows, tap_start, BN):
        grid = (K, triton.cdiv(_max_tap(ts), BN), triton.cdiv(CIN, BC))
        _bwd_gx_tap[grid](x, x_grad, gout, w, W, nbr_idx, rows, ts, t,
                          N, CIN=CIN, COUT=gout.shape[1], K=K, USE_BF16=use_bf16,
                          BN=BN, BC=BC, num_warps=4)


def bwd_gw_tap(x, gout, w, nbr_idx, hit_rows, tap_start, gw, use_bf16=False):
    N = w.shape[0]
    CIN = x.shape[1]
    K, COUT, _ = gw.shape
    if N == 0 or hit_rows.shape[0] == 0:
        return
    BN = _env_int('ABCD_GW_BN', 16)
    BC = _env_int('ABCD_GW_BC', 64)
    BD = _env_int('ABCD_GW_BD', 64)
    for rows, ts in _tap_row_chunks(hit_rows, tap_start, BN):
        grid = (K, triton.cdiv(_max_tap(ts), BN), triton.cdiv(COUT, BC) * triton.cdiv(CIN, BD))
        _bwd_gw_tap[grid](x, gout, w, nbr_idx, rows, ts, gw,
                          N, CIN=CIN, COUT=COUT, K=K, USE_BF16=use_bf16,
                          BN=BN, BC=BC, BD=BD, ND=triton.cdiv(CIN, BD), num_warps=4)


def pool_fwd_tap(x, w, nbr_idx, hit_rows, tap_start):
    N = w.shape[0]
    CIN = x.shape[1]
    K = w.shape[1]
    out = torch.zeros(N, CIN, dtype=torch.float32, device=x.device)
    if N == 0 or hit_rows.shape[0] == 0:
        return out
    BN = _env_int('ABCD_POOL_BN', 64)
    BC = min(triton.next_power_of_2(CIN), 128)
    for rows, ts in _tap_row_chunks(hit_rows, tap_start, BN):
        grid = (K, triton.cdiv(_max_tap(ts), BN), triton.cdiv(CIN, BC))
        _pool_fwd_tap[grid](x, w, nbr_idx, rows, ts, out,
                            N, CIN=CIN, K=K, BN=BN, BC=BC, num_warps=4)
    return out


def bwd_pool_value_tap(x, gagg, w, nbr_idx, hit_rows, tap_start, x_grad):
    N = w.shape[0]
    CIN = x.shape[1]
    K = w.shape[1]
    g = torch.zeros(N, K, dtype=torch.float32, device=x.device)
    if N == 0 or hit_rows.shape[0] == 0:
        return g
    BN = _env_int('ABCD_SCORE_BN', 128)
    BC = min(triton.next_power_of_2(CIN), 64)
    for rows, ts in _tap_row_chunks(hit_rows, tap_start, BN):
        grid = (K, triton.cdiv(_max_tap(ts), BN))
        _bwd_pool_value_tap[grid](x, x_grad, gagg, w, nbr_idx, rows, ts, g,
                                  N, CIN=CIN, K=K, BN=BN, BC=BC, num_warps=4)
    return g