"""SPAttnConv3d 的 Triton 融合注意力尾部 (LN + 打分 + softmax + 加权聚合)。

把原本在稠密 [N, K, C] 上分多个 kernel 做的 LayerNorm / query 打分 / softmax / 加权求和
融成单个 kernel: 每个输出体素一个 program, values[n] 只从全局读一次, key/logits/weights
全部驻留寄存器, 仅写出 out[n, C] 与少量反向归约缓冲。支持 vector / mean 两种 per-voxel
query 语义 (matrix 模式 logits 为 [K,C] 需 tl.dot, 暂走 torch 路径)。

前向: out[n] = sum_k softmax_k(q_n·LN(values[n,k]) / sqrt(C) + bias[k]) * values[n,k]
反向: 重算 LN, 融合 softmax-backward + LN-backward, 输出 grad_values[N,K,C] 以及
      grad_bias / grad_q 的逐体素部分和 (再由 torch 归约, 避免原子加竞争)。
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _pool_fwd(values_ptr, hit_ptr, q_ptr, bias_ptr, out_ptr, w_ptr,
              K, C, q_stride_n, eps, sqrt_c,
              BK: tl.constexpr, BC: tl.constexpr):
    n = tl.program_id(0)
    k = tl.arange(0, BK)
    c = tl.arange(0, BC)
    km = k < K
    cm = c < C
    m2 = km[:, None] & cm[None, :]
    v = tl.load(values_ptr + n * K * C + k[:, None] * C + c[None, :], mask=m2, other=0.0)
    hit = tl.load(hit_ptr + n * K + k, mask=km, other=0)
    mean = tl.sum(v, axis=1) / C
    diff = v - mean[:, None]
    var = tl.sum(diff * diff, axis=1) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    key = diff * rstd[:, None]
    q = tl.load(q_ptr + n * q_stride_n + c, mask=cm, other=0.0)
    bias = tl.load(bias_ptr + k, mask=km, other=0.0)
    logits = tl.sum(key * q[None, :], axis=1) / sqrt_c + bias
    has_hit = tl.sum(hit) > 0
    logits = tl.where(km & (hit > 0) & has_hit, logits, float('-inf'))
    mx = tl.max(logits, axis=0)
    mx = tl.where(has_hit, mx, 0.0)
    e = tl.exp(logits - mx)
    se = tl.sum(e, axis=0)
    w = e / tl.where(se > 0, se, 1.0)
    w = tl.where(has_hit, w, 0.0)
    out = tl.sum(v * w[:, None], axis=0)
    out = tl.where(has_hit, out, 0.0)
    tl.store(out_ptr + n * C + c, out, mask=cm)
    tl.store(w_ptr + n * K + k, w, mask=km)


@triton.jit
def _pool_bwd(values_ptr, hit_ptr, q_ptr, w_ptr, gout_ptr,
              gvalues_ptr, gl_ptr, gq_ptr,
              K, C, q_stride_n, eps, sqrt_c,
              Q_SHARED: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr):
    n = tl.program_id(0)
    k = tl.arange(0, BK)
    c = tl.arange(0, BC)
    km = k < K
    cm = c < C
    m2 = km[:, None] & cm[None, :]
    v = tl.load(values_ptr + n * K * C + k[:, None] * C + c[None, :], mask=m2, other=0.0)
    w = tl.load(w_ptr + n * K + k, mask=km, other=0.0)
    gout = tl.load(gout_ptr + n * C + c, mask=cm, other=0.0)
    q = tl.load(q_ptr + n * q_stride_n + c, mask=cm, other=0.0)
    mean = tl.sum(v, axis=1) / C
    diff = v - mean[:, None]
    var = tl.sum(diff * diff, axis=1) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    key = diff * rstd[:, None]
    # out = sum_k v_k * w_k
    gv = gout[None, :] * w[:, None]
    gw = tl.sum(gout[None, :] * v, axis=1)
    # softmax backward
    s = tl.sum(w * gw)
    gl = w * (gw - s)
    # logits = sum_c key_c*q_c / sqrt + bias
    gq = tl.sum(gl[:, None] * key, axis=0) / sqrt_c
    gkey = gl[:, None] * q[None, :] / sqrt_c
    # LayerNorm backward
    m1 = tl.sum(gkey, axis=1) / C
    m2r = tl.sum(gkey * key, axis=1) / C
    gv = gv + rstd[:, None] * (gkey - m1[:, None] - key * m2r[:, None])
    gv = tl.where(m2, gv, 0.0)
    tl.store(gvalues_ptr + n * K * C + k[:, None] * C + c[None, :], gv, mask=m2)
    tl.store(gl_ptr + n * K + k, gl, mask=km)
    if Q_SHARED:
        tl.store(gq_ptr + n * C + c, gq, mask=cm)        # 逐体素部分和, 外部归约
    else:
        tl.store(gq_ptr + n * C + c, gq, mask=cm)        # mean: 直接逐体素梯度


def _next_pow2(x):
    return 1 << (int(x) - 1).bit_length()


class FusedAttnPool(torch.autograd.Function):
    """values[N,K,C], hit[N,K], q (vector:[C] / mean:[N,C]), bias[K] -> out[N,C]。"""

    @staticmethod
    def forward(ctx, values, hit, q, bias, q_shared, eps):
        N, K, C = values.shape
        BK, BC = _next_pow2(K), _next_pow2(C)
        out = torch.empty(N, C, device=values.device, dtype=values.dtype)
        w = torch.empty(N, K, device=values.device, dtype=values.dtype)
        q_stride_n = 0 if q_shared else C
        sqrt_c = math.sqrt(C)
        _pool_fwd[(N,)](values, hit, q, bias, out, w, K, C, q_stride_n, eps, sqrt_c,
                        BK=BK, BC=BC, num_warps=8)
        ctx.save_for_backward(values, hit, q, w)
        ctx.q_shared = q_shared
        ctx.eps = eps
        ctx.sqrt_c = sqrt_c
        ctx.BK, ctx.BC = BK, BC
        return out

    @staticmethod
    def backward(ctx, grad_out):
        values, hit, q, w = ctx.saved_tensors
        N, K, C = values.shape
        grad_out = grad_out.contiguous()
        gvalues = torch.empty_like(values)
        gl = torch.empty(N, K, device=values.device, dtype=values.dtype)
        gq = torch.empty(N, C, device=values.device, dtype=values.dtype)
        q_stride_n = 0 if ctx.q_shared else C
        _pool_bwd[(N,)](values, hit, q, w, grad_out, gvalues, gl, gq,
                        K, C, q_stride_n, ctx.eps, ctx.sqrt_c,
                        Q_SHARED=ctx.q_shared, BK=ctx.BK, BC=ctx.BC, num_warps=8)
        grad_bias = gl.sum(0)
        grad_q = gq.sum(0) if ctx.q_shared else gq
        return gvalues, None, grad_q, grad_bias, None, None


def fused_attn_pool(values, hit, q, bias, q_shared, eps=1e-6):
    return FusedAttnPool.apply(values, hit, q, bias, q_shared, eps)