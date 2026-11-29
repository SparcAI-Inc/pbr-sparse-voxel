"""SPAttnConv3d 的全融合版本 (flash-attention 式逐 tap 在线 softmax)。

与 sp_attn_conv_triton.py 的「尾部融合」不同, 这里把 gather + per-tap value 投影 + LN +
打分 + softmax + 加权聚合全部融进单个 kernel: 逐 tap 用 tl.dot 算 value (可走 bf16/tf32
张量核), 立即做 LN/打分并以 online-softmax 累加进 acc, **全程不物化 values[N,K,C]**,
前向峰值显存只剩 acc[BN,C] 与少量统计量。

反向采用重算 (activation-checkpointing 式): 由保存的 feats/索引/权重重新算出 values 与
softmax 权重, 再用解析公式求 grad_feats/grad_W/grad_b/grad_q/grad_bias (反向阶段会临时
物化 [N,K,C], 前向不会)。语义与 SPAttnConv3d 的 vector/mean 完全一致。
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .sp_attn_conv import SPAttnConv3d
from ..basic import SparseTensor

_NEG = tl.constexpr(-1.0e30)


@triton.jit
def _fused_fwd(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr, q_ptr, bias_ptr,
               out_ptr, l_ptr, m_ptr,
               N_out, K, Cin, Cout, q_stride_n, sqrt_c, eps,
               BN: tl.constexpr, BC: tl.constexpr, CIN: tl.constexpr,
               BF16: tl.constexpr, TF32: tl.constexpr):
    pid = tl.program_id(0)
    n = pid * BN + tl.arange(0, BN)
    nm = n < N_out
    c = tl.arange(0, BC)
    cm = c < Cout
    q = tl.load(q_ptr + n[:, None] * q_stride_n + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0)
    m_i = tl.full([BN], _NEG, dtype=tl.float32)
    l_i = tl.zeros([BN], dtype=tl.float32)
    acc = tl.zeros([BN, BC], dtype=tl.float32)
    for k in range(K):
        idx = tl.load(nbr_ptr + n * K + k, mask=nm, other=0)
        hk = tl.load(hit_ptr + n * K + k, mask=nm, other=0)
        vk = tl.zeros([BN, BC], dtype=tl.float32)
        for cin0 in range(0, Cin, CIN):
            ci = cin0 + tl.arange(0, CIN)
            cim = ci < Cin
            xk = tl.load(feats_ptr + idx[:, None] * Cin + ci[None, :],
                         mask=nm[:, None] & cim[None, :] & (hk > 0)[:, None], other=0.0)
            Wk = tl.load(W_ptr + k * Cout * Cin + c[:, None] * Cin + ci[None, :],
                         mask=cm[:, None] & cim[None, :], other=0.0)
            if BF16:
                vk += tl.dot(xk.to(tl.bfloat16), tl.trans(Wk.to(tl.bfloat16)))
            elif TF32:
                vk += tl.dot(xk, tl.trans(Wk), input_precision='tf32')
            else:
                vk += tl.dot(xk, tl.trans(Wk), input_precision='ieee')
        bk = tl.load(b_ptr + k * Cout + c, mask=cm, other=0.0)
        vk = vk + bk[None, :]
        vk = tl.where((hk > 0)[:, None] & nm[:, None] & cm[None, :], vk, 0.0)
        mean = tl.sum(vk, axis=1) / Cout
        diff = vk - mean[:, None]
        var = tl.sum(diff * diff, axis=1) / Cout
        rstd = 1.0 / tl.sqrt(var + eps)
        key = diff * rstd[:, None]
        logits = tl.sum(key * q, axis=1) / sqrt_c + tl.load(bias_ptr + k)
        logits = tl.where((hk > 0) & nm, logits, _NEG)
        m_new = tl.maximum(m_i, logits)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(logits - m_new)
        l_i = l_i * alpha + p
        acc = acc * alpha[:, None] + p[:, None] * vk
        m_i = m_new
    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    out = tl.where(nm[:, None] & cm[None, :], out, 0.0)
    tl.store(out_ptr + n[:, None] * Cout + c[None, :], out, mask=nm[:, None] & cm[None, :])
    tl.store(l_ptr + n, l_i, mask=nm)
    tl.store(m_ptr + n, m_i, mask=nm)


def _next_pow2(x):
    return 1 << (int(x) - 1).bit_length()


@triton.jit
def _fused_bwd(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr, q_ptr, bias_ptr,
               out_ptr, m_ptr, l_ptr, gout_ptr,
               gv_ptr, gl_ptr, gq_ptr, gfeats_ptr,
               N_out, K, Cin, Cout, q_stride_n, sqrt_c, eps,
               BN: tl.constexpr, BC: tl.constexpr, CIN: tl.constexpr,
               BF16: tl.constexpr, TF32: tl.constexpr):
    pid = tl.program_id(0)
    n = pid * BN + tl.arange(0, BN)
    nm = n < N_out
    c = tl.arange(0, BC)
    cm = c < Cout
    q = tl.load(q_ptr + n[:, None] * q_stride_n + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0)
    m_i = tl.load(m_ptr + n, mask=nm, other=0.0)
    l_i = tl.load(l_ptr + n, mask=nm, other=1.0)
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    out = tl.load(out_ptr + n[:, None] * Cout + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0)
    gout = tl.load(gout_ptr + n[:, None] * Cout + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0)
    D = tl.sum(gout * out, axis=1)                       # = sum_k w_k*gw_k
    gq_acc = tl.zeros([BN, BC], dtype=tl.float32)
    for k in range(K):
        idx = tl.load(nbr_ptr + n * K + k, mask=nm, other=0)
        hk = tl.load(hit_ptr + n * K + k, mask=nm, other=0)
        vk = tl.zeros([BN, BC], dtype=tl.float32)
        for cin0 in range(0, Cin, CIN):
            ci = cin0 + tl.arange(0, CIN)
            cim = ci < Cin
            xk = tl.load(feats_ptr + idx[:, None] * Cin + ci[None, :],
                         mask=nm[:, None] & cim[None, :] & (hk > 0)[:, None], other=0.0)
            Wk = tl.load(W_ptr + k * Cout * Cin + c[:, None] * Cin + ci[None, :],
                         mask=cm[:, None] & cim[None, :], other=0.0)
            if BF16:
                vk += tl.dot(xk.to(tl.bfloat16), tl.trans(Wk.to(tl.bfloat16)))
            elif TF32:
                vk += tl.dot(xk, tl.trans(Wk), input_precision='tf32')
            else:
                vk += tl.dot(xk, tl.trans(Wk), input_precision='ieee')
        bk = tl.load(b_ptr + k * Cout + c, mask=cm, other=0.0)
        vk = vk + bk[None, :]
        vk = tl.where((hk > 0)[:, None] & nm[:, None] & cm[None, :], vk, 0.0)
        mean = tl.sum(vk, axis=1) / Cout
        diff = vk - mean[:, None]
        var = tl.sum(diff * diff, axis=1) / Cout
        rstd = 1.0 / tl.sqrt(var + eps)
        key = diff * rstd[:, None]
        logits = tl.sum(key * q, axis=1) / sqrt_c + tl.load(bias_ptr + k)
        logits = tl.where((hk > 0) & nm, logits, _NEG)
        w = tl.exp(logits - m_i) / l_safe                # 恢复最终 softmax 权重
        gv = gout * w[:, None]                           # 直接梯度
        gw = tl.sum(gout * vk, axis=1)
        gl = w * (gw - D)                                # softmax-bwd
        gq_acc += gl[:, None] * key / sqrt_c
        gkey = gl[:, None] * q / sqrt_c
        m1 = tl.sum(gkey, axis=1) / Cout                 # LN-bwd
        m2 = tl.sum(gkey * key, axis=1) / Cout
        gv = gv + rstd[:, None] * (gkey - m1[:, None] - key * m2[:, None])
        gv = tl.where((hk > 0)[:, None] & nm[:, None] & cm[None, :], gv, 0.0)
        tl.store(gv_ptr + (n[:, None] * K + k) * Cout + c[None, :], gv, mask=nm[:, None] & cm[None, :])
        tl.store(gl_ptr + n * K + k, gl, mask=nm)
        for cin0 in range(0, Cin, CIN):                  # grad_feats = gv @ W_k, 原子 scatter
            ci = cin0 + tl.arange(0, CIN)
            cim = ci < Cin
            Wk2 = tl.load(W_ptr + k * Cout * Cin + c[:, None] * Cin + ci[None, :],
                          mask=cm[:, None] & cim[None, :], other=0.0)
            if BF16:
                gxk = tl.dot(gv.to(tl.bfloat16), Wk2.to(tl.bfloat16))
            elif TF32:
                gxk = tl.dot(gv, Wk2, input_precision='tf32')
            else:
                gxk = tl.dot(gv, Wk2, input_precision='ieee')
            tl.atomic_add(gfeats_ptr + idx[:, None] * Cin + ci[None, :], gxk,
                          mask=nm[:, None] & cim[None, :] & (hk > 0)[:, None])
    tl.store(gq_ptr + n[:, None] * Cout + c[None, :], gq_acc, mask=nm[:, None] & cm[None, :])


@triton.jit
def _fused_bwd_atomic(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr, q_ptr, bias_ptr,
                      out_ptr, m_ptr, l_ptr, gout_ptr,
                      gl_ptr, gq_ptr, gfeats_ptr, gb_ptr, gW_ptr,
                      N_out, K, Cin, Cout, q_stride_n, sqrt_c, eps,
                      BN: tl.constexpr, BC: tl.constexpr, CIN: tl.constexpr,
                      BF16: tl.constexpr, TF32: tl.constexpr):
    # 与 _fused_bwd 同骨架, 但 grad_W / grad_b 在核内直接原子累加到 [K,Cout,Cin]/[K,Cout],
    # 不物化 gv_buf[N,K,C] 与 xg[N,K,Cin] → 反向峰值显存大幅下降。
    pid = tl.program_id(0)
    n = pid * BN + tl.arange(0, BN)
    nm = n < N_out
    c = tl.arange(0, BC)
    cm = c < Cout
    q = tl.load(q_ptr + n[:, None] * q_stride_n + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0)
    m_i = tl.load(m_ptr + n, mask=nm, other=0.0)
    l_i = tl.load(l_ptr + n, mask=nm, other=1.0)
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    out = tl.load(out_ptr + n[:, None] * Cout + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0)
    gout = tl.load(gout_ptr + n[:, None] * Cout + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0)
    D = tl.sum(gout * out, axis=1)
    gq_acc = tl.zeros([BN, BC], dtype=tl.float32)
    for k in range(K):
        idx = tl.load(nbr_ptr + n * K + k, mask=nm, other=0)
        hk = tl.load(hit_ptr + n * K + k, mask=nm, other=0)
        vk = tl.zeros([BN, BC], dtype=tl.float32)
        for cin0 in range(0, Cin, CIN):
            ci = cin0 + tl.arange(0, CIN)
            cim = ci < Cin
            xk = tl.load(feats_ptr + idx[:, None] * Cin + ci[None, :],
                         mask=nm[:, None] & cim[None, :] & (hk > 0)[:, None], other=0.0)
            Wk = tl.load(W_ptr + k * Cout * Cin + c[:, None] * Cin + ci[None, :],
                         mask=cm[:, None] & cim[None, :], other=0.0)
            if BF16:
                vk += tl.dot(xk.to(tl.bfloat16), tl.trans(Wk.to(tl.bfloat16)))
            elif TF32:
                vk += tl.dot(xk, tl.trans(Wk), input_precision='tf32')
            else:
                vk += tl.dot(xk, tl.trans(Wk), input_precision='ieee')
        bk = tl.load(b_ptr + k * Cout + c, mask=cm, other=0.0)
        vk = vk + bk[None, :]
        vk = tl.where((hk > 0)[:, None] & nm[:, None] & cm[None, :], vk, 0.0)
        mean = tl.sum(vk, axis=1) / Cout
        diff = vk - mean[:, None]
        var = tl.sum(diff * diff, axis=1) / Cout
        rstd = 1.0 / tl.sqrt(var + eps)
        key = diff * rstd[:, None]
        logits = tl.sum(key * q, axis=1) / sqrt_c + tl.load(bias_ptr + k)
        logits = tl.where((hk > 0) & nm, logits, _NEG)
        w = tl.exp(logits - m_i) / l_safe
        gv = gout * w[:, None]
        gw = tl.sum(gout * vk, axis=1)
        gl = w * (gw - D)
        gq_acc += gl[:, None] * key / sqrt_c
        gkey = gl[:, None] * q / sqrt_c
        m1 = tl.sum(gkey, axis=1) / Cout
        m2 = tl.sum(gkey * key, axis=1) / Cout
        gv = gv + rstd[:, None] * (gkey - m1[:, None] - key * m2[:, None])
        gv = tl.where((hk > 0)[:, None] & nm[:, None] & cm[None, :], gv, 0.0)
        tl.store(gl_ptr + n * K + k, gl, mask=nm)
        gb_part = tl.sum(gv, axis=0)                     # grad_b[k] 核内归约
        tl.atomic_add(gb_ptr + k * Cout + c, gb_part, mask=cm)
        gvt = tl.trans(gv)                               # [BC, BN]
        for cin0 in range(0, Cin, CIN):
            ci = cin0 + tl.arange(0, CIN)
            cim = ci < Cin
            xk = tl.load(feats_ptr + idx[:, None] * Cin + ci[None, :],
                         mask=nm[:, None] & cim[None, :] & (hk > 0)[:, None], other=0.0)
            Wk2 = tl.load(W_ptr + k * Cout * Cin + c[:, None] * Cin + ci[None, :],
                          mask=cm[:, None] & cim[None, :], other=0.0)
            if BF16:
                gxk = tl.dot(gv.to(tl.bfloat16), Wk2.to(tl.bfloat16))
                gWk = tl.dot(gvt.to(tl.bfloat16), xk.to(tl.bfloat16))
            elif TF32:
                gxk = tl.dot(gv, Wk2, input_precision='tf32')
                gWk = tl.dot(gvt, xk, input_precision='tf32')
            else:
                gxk = tl.dot(gv, Wk2, input_precision='ieee')
                gWk = tl.dot(gvt, xk, input_precision='ieee')
            tl.atomic_add(gfeats_ptr + idx[:, None] * Cin + ci[None, :], gxk,
                          mask=nm[:, None] & cim[None, :] & (hk > 0)[:, None])
            tl.atomic_add(gW_ptr + k * Cout * Cin + c[:, None] * Cin + ci[None, :], gWk,
                          mask=cm[:, None] & cim[None, :])
    tl.store(gq_ptr + n[:, None] * Cout + c[None, :], gq_acc, mask=nm[:, None] & cm[None, :])


class FusedAttnConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feats, nbr, hit, W, b, q, bias, q_shared, eps, compute_dtype, fused_bwd, grad_w_mode, atomic_bn):
        N_out, K = nbr.shape
        Cin, Cout = feats.shape[1], W.shape[1]
        BN = 16
        BC = _next_pow2(Cout)
        CIN = min(64, _next_pow2(Cin))
        # bf16 计算时保存 bf16 副本: 核内 dot 本就 cast bf16, 数值逐位一致,
        # 保存显存减半且前向读带宽减半; 梯度缓冲仍用原始 dtype (fp32 原子加)。
        bf16_save = (compute_dtype == 'bf16')
        feats_s = feats.to(torch.bfloat16) if bf16_save else feats
        W_s = W.to(torch.bfloat16) if bf16_save else W
        out = torch.empty(N_out, Cout, device=feats.device, dtype=feats.dtype)
        l_buf = torch.empty(N_out, device=feats.device, dtype=torch.float32)
        m_buf = torch.empty(N_out, device=feats.device, dtype=torch.float32)
        q_stride_n = 0 if q_shared else Cout
        grid = (triton.cdiv(N_out, BN),)
        _fused_fwd[grid](feats_s, nbr, hit, W_s, b, q, bias, out, l_buf, m_buf,
                         N_out, K, Cin, Cout, q_stride_n, math.sqrt(Cout), eps,
                         BN=BN, BC=BC, CIN=CIN,
                         BF16=(compute_dtype == 'bf16'), TF32=(compute_dtype == 'tf32'),
                         num_warps=8)
        ctx.save_for_backward(feats_s, nbr, hit, W_s, b, q, bias, out, l_buf, m_buf)
        ctx.feats_dtype = feats.dtype
        ctx.W_dtype = W.dtype
        ctx.q_shared = q_shared
        ctx.eps = eps
        ctx.compute_dtype = compute_dtype
        ctx.fused_bwd = fused_bwd
        ctx.grad_w_mode = grad_w_mode
        ctx.atomic_bn = atomic_bn
        ctx.BN, ctx.BC, ctx.CIN = BN, BC, CIN
        return out

    @staticmethod
    def backward(ctx, grad_out):
        feats, nbr, hit, W, b, q, bias, out, l_buf, m_buf = ctx.saved_tensors
        N_out, K = nbr.shape
        Cin, Cout = feats.shape[1], W.shape[1]
        eps = ctx.eps
        sqrt_c = math.sqrt(Cout)
        gout = grad_out.contiguous()
        if ctx.fused_bwd:
            if ctx.grad_w_mode == 'atomic':
                return FusedAttnConv._bwd_atomic(ctx, feats, nbr, hit, W, b, q, bias,
                                                 out, l_buf, m_buf, gout)
            return FusedAttnConv._bwd_fused(ctx, feats, nbr, hit, W, b, q, bias,
                                            out, l_buf, m_buf, gout)
        # torch 重算回退: bf16 保存的副本升回原始 dtype, 与原实现完全一致
        feats = feats.to(ctx.feats_dtype)
        W = W.to(ctx.W_dtype)
        hitb = hit.bool()
        xg = torch.index_select(feats, 0, nbr.reshape(-1)).view(N_out, K, Cin)
        values = torch.einsum('nkc,kdc->nkd', xg, W) + b[None]
        values = values * hitb[:, :, None]
        mean = values.mean(-1, keepdim=True)
        diff = values - mean
        var = (diff * diff).mean(-1, keepdim=True)
        rstd = (var + eps).rsqrt()
        key = diff * rstd
        qb = q if q.dim() == 1 else q[:, None, :]
        logits = (key * qb).sum(-1) / sqrt_c + bias[None, :]
        has_hit = hitb.any(1)
        logits = logits.masked_fill(~hitb & has_hit[:, None], float('-inf'))
        w = torch.softmax(logits, 1)
        gv = gout[:, None, :] * w[:, :, None]
        gw = (gout[:, None, :] * values).sum(-1)
        gl = w * (gw - (w * gw).sum(1, keepdim=True))
        gq = (gl[:, :, None] * key).sum(1) / sqrt_c
        gkey = gl[:, :, None] * qb / sqrt_c
        m1 = gkey.mean(-1, keepdim=True)
        m2 = (gkey * key).mean(-1, keepdim=True)
        gv = gv + rstd * (gkey - m1 - key * m2)
        gv = gv * hitb[:, :, None]
        gxg = torch.einsum('nkd,kdc->nkc', gv, W)
        gfeats = torch.zeros_like(feats).index_add_(0, nbr.reshape(-1), gxg.reshape(-1, Cin))
        gW = torch.einsum('nkd,nkc->kdc', gv, xg)
        gb = gv.sum(0)
        gbias = gl.sum(0)
        gq_out = gq.sum(0) if ctx.q_shared else gq
        return gfeats, None, None, gW, gb, gq_out, gbias, None, None, None, None, None, None

    @staticmethod
    def _bwd_fused(ctx, feats, nbr, hit, W, b, q, bias, out, l_buf, m_buf, gout):
        N_out, K = nbr.shape
        Cin, Cout = feats.shape[1], W.shape[1]
        BN, BC, CIN = ctx.BN, ctx.BC, ctx.CIN
        cd = ctx.compute_dtype
        gv_buf = torch.empty(N_out, K, Cout, device=feats.device, dtype=ctx.feats_dtype)
        gl_buf = torch.empty(N_out, K, device=feats.device, dtype=ctx.feats_dtype)
        gq_buf = torch.empty(N_out, Cout, device=feats.device, dtype=ctx.feats_dtype)
        gfeats = torch.zeros(N_out, Cin, device=feats.device, dtype=ctx.feats_dtype)
        q_stride_n = 0 if ctx.q_shared else Cout
        grid = (triton.cdiv(N_out, BN),)
        _fused_bwd[grid](feats, nbr, hit, W, b, q, bias, out, m_buf, l_buf, gout,
                         gv_buf, gl_buf, gq_buf, gfeats,
                         N_out, K, Cin, Cout, q_stride_n, math.sqrt(Cout), ctx.eps,
                         BN=BN, BC=BC, CIN=CIN,
                         BF16=(cd == 'bf16'), TF32=(cd == 'tf32'), num_warps=4)
        # grad_W 走一次 batched GEMM 归约 (避免逐体素原子加竞争)
        xg = torch.index_select(feats, 0, nbr.reshape(-1)).view(N_out, K, Cin)
        if cd == 'bf16':
            gW = torch.einsum('nkd,nkc->kdc', gv_buf.to(torch.bfloat16), xg.to(torch.bfloat16)).to(ctx.W_dtype)
        else:
            gW = torch.einsum('nkd,nkc->kdc', gv_buf, xg).to(ctx.W_dtype)
        gb = gv_buf.sum(0).to(b.dtype)
        gbias = gl_buf.sum(0)
        gq_out = (gq_buf.sum(0) if ctx.q_shared else gq_buf).to(q.dtype)
        return gfeats, None, None, gW, gb, gq_out, gbias, None, None, None, None, None, None

    @staticmethod
    def _bwd_atomic(ctx, feats, nbr, hit, W, b, q, bias, out, l_buf, m_buf, gout):
        # grad_W / grad_b 核内原子归约, 不物化 gv_buf[N,K,C] 与 xg[N,K,Cin] → 反向低显存。
        N_out, K = nbr.shape
        Cin, Cout = feats.shape[1], W.shape[1]
        BN, BC, CIN = ctx.atomic_bn, ctx.BC, ctx.CIN
        cd = ctx.compute_dtype
        gl_buf = torch.empty(N_out, K, device=feats.device, dtype=ctx.feats_dtype)
        gq_buf = torch.empty(N_out, Cout, device=feats.device, dtype=ctx.feats_dtype)
        gfeats = torch.zeros(N_out, Cin, device=feats.device, dtype=ctx.feats_dtype)
        gb = torch.zeros(K, Cout, device=feats.device, dtype=torch.float32)
        gW = torch.zeros(K, Cout, Cin, device=feats.device, dtype=torch.float32)
        q_stride_n = 0 if ctx.q_shared else Cout
        grid = (triton.cdiv(N_out, BN),)
        _fused_bwd_atomic[grid](feats, nbr, hit, W, b, q, bias, out, m_buf, l_buf, gout,
                                gl_buf, gq_buf, gfeats, gb, gW,
                                N_out, K, Cin, Cout, q_stride_n, math.sqrt(Cout), ctx.eps,
                                BN=BN, BC=BC, CIN=CIN,
                                BF16=(cd == 'bf16'), TF32=(cd == 'tf32'), num_warps=8)
        gbias = gl_buf.sum(0)
        gq_out = (gq_buf.sum(0) if ctx.q_shared else gq_buf).to(q.dtype)
        return gfeats, None, None, gW.to(ctx.W_dtype), gb.to(b.dtype), gq_out, gbias, None, None, None, None, None, None


@triton.jit
def _fused_fwd_matrix(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr, Q_ptr, bias_ptr,
                      out_ptr, l_ptr, m_ptr,
                      N_out, K, Cin, Cout, sqrt_c, eps,
                      BN: tl.constexpr, BC: tl.constexpr, CIN: tl.constexpr, CD: tl.constexpr,
                      BF16: tl.constexpr, TF32: tl.constexpr):
    # 逐通道打分: logits[i,k,c] = <Q[c,:], key_ik>/sqrt(C)+bias[k], 沿 K 做 per-channel online-softmax。
    # Qᵀ 收缩维分块(CD)重算 key_d, 避免 [BC,BC] 大块超 SMEM。
    pid = tl.program_id(0)
    n = pid * BN + tl.arange(0, BN)
    nm = n < N_out
    c = tl.arange(0, BC)
    cm = c < Cout
    m_i = tl.full([BN, BC], _NEG, dtype=tl.float32)
    l_i = tl.zeros([BN, BC], dtype=tl.float32)
    acc = tl.zeros([BN, BC], dtype=tl.float32)
    for k in range(K):
        idx = tl.load(nbr_ptr + n * K + k, mask=nm, other=0)
        hk = tl.load(hit_ptr + n * K + k, mask=nm, other=0)
        vk = tl.zeros([BN, BC], dtype=tl.float32)
        for cin0 in range(0, Cin, CIN):
            ci = cin0 + tl.arange(0, CIN)
            cim = ci < Cin
            xk = tl.load(feats_ptr + idx[:, None] * Cin + ci[None, :],
                         mask=nm[:, None] & cim[None, :] & (hk > 0)[:, None], other=0.0)
            Wk = tl.load(W_ptr + k * Cout * Cin + c[:, None] * Cin + ci[None, :],
                         mask=cm[:, None] & cim[None, :], other=0.0)
            if BF16:
                vk += tl.dot(xk.to(tl.bfloat16), tl.trans(Wk.to(tl.bfloat16)))
            elif TF32:
                vk += tl.dot(xk, tl.trans(Wk), input_precision='tf32')
            else:
                vk += tl.dot(xk, tl.trans(Wk), input_precision='ieee')
        bk = tl.load(b_ptr + k * Cout + c, mask=cm, other=0.0)
        vk = vk + bk[None, :]
        vk = tl.where((hk > 0)[:, None] & nm[:, None] & cm[None, :], vk, 0.0)
        mean = tl.sum(vk, axis=1) / Cout
        diff = vk - mean[:, None]
        var = tl.sum(diff * diff, axis=1) / Cout
        rstd = 1.0 / tl.sqrt(var + eps)
        logits = tl.zeros([BN, BC], dtype=tl.float32)
        for d0 in range(0, Cout, CD):
            dd = d0 + tl.arange(0, CD)
            ddm = dd < Cout
            vkd = tl.zeros([BN, CD], dtype=tl.float32)
            for cin0 in range(0, Cin, CIN):
                ci = cin0 + tl.arange(0, CIN)
                cim = ci < Cin
                xk = tl.load(feats_ptr + idx[:, None] * Cin + ci[None, :],
                             mask=nm[:, None] & cim[None, :] & (hk > 0)[:, None], other=0.0)
                Wkd = tl.load(W_ptr + k * Cout * Cin + dd[:, None] * Cin + ci[None, :],
                              mask=ddm[:, None] & cim[None, :], other=0.0)
                if BF16:
                    vkd += tl.dot(xk.to(tl.bfloat16), tl.trans(Wkd.to(tl.bfloat16)))
                elif TF32:
                    vkd += tl.dot(xk, tl.trans(Wkd), input_precision='tf32')
                else:
                    vkd += tl.dot(xk, tl.trans(Wkd), input_precision='ieee')
            bkd = tl.load(b_ptr + k * Cout + dd, mask=ddm, other=0.0)
            vkd = vkd + bkd[None, :]
            vkd = tl.where((hk > 0)[:, None] & nm[:, None] & ddm[None, :], vkd, 0.0)
            keyd = (vkd - mean[:, None]) * rstd[:, None]
            Qd = tl.load(Q_ptr + c[:, None] * Cout + dd[None, :], mask=cm[:, None] & ddm[None, :], other=0.0)
            if BF16:
                logits += tl.dot(keyd.to(tl.bfloat16), tl.trans(Qd.to(tl.bfloat16)))
            elif TF32:
                logits += tl.dot(keyd, tl.trans(Qd), input_precision='tf32')
            else:
                logits += tl.dot(keyd, tl.trans(Qd), input_precision='ieee')
        logits = logits / sqrt_c + tl.load(bias_ptr + k)
        logits = tl.where((hk > 0)[:, None] & nm[:, None] & cm[None, :], logits, _NEG)
        m_new = tl.maximum(m_i, logits)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(logits - m_new)
        l_i = l_i * alpha + p
        acc = acc * alpha + p * vk
        m_i = m_new
    out = acc / tl.where(l_i > 0, l_i, 1.0)
    out = tl.where(nm[:, None] & cm[None, :], out, 0.0)
    tl.store(out_ptr + n[:, None] * Cout + c[None, :], out, mask=nm[:, None] & cm[None, :])
    tl.store(l_ptr + n[:, None] * Cout + c[None, :], l_i, mask=nm[:, None] & cm[None, :])
    tl.store(m_ptr + n[:, None] * Cout + c[None, :], m_i, mask=nm[:, None] & cm[None, :])


class FusedAttnConvMatrix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feats, nbr, hit, W, b, Q, bias, eps, compute_dtype):
        N_out, K = nbr.shape
        Cin, Cout = feats.shape[1], W.shape[1]
        BN, BC, CIN = 16, _next_pow2(Cout), min(64, _next_pow2(Cin))
        CD = min(64, _next_pow2(Cout))
        out = torch.empty(N_out, Cout, device=feats.device, dtype=feats.dtype)
        l_buf = torch.empty(N_out, Cout, device=feats.device, dtype=torch.float32)
        m_buf = torch.empty(N_out, Cout, device=feats.device, dtype=torch.float32)
        grid = (triton.cdiv(N_out, BN),)
        _fused_fwd_matrix[grid](feats, nbr, hit, W, b, Q, bias, out, l_buf, m_buf,
                                N_out, K, Cin, Cout, math.sqrt(Cout), eps,
                                BN=BN, BC=BC, CIN=CIN, CD=CD,
                                BF16=(compute_dtype == 'bf16'), TF32=(compute_dtype == 'tf32'),
                                num_warps=8)
        ctx.save_for_backward(feats, nbr, hit, W, b, Q, bias)
        ctx.eps, ctx.compute_dtype = eps, compute_dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        # matrix 逐通道 [N,K,C] 权重反向天然重, 用 torch 重算(与 torch 尾部同量级)。
        feats, nbr, hit, W, b, Q, bias = ctx.saved_tensors
        N_out, K = nbr.shape
        Cin, Cout = feats.shape[1], W.shape[1]
        cd = ctx.compute_dtype
        sqrt_c = math.sqrt(Cout)
        gout = grad_out.contiguous()
        hitf = hit.to(feats.dtype).unsqueeze(-1)
        has_hit = hit.sum(1, keepdim=True) > 0
        xg = torch.index_select(feats, 0, nbr.reshape(-1)).view(N_out, K, Cin)
        if cd == 'bf16':
            xg16, W16 = xg.to(torch.bfloat16), W.to(torch.bfloat16)
            values = (torch.einsum('nkc,kdc->nkd', xg16, W16) + b).to(feats.dtype)
        else:
            values = torch.einsum('nkc,kdc->nkd', xg, W) + b
        values = values * hitf
        mean = values.mean(-1, keepdim=True)
        diff = values - mean
        var = (diff * diff).mean(-1, keepdim=True)
        rstd = torch.rsqrt(var + ctx.eps)
        key = diff * rstd
        logits = torch.einsum('nkd,cd->nkc', key, Q) / sqrt_c + bias[None, :, None]
        logits = logits.masked_fill(((~hit.bool()) & has_hit).unsqueeze(-1), float('-inf'))
        w = torch.softmax(logits, dim=1)
        gv = gout[:, None, :] * w
        gw = gout[:, None, :] * values
        gl = w * (gw - (w * gw).sum(1, keepdim=True))
        gkey = torch.einsum('nkc,cd->nkd', gl, Q) / sqrt_c
        m1 = gkey.mean(-1, keepdim=True)
        m2 = (gkey * key).mean(-1, keepdim=True)
        gv = (gv + rstd * (gkey - m1 - key * m2)) * hitf
        if cd == 'bf16':
            gv16, gl16, key16 = gv.to(torch.bfloat16), gl.to(torch.bfloat16), key.to(torch.bfloat16)
            gQ = (torch.einsum('nkc,nkd->cd', gl16, key16) / sqrt_c).to(feats.dtype)
            gW = torch.einsum('nkd,nkc->kdc', gv16, xg16).to(feats.dtype)
            gxg = torch.einsum('nkd,kdc->nkc', gv16, W16).to(feats.dtype)
        else:
            gQ = torch.einsum('nkc,nkd->cd', gl, key) / sqrt_c
            gW = torch.einsum('nkd,nkc->kdc', gv, xg)
            gxg = torch.einsum('nkd,kdc->nkc', gv, W)
        gfeats = torch.zeros_like(feats).index_add_(0, nbr.reshape(-1), gxg.reshape(-1, Cin))
        gb = gv.sum(0)
        gbias = gl.sum((0, 2))
        return gfeats, None, None, gW, gb, gQ, gbias, None, None


class SPFusedAttnConv3d(SPAttnConv3d):
    """全融合版 (继承 SPAttnConv3d 的参数/缓存, 仅替换 forward 为单 kernel)。

    use_fused_bwd=True 走 flash 式融合反向 (逐 tap 重算); False 回退 torch 重算反向 (对照)。
    grad_w_mode='gemm': grad_W 走 batched GEMM 归约 (物化 gv_buf+xg, 耗时低但显存高);
    grad_w_mode='atomic': grad_W 核内原子归约 (不物化 gv_buf/xg, 反向显存大幅下降)。
    """

    def __init__(self, *args, use_fused_bwd: bool = True, grad_w_mode: str = 'gemm',
                 atomic_bn: int = 32, **kwargs):
        super().__init__(*args, **kwargs)
        if grad_w_mode not in ('gemm', 'atomic'):
            raise ValueError(f"grad_w_mode must be 'gemm'/'atomic', got {grad_w_mode}")
        self.use_fused_bwd = bool(use_fused_bwd)
        self.grad_w_mode = grad_w_mode
        self.atomic_bn = int(atomic_bn)

    def forward(self, x: SparseTensor) -> SparseTensor:
        cache = self._get_cache(x)
        C = self.out_channels
        W = torch.stack([l.weight for l in self.offset_linears], 0)
        b = torch.stack([l.bias for l in self.offset_linears], 0)
        hit = cache['hit'].to(torch.int32)
        if self.query_mode == 'matrix':
            if not self.use_fused_bwd:
                return SPAttnConv3d.forward(self, x)   # matrix 回退 torch 尾部
            out = FusedAttnConvMatrix.apply(x.feats, cache['nbr_idx'], hit, W, b,
                                            self.query.weight, self.offset_bias, 1e-6, self.compute_dtype)
            return SparseTensor(out, cache['out_coords'], torch.Size([x.shape[0], C]), x.layout)
        if self.query_mode == 'mean':
            q = self._mean_query(x, cache)
            q_shared = False
        else:
            q = self.query.weight.reshape(-1)
            q_shared = True
        out = FusedAttnConv.apply(x.feats, cache['nbr_idx'], hit,
                                  W, b, q, self.offset_bias, q_shared, 1e-6,
                                  self.compute_dtype, self.use_fused_bwd, self.grad_w_mode, self.atomic_bn)
        return SparseTensor(out, cache['out_coords'], torch.Size([x.shape[0], C]), x.layout)