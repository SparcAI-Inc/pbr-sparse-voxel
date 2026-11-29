"""高通道 (C>256) 全融合注意力卷积: 通道分块流式, 不物化 values[N,K,C]。

低通道融合核 (sp_attn_conv_fused) 的 BC=next_pow2(C) 整通道驻留 SMEM, C>256 超硬件上限。
这里把输出通道切成 BC≤256 的 tile, 每行块 (BN 行) 分遍处理:
  fwd pass1: 逐 tap 流式累加 sum/sumsq/q·v → LN 统计量 + logits (存 [N,K]) + online-softmax m/l;
  fwd pass2: 由 m/l 恢复 w, 重算 value tile, out += w·v, 逐 tile 写出。
  bwd phase1: 流式 gout·out 得 D; 逐 tap 重算 v 得 gw=Σ gout·v 与 LN 统计 → gl=w·(gw-D) (存 [N,K]);
  bwd phase2: 逐 tap 流式累加 gv 组装所需标量 (m1/m2 的代数分量) 与 gq;
  bwd phase3: 重算 value tile, 组装 gv, 原子 scatter grad_feats / grad_W / grad_b。
value GEMM 共重算 5 遍 (fwd 2 + bwd 3), 但全程张量核 + 不物化 [N,K,C],
显存只剩 out[N,C] + 统计量 [N,K], 与低通道融合核同量级。

语义与 SPAttnConv3d 的 vector/mean 完全一致 (LN eps=1e-6, logits/√C, 缺失 tap 权重 0)。
gv 组装用代数式避免物化 key: key=rstd·(v-mean), gkey=gl·q/√C, 则
  m1 = mean_c(gkey) = gl·Σq/(C·√C),
  m2 = mean_c(gkey·key) = rstd·Σ gl·q·(v-mean)/(C·√C)  (中心化一次累加),
  gv_c = w·gout_c + rstd·gl·q_c/√C - rstd·m1 - rstd²·(v_c-mean)·m2,
  gq = Σ_k gl·key/√C (逐 tap 逐通道 tile 累加)。
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from triton._C.libtriton import passes as _tt_passes

from .sp_attn_conv import SPAttnConv3d
from ..basic import SparseTensor

_NEG = tl.constexpr(-1.0e30)


@contextmanager
def _skip_thread_locality_pass():
    """Triton 3.3 的 OptimizeThreadLocality pass 在 _hc_bwd 上触发
    PassManager::run failed (跨阶段归约与 dot/trans 的布局交互 bug)。
    该 pass 纯性能优化 (归约的 shared-memory 局部性), 跳过不影响正确性。
    仅在 highc 核 launch (含首次 JIT 编译) 期间生效, 不波及其他核。"""
    orig = _tt_passes.ttgpuir.add_optimize_thread_locality
    _tt_passes.ttgpuir.add_optimize_thread_locality = lambda pm: None
    try:
        yield
    finally:
        _tt_passes.ttgpuir.add_optimize_thread_locality = orig


@triton.jit
def _hc_value_tile(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr,
                   idx, hk, nm, n, k, c0, Cin, Cout,
                   BN: tl.constexpr, BC: tl.constexpr, CIN: tl.constexpr,
                   BF16: tl.constexpr, TF32: tl.constexpr):
    # 重算 value tile v[n, c0:c0+BC] = W_k[c] · x[nbr] + b_k[c], 缺失 tap/pad 通道置 0
    c = c0 + tl.arange(0, BC)
    cm = c < Cout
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
    return vk


@triton.jit
def _hc_fwd(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr, q_ptr, bias_ptr,
            out_ptr, logits_ptr, l_ptr, m_ptr,
            N_out, K, Cin, Cout, q_stride_n, sqrt_c, eps,
            BN: tl.constexpr, BC: tl.constexpr, CIN: tl.constexpr,
            BF16: tl.constexpr, TF32: tl.constexpr):
    pid = tl.program_id(0)
    n = pid * BN + tl.arange(0, BN)
    nm = n < N_out
    # pass1: 逐 tap 流式统计 → logits → online-softmax m/l
    m_i = tl.full([BN], _NEG, dtype=tl.float32)
    l_i = tl.zeros([BN], dtype=tl.float32)
    for k in range(K):
        idx = tl.load(nbr_ptr + n * K + k, mask=nm, other=0)
        hk = tl.load(hit_ptr + n * K + k, mask=nm, other=0)
        s1 = tl.zeros([BN], dtype=tl.float32)
        s2 = tl.zeros([BN], dtype=tl.float32)
        sq = tl.zeros([BN], dtype=tl.float32)
        qsum = tl.zeros([BN], dtype=tl.float32)
        for c0 in range(0, Cout, BC):
            vk = _hc_value_tile(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr,
                                idx, hk, nm, n, k, c0, Cin, Cout, BN, BC, CIN, BF16, TF32)
            s1 += tl.sum(vk, axis=1)
            s2 += tl.sum(vk * vk, axis=1)
            c = c0 + tl.arange(0, BC)
            cm = c < Cout
            qc = tl.load(q_ptr + n[:, None] * q_stride_n + c[None, :],
                         mask=nm[:, None] & cm[None, :], other=0.0)
            sq += tl.sum(vk * qc, axis=1)
            qsum += tl.sum(qc, axis=1)
        mean = s1 / Cout
        var = s2 / Cout - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        logits = (sq - mean * qsum) * rstd / sqrt_c + tl.load(bias_ptr + k)
        logits = tl.where((hk > 0) & nm, logits, _NEG)
        tl.store(logits_ptr + n * K + k, logits, mask=nm)
        m_new = tl.maximum(m_i, logits)
        l_i = l_i * tl.exp(m_i - m_new) + tl.exp(logits - m_new)
        m_i = m_new
    tl.store(l_ptr + n, l_i, mask=nm)
    tl.store(m_ptr + n, m_i, mask=nm)
    # pass2: w = exp(logits-m)/l, 重算 value tile, out = Σ_k w_k·v_k
    # 无命中行: 全 logits=_NEG → m_i=_NEG, l_i=K, w=1/K, 须显式置 0
    has_hit = m_i > _NEG * 0.5
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    for c0 in range(0, Cout, BC):
        c = c0 + tl.arange(0, BC)
        cm = c < Cout
        acc = tl.zeros([BN, BC], dtype=tl.float32)
        for k in range(K):
            idx = tl.load(nbr_ptr + n * K + k, mask=nm, other=0)
            hk = tl.load(hit_ptr + n * K + k, mask=nm, other=0)
            lk = tl.load(logits_ptr + n * K + k, mask=nm, other=_NEG)
            wk = tl.exp(lk - m_i) / l_safe
            vk = _hc_value_tile(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr,
                                idx, hk, nm, n, k, c0, Cin, Cout, BN, BC, CIN, BF16, TF32)
            acc += wk[:, None] * vk
        acc = tl.where(has_hit[:, None], acc, 0.0)
        tl.store(out_ptr + n[:, None] * Cout + c[None, :], acc, mask=nm[:, None] & cm[None, :])


@triton.jit
def _hc_bwd(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr, q_ptr, bias_ptr,
            out_ptr, gout_ptr, logits_ptr, l_ptr, m_ptr,
            gq_ptr, gfeats_ptr, gb_ptr, gW_ptr, gl_ptr,
            N_out, K, Cin, Cout, q_stride_n, sqrt_c, eps,
            BN: tl.constexpr, BC: tl.constexpr, CIN: tl.constexpr,
            BF16: tl.constexpr, TF32: tl.constexpr):
    pid = tl.program_id(0)
    n = pid * BN + tl.arange(0, BN)
    nm = n < N_out
    l_i = tl.load(l_ptr + n, mask=nm, other=1.0)
    m_i = tl.load(m_ptr + n, mask=nm, other=0.0)
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    # phase1: D = Σ_c gout·out (流式); 逐 tap gw = Σ_c gout·v → gl = w·(gw-D)
    D = tl.zeros([BN], dtype=tl.float32)
    for c0 in range(0, Cout, BC):
        c = c0 + tl.arange(0, BC)
        cm = c < Cout
        go = tl.load(gout_ptr + n[:, None] * Cout + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0)
        ov = tl.load(out_ptr + n[:, None] * Cout + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0)
        D += tl.sum(go * ov, axis=1)
    for k in range(K):
        idx = tl.load(nbr_ptr + n * K + k, mask=nm, other=0)
        hk = tl.load(hit_ptr + n * K + k, mask=nm, other=0)
        lk = tl.load(logits_ptr + n * K + k, mask=nm, other=_NEG)
        w = tl.exp(lk - m_i) / l_safe
        gw = tl.zeros([BN], dtype=tl.float32)
        s1 = tl.zeros([BN], dtype=tl.float32)
        s2 = tl.zeros([BN], dtype=tl.float32)
        for c0 in range(0, Cout, BC):
            vk = _hc_value_tile(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr,
                                idx, hk, nm, n, k, c0, Cin, Cout, BN, BC, CIN, BF16, TF32)
            c = c0 + tl.arange(0, BC)
            cm = c < Cout
            go = tl.load(gout_ptr + n[:, None] * Cout + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0)
            gw += tl.sum(go * vk, axis=1)
            s1 += tl.sum(vk, axis=1)
            s2 += tl.sum(vk * vk, axis=1)
        gl = w * (gw - D)
        gl = tl.where((hk > 0) & nm, gl, 0.0)
        tl.store(gl_ptr + n * K + k, gl, mask=nm)
        mean = s1 / Cout
        var = s2 / Cout - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        # phase2: 流式累加 gv 组装标量与 gq (代数式, 不物化 key)
        # m2 = mean(gkey·key) 对 (v-mean) 是一次的: rstd·Σgl·q·(v-mean)/(C·√C),
        # 中心化累加避免展开式 S1-mean·qsum 的大数相消。
        S1c = tl.zeros([BN], dtype=tl.float32)
        qsum = tl.zeros([BN], dtype=tl.float32)
        for c0 in range(0, Cout, BC):
            vk = _hc_value_tile(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr,
                                idx, hk, nm, n, k, c0, Cin, Cout, BN, BC, CIN, BF16, TF32)
            c = c0 + tl.arange(0, BC)
            cm = c < Cout
            qc = tl.load(q_ptr + n[:, None] * q_stride_n + c[None, :],
                         mask=nm[:, None] & cm[None, :], other=0.0)
            dv = vk - mean[:, None]
            S1c += tl.sum(gl[:, None] * qc * dv, axis=1)
            qsum += tl.sum(qc, axis=1)
            gq_tile = gl[:, None] * dv * rstd[:, None] / sqrt_c
            tl.atomic_add(gq_ptr + n[:, None] * Cout + c[None, :], gq_tile,
                          mask=nm[:, None] & cm[None, :])
        # m1 = mean_c(gkey), m2 = mean_c(gkey·key), gkey = gl·q/√C, key = rstd·(v-mean)
        m1 = gl * qsum / (Cout * sqrt_c)
        m2 = rstd * S1c / (Cout * sqrt_c)
        # phase3: 组装 gv 并 scatter
        for c0 in range(0, Cout, BC):
            vk = _hc_value_tile(feats_ptr, nbr_ptr, hit_ptr, W_ptr, b_ptr,
                                idx, hk, nm, n, k, c0, Cin, Cout, BN, BC, CIN, BF16, TF32)
            c = c0 + tl.arange(0, BC)
            cm = c < Cout
            qc = tl.load(q_ptr + n[:, None] * q_stride_n + c[None, :],
                         mask=nm[:, None] & cm[None, :], other=0.0)
            go = tl.load(gout_ptr + n[:, None] * Cout + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0)
            gv = w[:, None] * go + rstd[:, None] * gl[:, None] * qc / sqrt_c \
                - rstd[:, None] * m1[:, None] - (rstd * rstd)[:, None] * (vk - mean[:, None]) * m2[:, None]
            gv = tl.where((hk > 0)[:, None] & nm[:, None] & cm[None, :], gv, 0.0)
            gb_part = tl.sum(gv, axis=0)
            tl.atomic_add(gb_ptr + k * Cout + c, gb_part, mask=cm)
            gvt = tl.trans(gv)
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


class FusedAttnConvHighC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feats, nbr, hit, W, b, q, bias, q_shared, eps, compute_dtype):
        N_out, K = nbr.shape
        Cin, Cout = feats.shape[1], W.shape[1]
        BN, BC, CIN = 32, 256, min(64, 1 << (int(Cin) - 1).bit_length())
        # bf16 计算时保存 bf16 副本 (核内 dot 本就 cast bf16, 数值一致), 保存/读带宽减半
        bf16_save = (compute_dtype == 'bf16')
        feats_s = feats.to(torch.bfloat16) if bf16_save else feats
        W_s = W.to(torch.bfloat16) if bf16_save else W
        out = torch.empty(N_out, Cout, device=feats.device, dtype=feats.dtype)
        logits_buf = torch.empty(N_out, K, device=feats.device, dtype=torch.float32)
        l_buf = torch.empty(N_out, device=feats.device, dtype=torch.float32)
        m_buf = torch.empty(N_out, device=feats.device, dtype=torch.float32)
        q_stride_n = 0 if q_shared else Cout
        grid = (triton.cdiv(N_out, BN),)
        with _skip_thread_locality_pass():
            _hc_fwd[grid](feats_s, nbr, hit, W_s, b, q, bias, out, logits_buf, l_buf, m_buf,
                          N_out, K, Cin, Cout, q_stride_n, math.sqrt(Cout), eps,
                          BN=BN, BC=BC, CIN=CIN,
                          BF16=(compute_dtype == 'bf16'), TF32=(compute_dtype == 'tf32'),
                          num_warps=8)
        ctx.save_for_backward(feats_s, nbr, hit, W_s, b, q, bias, out, logits_buf, l_buf, m_buf)
        ctx.feats_dtype = feats.dtype
        ctx.W_dtype = W.dtype
        ctx.q_shared = q_shared
        ctx.eps = eps
        ctx.compute_dtype = compute_dtype
        ctx.BN, ctx.BC, ctx.CIN = BN, BC, CIN
        return out

    @staticmethod
    def backward(ctx, grad_out):
        feats, nbr, hit, W, b, q, bias, out, logits_buf, l_buf, m_buf = ctx.saved_tensors
        N_out, K = nbr.shape
        Cin, Cout = feats.shape[1], W.shape[1]
        BN, BC, CIN = ctx.BN, ctx.BC, ctx.CIN
        cd = ctx.compute_dtype
        gout = grad_out.contiguous()
        gl_buf = torch.empty(N_out, K, device=feats.device, dtype=torch.float32)
        gq = torch.zeros(N_out, Cout, device=feats.device, dtype=torch.float32)
        gfeats = torch.zeros(N_out, Cin, device=feats.device, dtype=ctx.feats_dtype)
        gb = torch.zeros(K, Cout, device=feats.device, dtype=torch.float32)
        gW = torch.zeros(K, Cout, Cin, device=feats.device, dtype=torch.float32)
        q_stride_n = 0 if ctx.q_shared else Cout
        grid = (triton.cdiv(N_out, BN),)
        with _skip_thread_locality_pass():
            _hc_bwd[grid](feats, nbr, hit, W, b, q, bias, out, gout, logits_buf, l_buf, m_buf,
                          gq, gfeats, gb, gW, gl_buf,
                          N_out, K, Cin, Cout, q_stride_n, math.sqrt(Cout), ctx.eps,
                          BN=BN, BC=BC, CIN=CIN,
                          BF16=(cd == 'bf16'), TF32=(cd == 'tf32'), num_warps=8)
        gbias = gl_buf.sum(0)
        gq_out = (gq.sum(0) if ctx.q_shared else gq).to(q.dtype)
        return gfeats, None, None, gW.to(ctx.W_dtype), gb.to(b.dtype), gq_out, gbias, None, None, None


class SPFusedAttnConv3dHighC(SPAttnConv3d):
    """高通道全融合版 (继承 SPAttnConv3d 参数/缓存, 通道分块流式 forward)。

    仅支持 vector/mean (matrix 逐通道打分仍走 SPAttnConv3d 分块路径)。
    反向 grad_W/grad_b/grad_feats 核内原子归约, 不物化 [N,K,C]。
    """

    def forward(self, x: SparseTensor) -> SparseTensor:
        cache = self._get_cache(x)
        C = self.out_channels
        W = torch.stack([l.weight for l in self.offset_linears], 0)
        b = torch.stack([l.bias for l in self.offset_linears], 0)
        hit = cache['hit'].to(torch.int32)
        if self.query_mode == 'mean':
            q = self._mean_query(x, cache)
            q_shared = False
        else:
            q = self.query.weight.reshape(-1)
            q_shared = True
        out = FusedAttnConvHighC.apply(x.feats, cache['nbr_idx'], hit,
                                       W, b, q, self.offset_bias, q_shared, 1e-6,
                                       self.compute_dtype)
        return SparseTensor(out, cache['out_coords'], torch.Size([x.shape[0], C]), x.layout)