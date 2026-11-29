"""高通道 (C>256) 流式注意力尾部: LN + 打分 + softmax + 加权聚合融合, 通道分块流式。

与 sp_attn_conv_triton.fused_attn_pool 同语义, 但后者 BC=next_pow2(C) 整通道驻留
SMEM, C>256 超硬件上限。这里把通道切成 BC≤256 的 tile 流式处理, 输入是已物化的
values[N,K,C] (chunk 路径一次 einsum 算好), 核内只做归约/逐元素运算, 不重算 value
GEMM —— 兼得 chunk 路径的 GEMM 效率与融合尾部的访存节省 (消掉 torch 尾部的
key[N,K,C] 物化 / LN / mul / softmax 多 kernel 开销)。

前向: pass1 逐 tap 流式统计 → logits + online-softmax m/l (存 [N,K]/[N]);
      pass2 由 m/l 恢复 w, out = Σ_k w_k·v_k。
反向: 从 feats/nbr/W/b 重算 values (不保存 [N,K,C], 避免跨层累积显存翻倍);
      phase1 D=Σ gout·out, 逐 tap gw=Σ gout·v 与 LN 统计 → gl=w·(gw-D);
      phase2 流式组装 gv (代数式避免物化 key) 写 gvalues, 原子归约 gq/gbias。
      gvalues 经 einsum 反向传回 feats/W/b (与 chunk 前向同式, 数学等价)。
语义与 SPAttnConv3d vector/mean 一致 (LN eps=1e-6, logits/√C, 缺失 tap 权重 0,
无命中行输出 0)。gv 公式推导见 sp_attn_conv_fused_highc 模块注释。
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from triton._C.libtriton import passes as _tt_passes

try:
    from .sp_attn_gather_scatter import gather_gemm
    _HAS_GATHER_GEMM = True
except Exception:
    _HAS_GATHER_GEMM = False

_NEG = tl.constexpr(-1.0e30)


@contextmanager
def _skip_thread_locality_pass():
    # 同 sp_attn_conv_fused_highc: 规避 Triton 3.3 OptimizeThreadLocality pass bug,
    # 纯性能 pass, 跳过不影响正确性; 仅在本核 launch 期间生效。
    orig = _tt_passes.ttgpuir.add_optimize_thread_locality
    _tt_passes.ttgpuir.add_optimize_thread_locality = lambda pm: None
    try:
        yield
    finally:
        _tt_passes.ttgpuir.add_optimize_thread_locality = orig


@triton.jit
def _pool_v_tile(values_ptr, b_ptr, n, k, c0, vs_n, vs_k, hk, nm, cm, C,
                 BN: tl.constexpr, BC: tl.constexpr, HAS_B: tl.constexpr):
    # 读 raw value tile 并核内加 bias / hit mask (免核外逐元素 mul/add)
    c = c0 + tl.arange(0, BC)
    v = tl.load(values_ptr + n[:, None] * vs_n + k * vs_k + c[None, :],
                mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
    if HAS_B:
        v += tl.load(b_ptr + k * C + c, mask=cm, other=0.0)
    return tl.where((hk > 0)[:, None], v, 0.0)


@triton.jit
def _pool_hc_fwd(values_ptr, b_ptr, hit_ptr, q_ptr, bias_ptr, out_ptr, logits_ptr, l_ptr, m_ptr,
                 N, K, C, vs_n, vs_k, q_stride_n, sqrt_c, eps,
                 BN: tl.constexpr, BC: tl.constexpr, HAS_B: tl.constexpr):
    pid = tl.program_id(0)
    n = pid * BN + tl.arange(0, BN)
    nm = n < N
    # pass1: 逐 tap 流式统计 → logits → online-softmax m/l
    m_i = tl.full([BN], _NEG, dtype=tl.float32)
    l_i = tl.zeros([BN], dtype=tl.float32)
    for k in range(K):
        hk = tl.load(hit_ptr + n * K + k, mask=nm, other=0)
        s1 = tl.zeros([BN], dtype=tl.float32)
        s2 = tl.zeros([BN], dtype=tl.float32)
        sq = tl.zeros([BN], dtype=tl.float32)
        qsum = tl.zeros([BN], dtype=tl.float32)
        for c0 in range(0, C, BC):
            c = c0 + tl.arange(0, BC)
            cm = c < C
            v = _pool_v_tile(values_ptr, b_ptr, n, k, c0, vs_n, vs_k, hk, nm, cm, C, BN, BC, HAS_B)
            s1 += tl.sum(v, axis=1)
            s2 += tl.sum(v * v, axis=1)
            qc = tl.load(q_ptr + n[:, None] * q_stride_n + c[None, :],
                         mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            sq += tl.sum(v * qc, axis=1)
            qsum += tl.sum(qc, axis=1)
        mean = s1 / C
        var = s2 / C - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        logits = (sq - mean * qsum) * rstd / sqrt_c + tl.load(bias_ptr + k)
        logits = tl.where((hk > 0) & nm, logits, _NEG)
        tl.store(logits_ptr + n * K + k, logits, mask=nm)
        m_new = tl.maximum(m_i, logits)
        l_i = l_i * tl.exp(m_i - m_new) + tl.exp(logits - m_new)
        m_i = m_new
    tl.store(l_ptr + n, l_i, mask=nm)
    tl.store(m_ptr + n, m_i, mask=nm)
    # pass2: w = exp(logits-m)/l, out = Σ_k w_k·v_k
    # 无命中行: 全 logits=_NEG → m_i=_NEG, l_i=K, w=1/K, 须显式置 0
    has_hit = m_i > _NEG * 0.5
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    for c0 in range(0, C, BC):
        c = c0 + tl.arange(0, BC)
        cm = c < C
        acc = tl.zeros([BN, BC], dtype=tl.float32)
        for k in range(K):
            hk = tl.load(hit_ptr + n * K + k, mask=nm, other=0)
            lk = tl.load(logits_ptr + n * K + k, mask=nm, other=_NEG)
            wk = tl.exp(lk - m_i) / l_safe
            v = _pool_v_tile(values_ptr, b_ptr, n, k, c0, vs_n, vs_k, hk, nm, cm, C, BN, BC, HAS_B)
            acc += wk[:, None] * v
        acc = tl.where(has_hit[:, None], acc, 0.0)
        tl.store(out_ptr + n[:, None] * C + c[None, :], acc, mask=nm[:, None] & cm[None, :])


@triton.jit
def _pool_hc_bwd(values_ptr, b_ptr, hit_ptr, q_ptr, out_ptr, gout_ptr, logits_ptr, l_ptr, m_ptr,
                 gvalues_ptr, gq_ptr, gb_ptr, gl_ptr,
                 N, K, C, vs_n, vs_k, q_stride_n, sqrt_c, eps,
                 BN: tl.constexpr, BC: tl.constexpr, HAS_B: tl.constexpr):
    pid = tl.program_id(0)
    n = pid * BN + tl.arange(0, BN)
    nm = n < N
    l_i = tl.load(l_ptr + n, mask=nm, other=1.0)
    m_i = tl.load(m_ptr + n, mask=nm, other=0.0)
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    # phase1: D = Σ_c gout·out; 逐 tap gw = Σ_c gout·v 与 LN 统计 → gl = w·(gw-D)
    D = tl.zeros([BN], dtype=tl.float32)
    for c0 in range(0, C, BC):
        c = c0 + tl.arange(0, BC)
        cm = c < C
        go = tl.load(gout_ptr + n[:, None] * C + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
        ov = tl.load(out_ptr + n[:, None] * C + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
        D += tl.sum(go * ov, axis=1)
    for k in range(K):
        hk = tl.load(hit_ptr + n * K + k, mask=nm, other=0)
        lk = tl.load(logits_ptr + n * K + k, mask=nm, other=_NEG)
        w = tl.exp(lk - m_i) / l_safe
        gw = tl.zeros([BN], dtype=tl.float32)
        s1 = tl.zeros([BN], dtype=tl.float32)
        s2 = tl.zeros([BN], dtype=tl.float32)
        for c0 in range(0, C, BC):
            c = c0 + tl.arange(0, BC)
            cm = c < C
            v = _pool_v_tile(values_ptr, b_ptr, n, k, c0, vs_n, vs_k, hk, nm, cm, C, BN, BC, HAS_B)
            go = tl.load(gout_ptr + n[:, None] * C + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            gw += tl.sum(go * v, axis=1)
            s1 += tl.sum(v, axis=1)
            s2 += tl.sum(v * v, axis=1)
        gl = w * (gw - D)
        gl = tl.where((hk > 0) & nm, gl, 0.0)
        tl.store(gl_ptr + n * K + k, gl, mask=nm)
        mean = s1 / C
        var = s2 / C - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        # phase2: 流式组装 gv (m1/m2 代数式, 中心化一次累加, 不物化 key)
        S1c = tl.zeros([BN], dtype=tl.float32)
        qsum = tl.zeros([BN], dtype=tl.float32)
        for c0 in range(0, C, BC):
            c = c0 + tl.arange(0, BC)
            cm = c < C
            v = _pool_v_tile(values_ptr, b_ptr, n, k, c0, vs_n, vs_k, hk, nm, cm, C, BN, BC, HAS_B)
            qc = tl.load(q_ptr + n[:, None] * q_stride_n + c[None, :],
                         mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            dv = v - mean[:, None]
            S1c += tl.sum(gl[:, None] * qc * dv, axis=1)
            qsum += tl.sum(qc, axis=1)
        m1 = gl * qsum / (C * sqrt_c)
        m2 = rstd * S1c / (C * sqrt_c)
        for c0 in range(0, C, BC):
            c = c0 + tl.arange(0, BC)
            cm = c < C
            v = _pool_v_tile(values_ptr, b_ptr, n, k, c0, vs_n, vs_k, hk, nm, cm, C, BN, BC, HAS_B)
            qc = tl.load(q_ptr + n[:, None] * q_stride_n + c[None, :],
                         mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            go = tl.load(gout_ptr + n[:, None] * C + c[None, :], mask=nm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            gv = w[:, None] * go + rstd[:, None] * gl[:, None] * qc / sqrt_c \
                - rstd[:, None] * m1[:, None] - (rstd * rstd)[:, None] * (v - mean[:, None]) * m2[:, None]
            gv = tl.where((hk > 0)[:, None] & nm[:, None] & cm[None, :], gv, 0.0)
            tl.store(gvalues_ptr + n[:, None] * vs_n + k * vs_k + c[None, :], gv,
                     mask=nm[:, None] & cm[None, :])
            gb_part = tl.sum(gv, axis=0)
            tl.atomic_add(gb_ptr + k * C + c, gb_part, mask=cm)
            gq_tile = gl[:, None] * (v - mean[:, None]) * rstd[:, None] / sqrt_c
            tl.atomic_add(gq_ptr + n[:, None] * C + c[None, :], gq_tile,
                          mask=nm[:, None] & cm[None, :])


class FusedAttnPoolHighC(torch.autograd.Function):
    """raw values[N,K,C] (未加 bias/未 mask), hit[N,K], q, bias[K] -> out[N,C]。

    bias 加法与 hit mask 核内融合; 额外传入 feats/nbr/W/b 用于反向重算 values
    (前向不保存 [N,K,C])。
    """

    @staticmethod
    def forward(ctx, values, hit, q, bias, q_shared, eps, feats, nbr, W, b, compute_dtype):
        # einsum 输出可能非 contiguous (stride 转置), 核按 stride 索引, 免拷贝
        if values.stride(2) != 1:
            values = values.contiguous()
        N, K, C = values.shape
        BN, BC = 32, 256
        # out dtype 与旧路径 (values + b 后再聚合) 一致: bf16 values + fp32 bias → fp32,
        # 避免下游层 feats 变 bf16 触发低通道核 bf16 原子加不支持
        out_dtype = torch.promote_types(values.dtype, b.dtype) if b is not None else values.dtype
        out = torch.empty(N, C, device=values.device, dtype=out_dtype)
        logits_buf = torch.empty(N, K, device=values.device, dtype=torch.float32)
        l_buf = torch.empty(N, device=values.device, dtype=torch.float32)
        m_buf = torch.empty(N, device=values.device, dtype=torch.float32)
        q_stride_n = 0 if q_shared else C
        grid = (triton.cdiv(N, BN),)
        b_arg = b if b is not None else bias   # HAS_B=False 时不会被读
        with _skip_thread_locality_pass():
            _pool_hc_fwd[grid](values, b_arg, hit, q, bias, out, logits_buf, l_buf, m_buf,
                               N, K, C, values.stride(0), values.stride(1),
                               q_stride_n, math.sqrt(C), eps,
                               BN=BN, BC=BC, HAS_B=(b is not None), num_warps=8)
        ctx.save_for_backward(hit, q, bias, out, logits_buf, l_buf, m_buf, feats, nbr, W, b)
        ctx.q_shared = q_shared
        ctx.eps = eps
        ctx.compute_dtype = compute_dtype
        ctx.feats_dtype = feats.dtype
        ctx.W_dtype = W.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        hit, q, bias, out, logits_buf, l_buf, m_buf, feats, nbr, W, b = ctx.saved_tensors
        N, K = hit.shape
        C = W.shape[1]
        BN, BC = 32, 256
        # 重算 raw values (与 _chunk_forward 同式, bias/mask 核内): 不物化保存
        # backward 在 autocast 上下文外执行, bf16 时显式 autocast 使 einsum 走张量核,
        # 与训练时前向 (autocast bf16) 的 values 精度一致。
        hitb = hit.bool()
        safe = torch.where(hitb, nbr, torch.zeros_like(nbr))
        ac = (torch.autocast('cuda', dtype=torch.bfloat16)
              if ctx.compute_dtype == 'bf16' else torch.autocast('cuda', enabled=False))
        with ac:
            if _HAS_GATHER_GEMM and torch.is_autocast_enabled('cuda'):
                # gather-GEMM 重算 raw values, 不物化 xg 供 values 用 (gW 反向仍需 xg, 单独 gather)
                values = gather_gemm(feats, safe, W, True)
                xg = torch.index_select(feats, 0, safe.reshape(-1)).view(N, K, feats.shape[1])
            else:
                xg = torch.index_select(feats, 0, safe.reshape(-1)).view(N, K, feats.shape[1])
                values = torch.einsum('nkc,kdc->nkd', xg, W)
        if values.stride(2) != 1:
            values = values.contiguous()
        gout = grad_out.contiguous()
        gvalues = torch.empty_like(values)   # 同布局, 后续 einsum 反向任意 stride 均可
        gl_buf = torch.empty(N, K, device=values.device, dtype=values.dtype)
        gq = torch.zeros(N, C, device=values.device, dtype=torch.float32)
        gb = torch.zeros(K, C, device=values.device, dtype=torch.float32)
        q_stride_n = 0 if ctx.q_shared else C
        grid = (triton.cdiv(N, BN),)
        b_arg = b if b is not None else bias
        with _skip_thread_locality_pass():
            _pool_hc_bwd[grid](values, b_arg, hit, q, out, gout, logits_buf, l_buf, m_buf,
                               gvalues, gq, gb, gl_buf,
                               N, K, C, values.stride(0), values.stride(1),
                               q_stride_n, math.sqrt(C), ctx.eps,
                               BN=BN, BC=BC, HAS_B=(b is not None), num_warps=8)
        grad_bias = gl_buf.sum(0)
        grad_q = (gq.sum(0) if ctx.q_shared else gq).to(values.dtype)
        grad_b_lin = gb.to(b.dtype) if b is not None else None   # 核内 Σ_n gv 原子归约
        # gvalues → feats/W/b: einsum 反向 (gvalues 已含 hit mask, miss 处为 0)
        # 同样按 compute_dtype 走张量核; 结果转回输入 dtype 保证梯度累加一致
        with ac:
            gW = torch.einsum('nkd,nkc->kdc', gvalues, xg).to(ctx.W_dtype)
            gxg = torch.einsum('nkd,kdc->nkc', gvalues, W).to(ctx.feats_dtype)
        gfeats = feats.new_zeros(feats.shape[0], feats.shape[1], dtype=ctx.feats_dtype)
        gfeats.index_add_(0, safe.reshape(-1), gxg.reshape(-1, feats.shape[1]))
        # values 是 feats/W/b 的中间量, 梯度经 gfeats/gW/grad_b_lin 传回, 不重复返回 gvalues
        return None, None, grad_q, grad_bias, None, None, gfeats, None, gW, grad_b_lin, None


def fused_attn_pool_highc(values, hit, q, bias, q_shared, eps=1e-6,
                          feats=None, nbr=None, W=None, b=None, compute_dtype='fp32'):
    return FusedAttnPoolHighC.apply(values, hit, q, bias, q_shared, eps, feats, nbr, W, b, compute_dtype)