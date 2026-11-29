"""chunk 路径的 gather-GEMM 融合核 (优化2)。

  gather_gemm: values[n,k,:] = feats[nbr[n,k]] @ W[k].T
               核内按 nbr gather feats 行 + tl.dot, 不物化 xg[N,K,Cin],
               比 index_select+einsum 快 ~2x (BN=64 实测) 且省一份 xg 瞬态显存。
反向的 scatter (gfeats/gW) 曾尝试核内原子融合, 实测比 einsum+index_add 慢 ~4x
(逐体素 fp32 原子读改写流量太大), 故反向仍走 einsum+index_add 路径。
语义与 einsum 版一致 (bf16 张量核 / fp32 ieee), 仅归约顺序不同。
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_gemm(feats_ptr, nbr_ptr, W_ptr, out_ptr,
                 N, K, Cin, Cout,
                 BN: tl.constexpr, BC: tl.constexpr, CIN: tl.constexpr,
                 BF16: tl.constexpr):
    pid_n = tl.program_id(0)
    k = tl.program_id(1)
    n = pid_n * BN + tl.arange(0, BN)
    nm = n < N
    idx = tl.load(nbr_ptr + n * K + k, mask=nm, other=0)
    for c0 in range(0, Cout, BC):
        c = c0 + tl.arange(0, BC)
        cm = c < Cout
        acc = tl.zeros([BN, BC], dtype=tl.float32)
        for cin0 in range(0, Cin, CIN):
            ci = cin0 + tl.arange(0, CIN)
            cim = ci < Cin
            xk = tl.load(feats_ptr + idx[:, None] * Cin + ci[None, :],
                         mask=nm[:, None] & cim[None, :], other=0.0)
            Wk = tl.load(W_ptr + k * Cout * Cin + c[:, None] * Cin + ci[None, :],
                         mask=cm[:, None] & cim[None, :], other=0.0)
            if BF16:
                acc += tl.dot(xk.to(tl.bfloat16), tl.trans(Wk.to(tl.bfloat16)))
            else:
                acc += tl.dot(xk, tl.trans(Wk), input_precision='ieee')
        tl.store(out_ptr + (n[:, None] * K + k) * Cout + c[None, :], acc,
                 mask=nm[:, None] & cm[None, :])


def gather_gemm(feats, nbr, W, bf16, BN=64, CIN=64, num_warps=4):
    """values[N,K,Cout] contiguous, 不物化 xg。bf16=True 走张量核 (输出 bf16)。

    nbr 缺失 tap 应为 0 (safe 索引), 对应 value 由下游 hit mask 置零。
    """
    N, K = nbr.shape
    Cin, Cout = feats.shape[1], W.shape[1]
    BC = 256
    CIN = min(CIN, triton.next_power_of_2(Cin))
    dt = torch.bfloat16 if bf16 else torch.float32
    out = torch.empty(N, K, Cout, device=feats.device, dtype=dt)
    grid = (triton.cdiv(N, BN), K)
    _gather_gemm[grid](feats, nbr, W, out, N, K, Cin, Cout,
                       BN=BN, BC=BC, CIN=CIN, BF16=bf16, num_warps=num_warps)
    return out