"""TapConv b/c 融合尾部核: mask + 逐通道 softmax + 加权和一遍完成 (不物化 w)。

替代 torch 的 masked_fill/where/softmax/mul/sum 多遍扫描 —— 拆账实测浅层
尾部占 fwd 72% (v[N,K,Cout] 数 GB, 每遍算子一次全量读写, 带宽主导)。

前向: 沿 K 在线 softmax (flash 式 rescale), out_c = Σ_k w_kc·v_kc 同遍累加。
反向: 闭式 gv_kc = gout_c·w_kc·(1 + v_kc − out_c), 核内两遍重算 m/l 与 w,
      不物化 w; v 由 checkpoint 块内 autograd 保存 (与 torch 路径同显存)。
缺失 tap (hit=0) 权重严格 0; 全缺失行 (cnt=0) 输出/梯度严格 0。
"""
from __future__ import annotations

import os
from collections import OrderedDict

import torch
import triton
import triton.language as tl

__all__ = ['tap_tail_fused', 'tap_gather']

# gather 反向的排序/分段缓存: 按 nbr_idx 对象复用 (同 cache 生命周期);
# LRU 限长 —— 训练每步布局不同, 无限缓存会随步数泄漏 (每条目数十 MB);
# 条目强引用切片防 data_ptr 复用错配, 逐出后由空间 cache 生命周期接管
_GATHER_BWD_CACHE = OrderedDict()
_GATHER_BWD_CACHE_MAX = 128


def _env_bool(name: str, default: str = '1') -> bool:
    return os.environ.get(name, default) not in ('0', 'false', 'False')


@triton.jit
def _tail_fwd(V, HIT, CNT, OUT, N, C,
              svn, svk, svc,
              K: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_n * BN + tl.arange(0, BN)
    cols = pid_c * BC + tl.arange(0, BC)
    rmask = rows < N
    cmask = cols < C
    cnt = tl.load(CNT + rows, mask=rmask, other=0)
    has = cnt > 0
    m = tl.full((BN, BC), float('-inf'), tl.float32)
    num = tl.zeros((BN, BC), tl.float32)
    den = tl.zeros((BN, BC), tl.float32)
    for k in tl.static_range(K):
        hit = tl.load(HIT + rows * K + k, mask=rmask, other=0) != 0
        v = tl.load(V + rows[:, None] * svn + k * svk + cols[None, :] * svc,
                    mask=rmask[:, None] & cmask[None, :], other=0.0)
        keep = hit[:, None] & has[:, None]
        v = tl.where(keep, v, float('-inf'))
        v = tl.where(has[:, None], v, 0.0)      # 全缺失行置 0 防 NaN
        m_new = tl.maximum(m, v)
        alpha = tl.where(m_new == float('-inf'), 1.0, tl.exp(m - m_new))
        p = tl.where(v == float('-inf'), 0.0, tl.exp(v - m_new))
        v_safe = tl.where(keep, v, 0.0)         # 防 0·(-inf)=NaN
        num = num * alpha + p * v_safe
        den = den * alpha + p
        m = m_new
    out = num / den
    tl.store(OUT + rows[:, None] * C + cols[None, :], out,
             mask=rmask[:, None] & cmask[None, :])


@triton.jit
def _tail_bwd(V, HIT, CNT, OUT, GOUT, GV, N, C,
              svn, svk, svc, sgn, sgk, sgc,
              K: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_n * BN + tl.arange(0, BN)
    cols = pid_c * BC + tl.arange(0, BC)
    rmask = rows < N
    cmask = cols < C
    cnt = tl.load(CNT + rows, mask=rmask, other=0)
    has = cnt > 0
    # pass 1: 重算 softmax 的 m 与 l
    m = tl.full((BN, BC), float('-inf'), tl.float32)
    den = tl.zeros((BN, BC), tl.float32)
    for k in tl.static_range(K):
        hit = tl.load(HIT + rows * K + k, mask=rmask, other=0) != 0
        v = tl.load(V + rows[:, None] * svn + k * svk + cols[None, :] * svc,
                    mask=rmask[:, None] & cmask[None, :], other=0.0)
        v = tl.where(hit[:, None] & has[:, None], v, float('-inf'))
        v = tl.where(has[:, None], v, 0.0)
        m_new = tl.maximum(m, v)
        alpha = tl.where(m_new == float('-inf'), 1.0, tl.exp(m - m_new))
        p = tl.where(v == float('-inf'), 0.0, tl.exp(v - m_new))
        den = den * alpha + p
        m = m_new
    gout = tl.load(GOUT + rows[:, None] * C + cols[None, :],
                   mask=rmask[:, None] & cmask[None, :], other=0.0)
    out = tl.load(OUT + rows[:, None] * C + cols[None, :],
                  mask=rmask[:, None] & cmask[None, :], other=0.0)
    # pass 2: w = exp(v-m)/l, gv = gout·w·(1+v−out)
    for k in tl.static_range(K):
        hit = tl.load(HIT + rows * K + k, mask=rmask, other=0) != 0
        v = tl.load(V + rows[:, None] * svn + k * svk + cols[None, :] * svc,
                    mask=rmask[:, None] & cmask[None, :], other=0.0)
        keep = hit[:, None] & has[:, None]
        vm = tl.where(keep, v, float('-inf'))
        vm = tl.where(has[:, None], vm, 0.0)
        w = tl.where(vm == float('-inf'), 0.0, tl.exp(vm - m) / den)
        v_safe = tl.where(keep, v, 0.0)
        gv = gout * w * (1.0 + v_safe - out)
        # 全缺失行 (has=0) 输出恒 0: 参考 out*has 使上游梯度先乘 has 归零,
        # 故 gv 严格 0; 缺失 tap 行 w=0 已自然归零
        gv = tl.where(has[:, None], gv, 0.0)
        # 按 v 的 dtype 存 (bf16 流下使上游 einsum 反向走 tensor core 而非 fp32 SIMT)
        tl.store(GV + rows[:, None] * sgn + k * sgk + cols[None, :] * sgc,
                 gv.to(GV.dtype.element_ty), mask=rmask[:, None] & cmask[None, :])


class _TapTailFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, hit, cnt):
        N, K, C = v.shape
        out = torch.empty(N, C, device=v.device, dtype=torch.float32)
        BN, BC = 16, 64
        # N 块放 grid.x (上限 2^31), 通道块放 grid.y (上限 65535)
        grid = (triton.cdiv(N, BN), triton.cdiv(C, BC))
        _tail_fwd[grid](v, hit, cnt, out, N, C,
                        v.stride(0), v.stride(1), v.stride(2),
                        K=K, BN=BN, BC=BC, num_warps=4)
        ctx.save_for_backward(v, hit, cnt, out)
        ctx.grid = grid
        return out

    @staticmethod
    def backward(ctx, gout):
        v, hit, cnt, out = ctx.saved_tensors
        N, K, C = v.shape
        gv = torch.empty(N, K, C, device=v.device, dtype=v.dtype)
        BN, BC = 16, 64
        _tail_bwd[ctx.grid](v, hit, cnt, out, gout.contiguous(), gv, N, C,
                            v.stride(0), v.stride(1), v.stride(2),
                            gv.stride(0), gv.stride(1), gv.stride(2),
                            K=K, BN=BN, BC=BC, num_warps=4)
        return gv, None, None


def tap_tail_fused(v, hit, cnt):
    """v[N,K,C] fp32 → out[N,C]: 逐通道 softmax_k(v) 加权求和 (融合核)。"""
    return _TapTailFunc.apply(v, hit, cnt)


# ── gather 反向: 排序+分段归约替代 index_add 原子 scatter ──────────────
# profiler 实测 indexFuncLargeIndex 占 b 浅层 fwd+bwd 53%: 数百万梯度行
# fp32 原子加回少量输入行, 同址竞争严重。改为按目标行排序后分段累加,
# 无原子无竞争; 排序/分段按 nbr_idx 缓存, 每布局仅一次。
@triton.jit
def _scatter_reduce(G, ORDER, STARTS, GX, N, C,
                    sg0, sg1, BN: tl.constexpr, BC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_n * BN + tl.arange(0, BN)
    cols = pid_c * BC + tl.arange(0, BC)
    rmask = rows < N
    cmask = cols < C
    s = tl.load(STARTS + rows, mask=rmask, other=0)
    e = tl.load(STARTS + rows + 1, mask=rmask, other=0)
    acc = tl.zeros((BN, BC), tl.float32)
    cnt = e - s
    maxc = tl.max(cnt, axis=0)
    for j in range(maxc):
        act = j < cnt
        idx = tl.load(ORDER + s + j, mask=act, other=0)
        g = tl.load(G + idx[:, None] * sg0 + cols[None, :] * sg1,
                    mask=act[:, None] & cmask[None, :], other=0.0)
        acc += g.to(tl.float32)
    tl.store(GX + rows[:, None] * C + cols[None, :], acc.to(GX.dtype.element_ty),
             mask=rmask[:, None] & cmask[None, :])


def _gather_bwd_plan(nbr_idx, hit, N_in):
    key = (nbr_idx.data_ptr(), nbr_idx.shape)
    plan = _GATHER_BWD_CACHE.get(key)
    if plan is not None:
        _GATHER_BWD_CACHE.move_to_end(key)
        return plan
    # 缺失 tap 的 nbr_idx 填 0 (dummy), 其 gv 恒 0 —— 必须按 hit 过滤,
    # 否则数十万 dummy 行集中到输入行 0, 分段循环 maxc 爆炸 (实测慢 2000x)
    keep = torch.nonzero(hit.reshape(-1), as_tuple=True)[0]
    vals = nbr_idx.reshape(-1)[keep]
    order = keep[torch.argsort(vals)]   # 原 g2 行号, 按目标输入行排序
    sorted_t = nbr_idx.reshape(-1)[order]
    # right=False: starts[i] = #{vals < i}, 段 [starts[i], starts[i+1])
    # 恰为目标行 i 的梯度行 (right=True 会整体错位一行)
    starts = torch.searchsorted(sorted_t, torch.arange(N_in + 1, device=vals.device))
    plan = (nbr_idx, order, starts)
    _GATHER_BWD_CACHE[key] = plan
    while len(_GATHER_BWD_CACHE) > _GATHER_BWD_CACHE_MAX:
        _GATHER_BWD_CACHE.popitem(last=False)
    return plan


class _TapGatherFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feats, nbr_idx, hit):
        # 按 chunk 切片自身排序 (目标行序与源 chunk 无关, 不能用全局排序+偏移);
        # 切片来自常驻 cache, data_ptr 跨步稳定, 计划可缓存; 强引用切片防 ptr 复用
        ctx.plan = _gather_bwd_plan(nbr_idx, hit, feats.shape[0])
        return torch.index_select(feats, 0, nbr_idx.reshape(-1)).view(
            nbr_idx.shape[0], nbr_idx.shape[1], feats.shape[1])

    @staticmethod
    def backward(ctx, gxg):
        _, order, starts = ctx.plan
        N_in = starts.shape[0] - 1
        C = gxg.shape[2]
        g2 = gxg.reshape(-1, C)
        if not g2.is_contiguous():
            # 防御: 非连续布局会使核内逐元素访存非合并, 先拷贝成连续
            g2 = g2.contiguous()
        gx = torch.empty(N_in, C, device=gxg.device, dtype=gxg.dtype)
        BN, BC = 32, 64
        grid = (triton.cdiv(N_in, BN), triton.cdiv(C, BC))
        _scatter_reduce[grid](g2, order, starts, gx, N_in, C,
                              g2.stride(0), g2.stride(1), BN=BN, BC=BC, num_warps=4)
        return gx, None, None


def tap_gather(feats, nbr_idx, hit):
    """index_select gather (前向同 torch), 反向走排序分段归约免原子竞争。"""
    return _TapGatherFunc.apply(feats, nbr_idx, hit)