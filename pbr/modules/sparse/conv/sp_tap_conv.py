"""TapConv: spconv 式逐 tap 相乘、延迟聚合的稀疏卷积 (三配置, 全部新文件, 不改现有代码)。

计算骨架与 spconv 相同: 每个 tap k 用独立权重矩阵 W[k] 作用于邻居特征 x_nbr,
但乘积 v_ik = W_k x_nbr 先不聚合, 再按配置处理:
  a: 逐 tap 加 bias 后求和  out_i = Σ_k (W_k x_nbr + b_k)   (b_k 为 Cout 维, 共 k³ 个;
     缺失 tap 不贡献。与 spconv 的单 bias 不同: bias 贡献随命中 tap 数变化)
  b: 逐通道 softmax 后加权求和  w_ikc = softmax_k(v_ikc), out_ic = Σ_k w_ikc·v_ikc
     (每个输出通道独立地在 k³ 个 tap 上门控, 无额外参数)
  c: b + 逐 tap bias 前置  v_ik = W_k x_nbr + b_k, 再逐通道 softmax 加权求和

实现:
  a 默认快速路径 (SP_TAP_A_FAST=1, 仅 SPARSE_BACKEND=spconv): 数学分解
    out = spconv(x, W, bias=False) + hit @ b —— 主路走 spconv 原生核,
    bias 项是 [N,K]×[K,Cout] skinny GEMM; 反向 gb = hitᵀ @ gout 同为 GEMM,
    速度≈spconv。关闭快速路径时复用 ABCD 聚合核 (w=hit 特例)。
    可选 SP_TAP_A_FLEX=1: 主路改走 FlexGEMM Triton autotune 核 (仅 stride=1,
    主路 bf16 计算 rel≈2e-3); 实测 cin≥128 时比 spconv 快 3.5~10x,
    最浅层 64→128 略慢故默认仅 cin≥SP_TAP_A_FLEX_MIN_C(默认128) 启用;
    首次按稀疏布局 autotune 较慢, 缓存持久化到 FLEX_GEMM_AUTOTUNE_CACHE_PATH。
  b/c 分块 checkpoint + cuBLAS GEMM: 每块 gather + einsum 批量 GEMM 得
    v[BN,K,Cout] (+b_k) + 逐通道 softmax 加权求和; 反向逐块重算 v (不跨层保存)。
    默认 TAP_TAIL_FUSED=1: 尾部走融合核 (在线 softmax+加权和一遍, 反向闭式
    gv=gout·w·(1+v−out) 两遍重算); TAP_GATHER_FUSED=1: gather 反向走排序
    分段归约免原子竞争 (见 sp_tap_softmax_tail.py)。显存 O(chunk·K·Cout)。
    compute_dtype='bf16' 时块内 GEMM 走 bf16 tensor core 且全程保持 bf16 流
    (免 .float() 物化), softmax/加权和核内 fp32。实测深层 b bf16 0.42× spconv,
    浅层 8.9× (v 物化带宽主导); 理论 FLOPs 下限 ~1.33× (反向重算一遍 GEMM)。

邻居索引缓存复用 build_abcd_cache (独立 cache_key), stride=1/2 均安全
(梯度缓冲按 feats.shape[0] 分配)。内部统一 fp32, 输出转回原 dtype。
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.utils.checkpoint

from ..basic import SparseTensor
from . import sp_attn_conv_abcd_kernels as kern
from .sp_attn_conv_abcd import build_abcd_cache, _use_tap
from .sp_tap_softmax_tail import tap_tail_fused, tap_gather

__all__ = ['SPTapConv3d']

# spconv 预编译表缺失形状时回退 NVRTC 在线编译, 需 cumm 头文件搜索路径;
# 须在 cumm/pccm 首次导入前设置 (本模块导入早于任何 spconv 调用)
if not os.environ.get('CUMM_INCLUDE_PATH'):
    import importlib.util
    _spec = importlib.util.find_spec('cumm')
    if _spec is not None and _spec.submodule_search_locations:
        _inc = os.path.join(list(_spec.submodule_search_locations)[0], 'include')
        if os.path.isdir(_inc):
            os.environ['CUMM_INCLUDE_PATH'] = _inc


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_bool(name: str, default: str = '1') -> bool:
    return os.environ.get(name, default) not in ('0', 'false', 'False')


# ── b/c 方案: 逐通道 softmax 聚合 (分块, 块内 autograd, 块间 checkpoint) ──
def _tap_softmax_chunk(feats, W, bias, nbr_idx, hit, count, s, e, use_bf16):
    nbr = nbr_idx[s:e]
    ht = hit[s:e]
    cnt = count[s:e]
    if _env_bool('TAP_GATHER_FUSED'):
        # 反向排序分段归约免原子竞争 (index_add 占 b 浅层 53%)
        xg = tap_gather(feats, nbr, ht)
    else:
        xg = torch.index_select(feats, 0, nbr.reshape(-1)).view(e - s, W.shape[0], feats.shape[1])
    if use_bf16:
        # GEMM 走 bf16 tensor core; 输出保持 bf16 (免全量 .float() 物化 ~2.4ms),
        # 融合尾部核内升 fp32 做 softmax/加权和; torch 回退路径才转 fp32
        v = torch.einsum('nkc,kdc->nkd', xg.to(torch.bfloat16), W.to(torch.bfloat16))
        if not _env_bool('TAP_TAIL_FUSED'):
            v = v.float()
    else:
        v = torch.einsum('nkc,kdc->nkd', xg, W)
    if bias is not None:
        # c: softmax 前逐 tap 加 bias; bf16 流下保持 bf16 免 fp32 提升物化
        v = v + bias[None, :, :].to(v.dtype)
    if _env_bool('TAP_TAIL_FUSED'):
        # 融合核: mask+逐通道 softmax+加权和一遍完成 (torch 多遍扫描占 fwd 72%)
        return tap_tail_fused(v, ht, cnt)
    has = cnt > 0
    # 缺失 tap 置 -inf → softmax 权重严格 0; 全缺失行 logits 置 0 防 NaN, 输出乘 has 归零
    vm = v.masked_fill(~ht[:, :, None] & has[:, None, None], float('-inf'))
    vm = torch.where(has[:, None, None], vm, torch.zeros_like(vm))
    w = torch.softmax(vm, dim=1)
    out = (w * v).sum(1)
    return out * has[:, None]


def _tap_softmax_bc(feats, W, bias, nbr_idx, hit, count, use_bf16):
    """b/c 方案前向: 逐块 checkpoint (块内 autograd 建图, 反向逐块重算 v)。"""
    N = nbr_idx.shape[0]
    chunk = _env_int('TAP_SM_CHUNK', _env_int('TAP_B_CHUNK', 8192))
    outs = []
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        outs.append(torch.utils.checkpoint.checkpoint(
            _tap_softmax_chunk, feats, W, bias, nbr_idx, hit, count, s, e, use_bf16,
            use_reentrant=False))
    return torch.cat(outs, dim=0)


# ── a 方案快速路径: spconv 主路 + hit@b skinny GEMM (仅 spconv 后端) ──
def _tap_a_fast(x, cache, weight, bias, k, s):
    """out = spconv(x, W, bias=False) + hit @ b; 梯度全部经 autograd (gb = hitᵀ@gout)。"""
    import spconv.pytorch as spconv
    from .. import BACKEND
    if BACKEND != 'spconv':
        return None
    # MaskImplicitGemm 预编译核为主; 缺失形状回退 NVRTC (上方已保证头文件路径)
    from . import SPCONV_ALGO
    algo = spconv.ConvAlgo.Native if SPCONV_ALGO == 'native' else spconv.ConvAlgo.MaskImplicitGemm
    spatial_shape = (x.coords[:, 1:].amax(0) + 1).tolist()
    # spconv 2.3.8 无 bf16 核: bf16 输入回转 fp16 (可导 cast, 输出转回)
    dt_in = x.feats.dtype
    feats = x.feats.to(torch.float16) if dt_in == torch.bfloat16 else x.feats
    data = spconv.SparseConvTensor(feats, x.coords.int(), spatial_shape, x.shape[0])
    # 模块按 cache 复用: 每次新建 SubMConv3d 的 CPU 构造+权重初始化 ~1.4ms,
    # 是快速路径的主要额外开销 (bias GEMM 仅 ~0.15ms)。device/dtype/algo 变化时重建。
    sig = (str(feats.device), feats.dtype, algo)
    conv = cache.get('_tap_a_conv')
    if conv is None or cache.get('_tap_a_conv_sig') != sig:
        if s == 1:
            conv = spconv.SubMConv3d(x.feats.shape[1], weight.shape[1], k, bias=False,
                                     indice_key=f'tap_a_subm_{k}', algo=algo)
        else:
            conv = spconv.SparseConv3d(x.feats.shape[1], weight.shape[1], k, stride=s,
                                       padding=0, bias=False,
                                       indice_key=f'tap_a_down_{k}_{s}', algo=algo)
        conv = conv.to(device=feats.device, dtype=feats.dtype)
        cache['_tap_a_conv'] = conv
        cache['_tap_a_conv_sig'] = sig
    # spconv 权重布局 [Cout,k,k,k,Cin] (本 build ALL_WEIGHT_IS_KRSC=True);
    # 我们的 [K,Cout,Cin] (K 按 x,y,z 三层循环) 经 reshape+permute 转换。
    # 直接挂可导视图 (不能包 nn.Parameter —— 构造会 detach 断梯度图);
    # .to(feats.dtype) 对齐 fp16 输入 (fp32 参数下为可导 cast)
    conv._parameters['weight'] = (
        weight.reshape(k, k, k, weight.shape[1], weight.shape[2])
        .permute(3, 0, 1, 2, 4).contiguous().to(feats.dtype))
    h = conv(data)
    out_coords = cache['out_coords']
    if not torch.equal(h.indices, out_coords):
        # spconv 输出行序与 cache 字典序可能不同: 一次性求置换并挂到 cache 复用
        perm = cache.get('_tap_a_perm')
        if perm is None:
            base = int(torch.cat([x.coords[:, 1:], out_coords[:, 1:]]).max().item()) + 1
            key = lambda c: ((c[:, 0].long() * base + c[:, 1].long()) * base
                             + c[:, 2].long()) * base + c[:, 3].long()
            ks, order = torch.sort(key(h.indices))
            perm = order[torch.searchsorted(ks, key(out_coords))]
            assert torch.equal(h.indices[perm], out_coords), 'a fast 坐标置换失败'
            cache['_tap_a_perm'] = perm
        out_feats = h.features[perm]
    else:
        out_feats = h.features
    if dt_in == torch.bfloat16:
        out_feats = out_feats.to(torch.bfloat16)
    if bias is not None:
        out_feats = out_feats + cache['hit'].to(torch.float32) @ bias
    return out_feats


# ── a 方案 FlexGEMM 主路 (SP_TAP_A_FLEX=1, 仅 stride=1; 不依赖 spconv 后端) ──
_FLEX_ALGO_SET = False


def _tap_a_flex(x, cache, weight, bias, k):
    """out = flex_gemm_subm(x, W) + hit @ b; 主路 bf16 (核 tl.dot 不支持 fp32)。

    flex_gemm 不可用时返回 None 回退。函数式 API 直接传可导权重,
    无 spconv 式模块构造/布局挂参问题; 布局转换与 spconv KRSC 相同。
    """
    global _FLEX_ALGO_SET
    try:
        if not os.environ.get('FLEX_GEMM_AUTOTUNE_CACHE_PATH'):
            os.environ['FLEX_GEMM_AUTOTUNE_CACHE_PATH'] = os.path.join(
                os.path.expanduser('~'), '.cache', 'flex_gemm', 'autotune_cache.json')
        import flex_gemm.ops.spconv as fg
        from flex_gemm.ops.spconv import sparse_submanifold_conv3d
    except ImportError:
        return None
    if not _FLEX_ALGO_SET:
        # 非 splitk: splitk 物化 [SPLITK,N,C] fp32 部分和, 大 N 显存爆炸
        fg.set_algorithm(os.environ.get('FLEX_GEMM_ALGO', 'masked_implicit_gemm'))
        _FLEX_ALGO_SET = True
    spatial_shape = (x.coords[:, 1:].amax(0) + 1).tolist()
    shape = torch.Size([x.shape[0], x.feats.shape[1], *spatial_shape])
    dt = x.feats.dtype if x.feats.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    feats = x.feats.to(dt)
    w = (weight.reshape(k, k, k, weight.shape[1], weight.shape[2])
         .permute(3, 0, 1, 2, 4).contiguous().to(dt))
    # flex bwd 不支持 bias=None (NoneType.requires_grad), 传零 bias 占位;
    # 逐 tap bias 仍走外挂 skinny GEMM (语义与 spconv 单 bias 不同)
    zb = cache.get('_tap_a_flex_zb')
    if zb is None or zb.dtype != dt:
        zb = torch.zeros(weight.shape[1], device=x.feats.device, dtype=dt)
        cache['_tap_a_flex_zb'] = zb
    out, nc = sparse_submanifold_conv3d(feats.contiguous(), x.coords.int(), shape,
                                        w, zb, cache.get('_tap_a_flex_nc'), (1, 1, 1))
    cache['_tap_a_flex_nc'] = nc
    # submanifold 输出行序 = 输入行序 = cache['out_coords'] (stride=1)
    if bias is not None:
        out = out + cache['hit'].to(torch.float32) @ bias
    return out


class SPTapConv3d(nn.Module):
    """spconv 式逐 tap 卷积 + 延迟聚合 (a: 逐 tap bias 求和; b: 逐通道 softmax; c: b+bias)。

    参数命名: weight[K,Cout,Cin] (K=k³), bias[K,Cout] (a/c, bias=True 时)。
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, scheme: str = 'a', bias: bool = True,
                 compute_dtype: str = 'fp32'):
        super().__init__()
        scheme = scheme.lower()
        if scheme not in ('a', 'b', 'c'):
            raise ValueError(f"scheme must be a/b/c, got {scheme}")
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
        self.use_bf16 = compute_dtype == 'bf16'

        k = self.kernel_size
        offsets = [(x, y, z) for x in range(k) for y in range(k) for z in range(k)]
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.weight = nn.Parameter(torch.empty(self.num_taps, self.out_channels, self.in_channels))
        nn.init.xavier_uniform_(self.weight)
        # b 的 softmax 门控自带尺度自适应, 不加 bias; a/c 逐 tap bias (默认开)
        if scheme in ('a', 'c') and bias:
            self.bias = nn.Parameter(torch.zeros(self.num_taps, self.out_channels))
        else:
            self.register_parameter('bias', None)
        self._cache_key = f'tap_conv_{scheme}_{self.kernel_size}_{self.stride}'

    def forward(self, x: SparseTensor) -> SparseTensor:
        cache = build_abcd_cache(x, self.kernel_size, self.stride, self.offsets, self._cache_key)
        N_out = cache['N_out']
        dt = x.feats.dtype
        if x.feats.shape[0] == 0 or N_out == 0:
            dep = self.weight.sum() * 0.0
            out = x.feats.new_zeros(N_out, self.out_channels) + dep
            # stride>1 时 token 数变化, 输入 layout 失效, 交由 coords 自动推导
            layout = x.layout if N_out == x.feats.shape[0] else None
            return SparseTensor(out, cache['out_coords'],
                                torch.Size([x.shape[0], self.out_channels]), layout)

        feats = x.feats.float()
        W = self.weight.float()
        nbr_idx, hit, count = cache['nbr_idx'], cache['hit'], cache['count']
        if self.scheme in ('b', 'c'):
            b = self.bias.float() if self.bias is not None else None
            out_feats = _tap_softmax_bc(feats, W, b, nbr_idx, hit, count, self.use_bf16)
        else:
            out_feats = None
            if (self.stride == 1 and _env_bool('SP_TAP_A_FLEX', '0')
                    and self.in_channels >= _env_int('SP_TAP_A_FLEX_MIN_C', 128)):
                out_feats = _tap_a_flex(x, cache, self.weight, self.bias, self.kernel_size)
            if out_feats is None and _env_bool('SP_TAP_A_FAST') and self.stride == 1:
                # 实测 k3s1 快速路径比核路径快 ~3x; k2s2 核路径反而更快 (K=8 命中稀疏),
                # 故快速路径仅用于 stride=1
                out_feats = _tap_a_fast(x, cache, self.weight, self.bias,
                                        self.kernel_size, self.stride)
            if out_feats is None:               # 非 spconv 后端/关闭快速路径 → 核路径
                out_feats = self._agg_path(feats, W, cache)
        out_feats = out_feats.to(dt)
        layout = x.layout if out_feats.shape[0] == x.feats.shape[0] else None
        return SparseTensor(out_feats, cache['out_coords'],
                            torch.Size([x.shape[0], self.out_channels]), layout)

    def _agg_path(self, feats, W, cache):
        """a 核路径 (快速路径关闭或非 spconv 后端): ABCD agg 核, w=hit。"""
        w = cache['hit'].to(torch.float32)          # 权重恒 1 (命中)
        b = self.bias.float() if self.bias is not None else None
        return _TapAggFunc.apply(feats, W, b, w, cache['nbr_idx'], cache['hit'],
                                 cache['hit_rows'], cache['tap_start'],
                                 _use_tap(cache), self.use_bf16)


class _TapAggFunc(torch.autograd.Function):
    """a 方案: 前向 ABCD agg 核 (w=hit), 反向 bwd_gx/bwd_gw, gb_k = Σ_hit gout。"""

    @staticmethod
    def forward(ctx, feats, W, b, w, nbr_idx, hit, hit_rows, tap_start, use_tap, use_bf16):
        if use_tap:
            out = kern.agg_fwd_tap(feats, w, W, b, nbr_idx, hit_rows, tap_start,
                                   use_bf16=use_bf16)
        else:
            out = kern.agg_fwd(feats, w, W, b, nbr_idx, hit, use_bf16=use_bf16)
        ctx.save_for_backward(feats, W, b, w, nbr_idx, hit)
        ctx.hit_rows = hit_rows
        ctx.tap_start = tap_start
        ctx.use_tap = use_tap
        ctx.use_bf16 = use_bf16
        ctx.has_bias = b is not None
        return out

    @staticmethod
    def backward(ctx, gout):
        feats, W, b, w, nbr_idx, hit = ctx.saved_tensors
        gout = gout.contiguous()
        N_out, K = gout.shape[0], W.shape[0]
        x_grad = torch.zeros_like(feats)
        t = torch.zeros(N_out, K, dtype=torch.float32, device=feats.device)
        if ctx.use_tap:
            kern.bwd_gx_tap(feats, gout, w, W, nbr_idx, ctx.hit_rows, ctx.tap_start,
                            x_grad, t, use_bf16=ctx.use_bf16)
        else:
            kern.bwd_gx(feats, gout, w, W, nbr_idx, hit, x_grad, t, use_bf16=ctx.use_bf16)
        gW = torch.zeros(W.shape, dtype=torch.float32, device=W.device)
        if ctx.use_tap:
            kern.bwd_gw_tap(feats, gout, w, nbr_idx, ctx.hit_rows, ctx.tap_start, gW,
                            use_bf16=ctx.use_bf16)
        else:
            kern.bwd_gw(feats, gout, w, nbr_idx, hit, gW, use_bf16=ctx.use_bf16)
        # gb_k = Σ_{n:hit_k} gout_n —— skinny GEMM, 不物化 [N,K,Cout] 乘积
        gb = hit.to(torch.float32).t() @ gout if ctx.has_bias else None
        return (x_grad, gW.to(W.dtype), gb.to(b.dtype) if gb is not None else None,
                None, None, None, None, None, None, None)