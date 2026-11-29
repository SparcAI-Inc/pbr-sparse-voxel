"""flex attn conv 等价性探针 + 单层计时: flex vs 原实现 vs spconv。

用法: CUDA_VISIBLE_DEVICES=0 python _bench/probe_flex.py [--skip-probe] [--skip-bench]
  低通道 (C≤256): 原 = SPFusedAttnConv3d (grad_w_mode=atomic), flex = SPFlexAttnConv3d
  高通道 (C>256): 原 = SPAttnConv3d (分块 checkpoint 路径, 模型实际所用), flex = SPFlexAttnConv3dHighC
参照: 纯 torch fp64 语义实现 (TorchRef)。坐标取自自带样例 (真实表面体素按分辨率下采样)。
计时与训练一致: fp16 autocast, allow_tf32=True, query_mode=mean, compute_dtype=bf16。
"""
import argparse
import glob
import math
import os
import sys
import time

os.environ.setdefault('SPARSE_BACKEND', 'attn')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from pbr.modules import sparse as sp
from pbr.modules.sparse.conv.sp_attn_conv import SPAttnConv3d
from pbr.modules.sparse.conv.sp_attn_conv_fused import SPFusedAttnConv3d
from pbr.modules.sparse.conv.sp_attn_conv_flex import SPFlexAttnConv3d, SPFlexAttnConv3dHighC

DEV = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def real_coords(n_samples, factor, offset=0):
    fs = sorted(glob.glob(os.path.join(ROOT, 'data', 'pbr_voxel_256', '*.npz')))[offset:offset + n_samples]
    parts = []
    for b, f in enumerate(fs):
        c = np.unique(np.load(f)['pbr_coord'].astype(np.int64) // factor, axis=0)
        parts.append(np.concatenate([np.full((c.shape[0], 1), b), c], 1))
    return torch.from_numpy(np.concatenate(parts, 0)).int().to(DEV)


class TorchRef(SPAttnConv3d):
    """SPAttnConv3d vector/mean 语义的 fp64 直写实现 (物化 [N,K,C], 仅供小规模对拍)。"""

    def forward(self, x):
        cache = self._get_cache(x)
        nbr, hit = cache['nbr_idx'], cache['hit']
        hm = hit[..., None].double()
        xg = x.feats.double()[nbr] * hm
        W = torch.stack([l.weight for l in self.offset_linears]).double()
        b = torch.stack([l.bias for l in self.offset_linears]).double()
        v = (torch.einsum('nkc,kdc->nkd', xg, W) + b[None]) * hm
        mu = v.mean(-1, keepdim=True)
        var = ((v - mu) ** 2).mean(-1, keepdim=True)
        key = (v - mu) / torch.sqrt(var + 1e-6)
        C = self.out_channels
        if self.query_mode == 'mean':
            m = xg.sum(1) / hit.sum(1, keepdim=True).clamp_min(1)
            q = F.linear(m, self.query.weight.double(), self.query.bias.double())[:, None, :]
        else:
            q = self.query.weight.double().reshape(-1)
        logits = (key * q).sum(-1) / math.sqrt(C) + self.offset_bias.double()
        w = torch.softmax(logits.masked_fill(~hit, float('-inf')), 1)
        out = (w[..., None] * v).sum(1)
        return sp.SparseTensor(out.float(), cache['out_coords'], torch.Size([x.shape[0], C]), x.layout)


def make_mods(C, mode, cd, seed=0):
    torch.manual_seed(seed)
    ref = TorchRef(C, C, 3, 1, query_mode=mode, compute_dtype=cd).to(DEV)
    with torch.no_grad():
        ref.offset_bias.normal_(0, 0.5)
        ref.query.weight.mul_(4.0)          # 让 softmax 非平凡
    sd = ref.state_dict()
    if C <= 256:
        orig = SPFusedAttnConv3d(C, C, 3, 1, query_mode=mode, compute_dtype=cd, grad_w_mode='atomic')
        flex = SPFlexAttnConv3d(C, C, 3, 1, query_mode=mode, compute_dtype=cd)
    else:
        orig = SPAttnConv3d(C, C, 3, 1, query_mode=mode, compute_dtype=cd)
        flex = SPFlexAttnConv3dHighC(C, C, 3, 1, query_mode=mode, compute_dtype=cd)
    mods = {'ref': ref, 'orig': orig.to(DEV), 'flex': flex.to(DEV)}
    for k in ('orig', 'flex'):
        mods[k].load_state_dict(sd)
    return mods


def run(mod, coords, feats0, gout):
    feats = feats0.clone().requires_grad_(True)
    x = sp.SparseTensor(feats, coords, torch.Size([int(coords[:, 0].max()) + 1, feats.shape[1]]))
    mod.zero_grad(set_to_none=True)
    out = mod(x).feats
    out.backward(gout)
    g = {
        'out': out.detach().float(),
        'g_feats': feats.grad.float(),
        'g_W': torch.stack([l.weight.grad for l in mod.offset_linears]).float(),
        'g_b': torch.stack([l.bias.grad for l in mod.offset_linears]).float(),
        'g_q': mod.query.weight.grad.float(),
        'g_bias': mod.offset_bias.grad.float(),
    }
    if mod.query.bias is not None:
        g['g_qb'] = mod.query.bias.grad.float()
    return g


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-12)).item()


def probe():
    print('== 等价性探针 (相对 fp64 参照: max|a-ref|/max|ref|) ==', flush=True)
    cases = [(128, 4), (256, 4), (512, 8), (1024, 16)]      # (C, 下采样倍数): 64³ / 64³ / 32³ / 16³
    for C, factor in cases:
        coords = real_coords(2, factor)
        for mode in ('mean', 'vector'):
            for cd in ('fp32', 'bf16'):
                torch.manual_seed(1)
                feats0 = torch.randn(coords.shape[0], C, device=DEV)
                gout = torch.randn(coords.shape[0], C, device=DEV)
                mods = make_mods(C, mode, cd)
                res = {k: run(m, coords, feats0, gout) for k, m in mods.items()}
                for name in ('orig', 'flex'):
                    errs = {k: rel(res[name][k], res['ref'][k]) for k in res['ref']}
                    print(f'  C{C:<4d} {mode:6s} {cd:4s} {name:4s} worst={max(errs.values()):.2e}  ' +
                          ' '.join(f'{k}={v:.1e}' for k, v in errs.items()), flush=True)
                del mods, res
                torch.cuda.empty_cache()


def time_fwd_bwd(fwd, gout, iters=10, warmup=3):
    for _ in range(warmup):                 # 含 autotune / 邻居缓存构建
        fwd().backward(gout)
    torch.cuda.synchronize()
    tf, tb, peak = [], [], 0
    for _ in range(iters):
        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        e0.record()
        out = fwd()
        e1.record()
        out.backward(gout)
        e2.record()
        torch.cuda.synchronize()
        tf.append(e0.elapsed_time(e1))
        tb.append(e1.elapsed_time(e2))
        peak = max(peak, torch.cuda.max_memory_allocated() - base)
        del out
    return float(np.median(tf)), float(np.median(tb)), peak / 2**20


def bench_attn(mod, coords, C):
    feats = torch.randn(coords.shape[0], C, device=DEV, requires_grad=True)
    gout = torch.randn(coords.shape[0], C, device=DEV)
    x = sp.SparseTensor(feats, coords, torch.Size([int(coords[:, 0].max()) + 1, C]))

    def fwd():
        with torch.autocast('cuda', dtype=torch.float16):
            return mod(x).feats.float()
    return time_fwd_bwd(fwd, gout)


def bench_spconv(coords, C):
    """与仓库训练默认一致: SPCONV_ALGO=native, conv_spconv 封装每层重建索引, fp16。"""
    import spconv.pytorch as spc
    conv = spc.SubMConv3d(C, C, 3, bias=True, indice_key='k', algo=spc.ConvAlgo.Native).to(DEV).half()
    B = int(coords[:, 0].max()) + 1
    spatial = (coords[:, 1:].amax(0) + 1).tolist()
    feats = torch.randn(coords.shape[0], C, device=DEV, dtype=torch.float16, requires_grad=True)
    gout = torch.randn(coords.shape[0], C, device=DEV, dtype=torch.float16)
    return time_fwd_bwd(lambda: conv(spc.SparseConvTensor(feats, coords, spatial, B)).features, gout)


def bench():
    print('== 单层计时 (batch 8 真实坐标, mean, bf16, fp16 autocast, 稳态中位数) ==', flush=True)
    for C, factor in ((128, 2), (256, 4), (512, 8), (1024, 16)):
        coords = real_coords(8, factor)
        N = coords.shape[0]
        mods = make_mods(C, 'mean', 'bf16')
        del mods['ref']
        print(f'  C{C} res{256 // factor}: N={N}', flush=True)
        for name in ('orig', 'flex'):
            f, b, mem = bench_attn(mods[name], coords, C)
            print(f'    {name:6s} fwd {f:7.2f} ms  bwd {b:7.2f} ms  fwd+bwd {f + b:7.2f} ms  '
                  f'峰值增量 {mem:8.1f} MiB', flush=True)
        del mods
        torch.cuda.empty_cache()
        f, b, mem = bench_spconv(coords, C)
        print(f'    spconv fwd {f:7.2f} ms  bwd {b:7.2f} ms  fwd+bwd {f + b:7.2f} ms  '
              f'峰值增量 {mem:8.1f} MiB', flush=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-probe', action='store_true')
    ap.add_argument('--skip-bench', action='store_true')
    a = ap.parse_args()
    print(f'torch {torch.__version__}  triton {__import__("triton").__version__}  '
          f'gpu {torch.cuda.get_device_name()}', flush=True)
    if not a.skip_probe:
        probe()
    if not a.skip_bench:
        bench()
