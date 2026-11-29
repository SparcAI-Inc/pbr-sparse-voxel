"""VAE (configs/vae.json) 整模型稳态训练步计时 + profiler 核分解。

用法: CUDA_VISIBLE_DEVICES=0 python _bench/bench_vae.py --grad-w-mode {atomic,gemm,flex} [--backend attn|spconv]
       [--profile] [--batch 8] [--iters 10]
与 train_accelerate 默认一致: fp16 autocast + GradScaler, use_fp16=False, query_mode=mean, compute_dtype=bf16。
固定取 train split 前 batch 个样本 (每步同一 batch, 稳态可比)。
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--backend', default='attn', choices=['attn', 'spconv'])
ap.add_argument('--grad-w-mode', default='atomic', choices=['atomic', 'gemm', 'flex'])
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--offset', type=int, default=0)
ap.add_argument('--warmup', type=int, default=5)
ap.add_argument('--iters', type=int, default=10)
ap.add_argument('--profile', action='store_true')
ap.add_argument('--out', default='')
ap.add_argument('--memdiag', action='store_true', help='只跑一步并输出显存拆账')
a = ap.parse_args()

os.environ['SPARSE_BACKEND'] = a.backend
os.environ['SP_ATTN_QUERY_MODE'] = 'mean'
os.environ['SP_ATTN_COMPUTE_DTYPE'] = 'bf16'
os.environ['SP_ATTN_GRAD_W_MODE'] = a.grad_w_mode
os.environ.setdefault('SPCONV_ALGO', 'native')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch

from pbr import models, datasets

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'

cfg = json.load(open(os.path.join(ROOT, 'configs', 'vae.json')))
mc = cfg['models']['denoiser']
margs = dict(mc['args'])
margs['use_fp16'] = False
torch.manual_seed(0)
model = getattr(models, mc['name'])(**margs).to(DEV)
n_params = sum(p.numel() for p in model.parameters()) / 1e6
ds = getattr(datasets, cfg['dataset']['name'])(**cfg['dataset']['args'])
batch = ds.collate_fn([ds[i] for i in range(a.offset, a.offset + a.batch)])
x = batch['x_0'].to(DEV) if hasattr(batch['x_0'], 'to') else batch['x_0'].cuda()
N = x.feats.shape[0]
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0)
scaler = torch.GradScaler()

conv_types = {}
for m in model.modules():
    if m.__class__.__name__ == 'SparseConv3d' and hasattr(m, 'conv'):
        conv_types[m.conv.__class__.__name__] = conv_types.get(m.conv.__class__.__name__, 0) + 1
print(f'backend={a.backend} grad_w_mode={a.grad_w_mode} params={n_params:.1f}M N={N} '
      f'convs={conv_types}', flush=True)


def step():
    with torch.autocast('cuda', dtype=torch.float16):
        out = model(x, sample=True)
        loss = (out['recon'].feats.float() - x.feats.float()).abs().mean() + 1e-6 * out['kl_loss']
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return loss


for _ in range(a.warmup):
    loss = step()

if a.memdiag:
    # 一步训练的显存拆账: 前向后常驻 (≈为反向保存的激活) / 前向峰值 / 反向峰值;
    # saved tensors 按所属卷积类分账 (按 storage 去重); 统计邻居缓存 / FlexCache 构建次数与字节
    from collections import defaultdict
    from pbr.modules.sparse.conv import sp_attn_conv as _sac
    builds = defaultdict(int)
    try:
        from pbr.modules.sparse.conv import sp_attn_conv_flex as _fx
        _fc_init = _fx.FlexCache.__init__

        def _fc_counted(self, *args, **kw):
            _fc_init(self, *args, **kw)
            builds['FlexCache'] += 1
            builds['FlexCache_MiB'] += sum(t.numel() * t.element_size() for t in vars(self).values()
                                           if torch.is_tensor(t)) / 2**20
        _fx.FlexCache.__init__ = _fc_counted
    except ImportError:
        pass
    _bc = _sac.SPAttnConv3d._build_cache

    def _bc_counted(self, x):
        builds['nbr_cache'] += 1
        return _bc(self, x)
    _sac.SPAttnConv3d._build_cache = _bc_counted

    cur = ['other']
    tracked = ('SPFlexAttnConv3d', 'SPFlexAttnConv3dHighC', 'SPFusedAttnConv3d', 'SPAttnConv3d', 'SubMConv3d')
    for m in model.modules():
        n = m.__class__.__name__
        if n in tracked:
            m.register_forward_pre_hook(lambda mod, inp, n=n: cur.__setitem__(0, n))
            m.register_forward_hook(lambda mod, inp, out: cur.__setitem__(0, 'other'))
    seen, tally = set(), defaultdict(float)

    def _pack(t):
        st = t.untyped_storage()
        if st.data_ptr() not in seen:
            seen.add(st.data_ptr())
            tally[cur[0]] += st.nbytes() / 2**30
        return t

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    m0 = torch.cuda.memory_allocated()
    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        with torch.autocast('cuda', dtype=torch.float16):
            out = model(x, sample=True)
            loss = (out['recon'].feats.float() - x.feats.float()).abs().mean() + 1e-6 * out['kl_loss']
    torch.cuda.synchronize()
    m1 = torch.cuda.memory_allocated()
    pf = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    torch.cuda.synchronize()
    pb = torch.cuda.max_memory_allocated()
    G = 2**30
    print(f'[memdiag] 步前常驻 {m0 / G:.2f} GiB | 前向后常驻 {m1 / G:.2f} (+{(m1 - m0) / G:.2f}) | '
          f'前向峰值 {pf / G:.2f} | 反向峰值 {pb / G:.2f} GiB', flush=True)
    print('[memdiag] saved tensors 分账 (GiB): ' +
          ', '.join(f'{k}={v:.2f}' for k, v in sorted(tally.items(), key=lambda kv: -kv[1])), flush=True)
    print('[memdiag] 构建次数: ' + ', '.join(f'{k}={v:.1f}' if 'MiB' in k else f'{k}={v}'
                                        for k, v in builds.items()), flush=True)
    del out, loss
    opt.zero_grad(set_to_none=True)
    sys.exit(0)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
ts = []
for _ in range(a.iters):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    loss = step()
    e1.record()
    torch.cuda.synchronize()
    ts.append(e0.elapsed_time(e1))
peak = torch.cuda.max_memory_allocated() / 2**30
res = {'backend': a.backend, 'grad_w_mode': a.grad_w_mode, 'N': N, 'step_ms_median': float(np.median(ts)),
       'step_ms_min': float(np.min(ts)), 'peak_GiB': peak, 'loss': float(loss)}
print(f'step median {res["step_ms_median"]:.1f} ms (min {res["step_ms_min"]:.1f})  peak {peak:.2f} GiB  '
      f'loss {res["loss"]:.4f}', flush=True)

if a.profile:
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            step()
        torch.cuda.synchronize()
    evs = prof.key_averages()
    attr = 'self_device_time_total' if hasattr(evs[0], 'self_device_time_total') else 'self_cuda_time_total'
    rows = sorted(((getattr(e, attr) / 3 / 1e3, e.count // 3, e.key) for e in evs if getattr(e, attr) > 0),
                  reverse=True)
    total = sum(r[0] for r in rows)
    print(f'-- profiler: 每步 GPU 核时间合计 {total:.1f} ms, top 25 --')
    for t, cnt, key in rows[:25]:
        print(f'  {t:8.2f} ms {100 * t / total:5.1f}%  x{cnt:<4d} {key[:110]}')
    res['kernel_total_ms'] = total
    res['top_kernels'] = [(t, cnt, key) for t, cnt, key in rows[:40]]

if a.out:
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=1)
