"""PBR 打包完整性冒烟: vae / u_dit 双 config 前反向 + 真实数据 + 制备链导入。

用法 (先 nvidia-smi 确认空闲卡):
    CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/gpainter/bin/python smoke_test.py [attn|spconv]
"""
import copy
import json
import os
import sys

BACKEND = sys.argv[1] if len(sys.argv) > 1 else 'attn'
os.environ['SPARSE_BACKEND'] = BACKEND
os.environ.setdefault('SP_ATTN_QUERY_MODE', 'mean')
os.environ.setdefault('SP_ATTN_COMPUTE_DTYPE', 'bf16')

import torch
import torch.nn as nn

from pbr import models, datasets, trainers
from pbr.modules import sparse as sp
from pbr.pipelines.samplers import FlowGuidanceIntervalSampler

DEV = 'cuda'
ROOT = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(0)


def load_cfg(name):
    with open(os.path.join(ROOT, 'configs', f'{name}.json')) as f:
        return json.load(f)


def rand_sparse(n_per_batch, res, channels, batch=2, requires_grad=False):
    coords = torch.cat([
        torch.arange(batch).repeat_interleave(n_per_batch)[:, None],
        torch.randint(0, res, (batch * n_per_batch, 3)),
    ], dim=1)
    coords = torch.unique(coords, dim=0).to(DEV).int()
    feats = torch.randn(coords.shape[0], channels, device=DEV, requires_grad=requires_grad)
    return sp.SparseTensor(feats, coords, torch.Size([batch, channels]))


def grad_stats(model):
    n_none = n_nonzero = 0
    for p in model.parameters():
        if p.grad is None:
            n_none += 1
        else:
            assert torch.isfinite(p.grad).all()
            n_nonzero += int((p.grad != 0).any())
    return n_none, n_nonzero


def check_vae():
    print(f'== vae (SCVAE k2attn down, backend={BACKEND}) ==')
    cfg = load_cfg('vae')
    mc = cfg['models']['denoiser']
    model = getattr(models, mc['name'])(**mc['args']).to(DEV)
    x = rand_sparse(20000, 256, 6, requires_grad=True)
    out = model(x, sample=True)
    assert torch.equal(out['recon'].coords, x.coords)
    loss = (out['recon'].feats - x.feats).abs().mean() + 1e-6 * out['kl_loss']
    loss.backward()
    n_none, n_nz = grad_stats(model)
    assert x.feats.grad is not None and torch.isfinite(x.feats.grad).all()
    print(f'  合成前反向: N={x.feats.shape[0]} loss={loss.item():.4f} grad_none={n_none} grad_nonzero={n_nz} OK')
    ds = getattr(datasets, cfg['dataset']['name'])(**cfg['dataset']['args'])
    assert len(ds) > 0
    sample = ds[0]
    batch = ds.collate_fn([ds[0], ds[1]])
    print(f'  真实数据: instances={len(ds)} sample keys={sorted(sample.keys()) if isinstance(sample, dict) else type(sample)} OK')
    return model


def check_u_dit():
    print(f'== u_dit (UNet DiT attnconv mean, backend={BACKEND}) ==')
    cfg = load_cfg('u_dit')
    mc = cfg['models']['denoiser']
    margs = copy.deepcopy(mc['args'])
    margs['use_fp16'] = False   # 与 train_accelerate 的 AMP override 一致
    model = getattr(models, mc['name'])(**margs).to(DEV)
    targs = copy.deepcopy(cfg['trainer']['args'])
    targs.update(max_steps=2, i_sample=10**9, i_save=10**9, i_log=10**9,
                 num_samples=1, batch_size_per_gpu=1, fp16_mode='amp')
    ds = getattr(datasets, cfg['dataset']['name'])(**cfg['dataset']['args'])
    test_ds = getattr(datasets, cfg['test_dataset']['name'])(**cfg['test_dataset']['args'])
    trainer = getattr(trainers, cfg['trainer']['name'])(
        models={'denoiser': model}, dataset=ds, test_dataset=test_ds,
        output_dir=os.path.join(ROOT, 'results', '_smoke_pack'),
        load_dir=None, step=None, **targs)
    data_iter = iter(trainer.dataloader)
    scaler = trainer.scaler   # fp16_mode='amp': optimizer 直接作用于模型参数
    for step in range(2):
        batch = next(data_iter)
        for k, v in list(batch.items()):
            if hasattr(v, 'cuda'):
                batch[k] = v.cuda()
        with torch.no_grad():
            tokens = trainer.encode_image(batch['cond'])
        assert tokens.dim() == 3 and tokens.shape[-1] == 1024, tokens.shape
        with torch.autocast('cuda', dtype=torch.float16):
            terms, _ = trainer.training_losses(**batch)
        loss = terms['loss']
        assert torch.isfinite(loss)
        trainer.optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        n_none, n_nz = grad_stats(model)
        assert n_nz > 0
        scaler.step(trainer.optimizer)
        scaler.update()
        print(f'  step{step}: tokens={tuple(tokens.shape)} loss={loss.item():.4f} grad_nonzero={n_nz} OK')
    batch = next(data_iter)
    for k, v in list(batch.items()):
        if hasattr(v, 'cuda'):
            batch[k] = v.cuda()
    with torch.no_grad():
        tokens = trainer.encode_image(batch['cond'])
    sampler = FlowGuidanceIntervalSampler()
    noise = batch['x_0'].replace(torch.randn_like(batch['x_0'].feats))
    with torch.autocast('cuda', dtype=torch.float16):
        res = sampler.sample(model, noise=noise, cond=tokens,
                             neg_cond=torch.zeros_like(tokens), steps=4,
                             cfg_strength=1.5, cfg_interval=(0.0, 1.0),
                             use_heun=False, verbose=False)
    assert torch.isfinite(res.samples.feats).all()
    print(f'  CFG 4 步采样: N={res.samples.feats.shape[0]} feat_std={res.samples.feats.std().item():.4f} OK')
    return model


def check_data_prep_imports():
    print('== data_prep 制备链导入 (CPU) ==')
    import subprocess
    code = ('import toolkits.mesh2voxel, toolkits.encode_mesh_voxel, '
            'toolkits.encode_ovoxel_256_training_data, toolkits.render_cond, '
            'toolkits.pbr_renderer; print("prep imports OK")')
    r = subprocess.run([sys.executable, '-c', code], cwd=os.path.join(ROOT, 'data_prep'),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    print(' ', r.stdout.strip())


if __name__ == '__main__':
    check_vae()
    check_u_dit()
    check_data_prep_imports()
    print(f'ALL PASS (backend={BACKEND})')