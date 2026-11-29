"""Sparse SCVAE-based PBR VAE (对应 gpainter/models/pbr_sparse_scvae.py)。

层级稀疏卷积自编码器 (S2C/C2S 下/上采样), 重建全部 6 个 PBR 通道
``[base_color_r, base_color_g, base_color_b, metallic, roughness, alpha]``。

``SparsePBRSCVAEModel`` 暴露 ``forward(x, sample=True) -> {recon, mu, logvar, z, kl_loss}``,
可直接接入 sparse PBR VAE trainers。卷积经 sp.SparseConv3d 统一入口, 后端可选 spconv / attn。
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from ..modules import sparse as sp
from ..modules.norm import LayerNorm32
from ..modules.utils import convert_module_to_f16, convert_module_to_f32, zero_module


def _child_index(xyz: torch.Tensor) -> torch.Tensor:
    return xyz[:, 0] + 2 * xyz[:, 1] + 4 * xyz[:, 2]


def _parent_coords_and_cache(x: sp.SparseTensor) -> Tuple[torch.Tensor, dict]:
    parent = x.coords.clone()
    xyz = parent[:, 1:].long()
    parent[:, 1:] = torch.div(xyz, 2, rounding_mode='floor').to(parent.dtype)
    parent_coords, inverse = torch.unique(parent, dim=0, sorted=True, return_inverse=True)
    return parent_coords, {
        'coords': x.coords,
        'layout': x.layout,
        'inverse': inverse,
        'child': xyz % 2,
    }


def _pack_children(feats: torch.Tensor, inverse: torch.Tensor, child: torch.Tensor, num_parents: int) -> torch.Tensor:
    channels = feats.shape[1]
    packed = feats.new_zeros(num_parents, 8, channels)
    packed[inverse, _child_index(child)] = feats
    return packed.flatten(1)


class SparseConvNeXtBlock3d(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float = 4.0, use_checkpoint: bool = False):
        super().__init__()
        self.use_checkpoint = bool(use_checkpoint)
        self.conv = sp.SparseConv3d(channels, channels, 3)
        self.norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.SiLU(),
            zero_module(nn.Linear(int(channels * mlp_ratio), channels)),
        )

    def _forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        h = self.conv(x)
        h = h.replace(self.norm(h.feats))
        h = h.replace(self.mlp(h.feats))
        return h + x

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class SparseS2CResBlock3d(nn.Module):
    def __init__(self, channels: int, out_channels: int, use_checkpoint: bool = False):
        super().__init__()
        if out_channels % 8 != 0 or (channels * 8) % out_channels != 0:
            raise ValueError(f'Invalid S2C channel transition: {channels} -> {out_channels}')
        self.channels = int(channels)
        self.out_channels = int(out_channels)
        self.use_checkpoint = bool(use_checkpoint)
        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, out_channels // 8, 3)
        self.norm2 = LayerNorm32(out_channels, elementwise_affine=False, eps=1e-6)
        self.conv2 = zero_module(sp.SparseConv3d(out_channels, out_channels, 3))

    def _forward(self, x: sp.SparseTensor):
        parent_coords, cache = _parent_coords_and_cache(x)
        inverse = cache['inverse']
        child = cache['child']
        h = x.replace(F.silu(self.norm1(x.feats)))
        h = self.conv1(h)
        h_feats = _pack_children(h.feats, inverse, child, parent_coords.shape[0])
        h = sp.SparseTensor(h_feats, parent_coords, torch.Size([x.shape[0], self.out_channels]))
        h = h.replace(F.silu(self.norm2(h.feats)))
        h = self.conv2(h)
        skip = _pack_children(x.feats, inverse, child, parent_coords.shape[0])
        skip = skip.reshape(skip.shape[0], self.out_channels, -1).mean(dim=-1)
        return h + h.replace(skip), cache

    def forward(self, x: sp.SparseTensor):
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class SparseC2SResBlock3d(nn.Module):
    """Channel-to-sparse 2x upsampling with guided cache (no prediction head).

    The ``to_subdiv`` prediction head is not needed because the decoder always has
    the skip-connection cache from the encoder's downsampling.
    """

    def __init__(self, channels: int, out_channels: int, use_checkpoint: bool = False):
        super().__init__()
        if channels % 8 != 0 or out_channels % (channels // 8) != 0:
            raise ValueError(f'Invalid C2S channel transition: {channels} -> {out_channels}')
        self.channels = int(channels)
        self.out_channels = int(out_channels)
        self.use_checkpoint = bool(use_checkpoint)
        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, out_channels * 8, 3)
        self.norm2 = LayerNorm32(out_channels, elementwise_affine=False, eps=1e-6)
        self.conv2 = zero_module(sp.SparseConv3d(out_channels, out_channels, 3))

    def _expand(self, x: sp.SparseTensor, packed: torch.Tensor, cache: dict) -> sp.SparseTensor:
        inverse = cache['inverse'].to(device=x.device, dtype=torch.long)
        child_idx = _child_index(cache['child'].to(device=x.device, dtype=torch.long))
        feats = packed[inverse, child_idx]
        return sp.SparseTensor(
            feats,
            cache['coords'].to(device=x.coords.device),
            torch.Size([x.shape[0], feats.shape[1]]),
            cache['layout'],
        )

    def _forward(self, x: sp.SparseTensor, cache: dict):
        h = x.replace(F.silu(self.norm1(x.feats)))
        h = self.conv1(h)
        h = self._expand(x, h.feats.reshape(-1, 8, self.out_channels), cache)
        h = h.replace(F.silu(self.norm2(h.feats)))
        h = self.conv2(h)
        skip_packed = x.feats.reshape(-1, 8, self.channels // 8)
        skip = self._expand(x, skip_packed, cache)
        repeat = self.out_channels // (self.channels // 8)
        skip = skip.replace(skip.feats.repeat_interleave(repeat, dim=1))
        return h + skip

    def forward(self, x: sp.SparseTensor, cache: dict):
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, cache, use_reentrant=False)
        return self._forward(x, cache)


class SparsePBRSCVAEEncoder(nn.Module):
    """Hierarchical sparse-conv (SCVAE) encoder with 5 resolution levels (512->32)."""

    def __init__(
        self,
        in_channels: int = 6,
        model_channels: Sequence[int] = (32, 64, 128, 256, 512),
        latent_channels: int = 8,
        num_blocks: Sequence[int] = (0, 6, 8, 4, 2),
        block_type: Optional[Sequence[str]] = None,
        down_block_type: Optional[Sequence[str]] = None,
        block_args: Optional[Sequence[dict]] = None,
        use_fp16: bool = True,
    ):
        super().__init__()
        if len(model_channels) != 5 or len(num_blocks) != 5:
            raise ValueError('SparsePBRSCVAEEncoder expects five resolution levels')
        self.in_channels = int(in_channels)
        self.model_channels = [int(channel) for channel in model_channels]
        self.latent_channels = int(latent_channels)
        self.dtype = torch.float16 if use_fp16 else torch.float32
        block_type = list(block_type or ['SparseConvNeXtBlock3d'] * 5)
        down_block_type = list(down_block_type or ['SparseS2CResBlock3d'] * 4)
        if block_type != ['SparseConvNeXtBlock3d'] * 5:
            raise ValueError(f'Unsupported encoder block_type: {block_type}')
        if down_block_type != ['SparseS2CResBlock3d'] * 4:
            raise ValueError(f'Unsupported encoder down_block_type: {down_block_type}')
        block_args = list(block_args or [{} for _ in range(5)])
        if len(block_args) != 5:
            raise ValueError('block_args must contain five entries')
        self.input_layer = sp.SparseLinear(self.in_channels, self.model_channels[0])
        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        for level in range(5):
            args = dict(block_args[level])
            self.stages.append(nn.ModuleList([
                SparseConvNeXtBlock3d(self.model_channels[level], **args)
                for _ in range(int(num_blocks[level]))
            ]))
            if level < 4:
                self.downs.append(SparseS2CResBlock3d(
                    self.model_channels[level], self.model_channels[level + 1], **args
                ))
        self.to_latent = sp.SparseLinear(self.model_channels[-1], 2 * self.latent_channels)
        self._initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def _initialize_weights(self):
        def init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.apply(init)

    def convert_to_fp16(self):
        self.stages.apply(convert_module_to_f16)
        self.downs.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        self.stages.apply(convert_module_to_f32)
        self.downs.apply(convert_module_to_f32)

    def encode(self, x: sp.SparseTensor, sample_posterior: bool = False, return_raw: bool = False):
        h = self.input_layer(x).type(self.dtype)
        caches: List[dict] = []
        for level, stage in enumerate(self.stages):
            for block in stage:
                h = block(h)
            if level < 4:
                h, cache = self.downs[level](h)
                caches.append(cache)
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        posterior = self.to_latent(h)
        mean, logvar = posterior.feats.chunk(2, dim=-1)
        logvar = logvar.clamp(-30.0, 20.0)
        z_feats = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean) if sample_posterior else mean
        z = posterior.replace(z_feats)
        if return_raw:
            return z, mean, logvar, caches
        return z


class SparsePBRSCVAEDecoder(nn.Module):
    """Hierarchical sparse-conv (SCVAE) decoder with 5 resolution levels (32->512)."""

    def __init__(
        self,
        out_channels: int = 6,
        model_channels: Sequence[int] = (512, 256, 128, 64, 32),
        latent_channels: int = 8,
        num_blocks: Sequence[int] = (2, 4, 8, 6, 0),
        block_type: Optional[Sequence[str]] = None,
        up_block_type: Optional[Sequence[str]] = None,
        block_args: Optional[Sequence[dict]] = None,
        use_fp16: bool = True,
    ):
        super().__init__()
        if len(model_channels) != 5 or len(num_blocks) != 5:
            raise ValueError('SparsePBRSCVAEDecoder expects five resolution levels')
        self.out_channels = int(out_channels)
        self.model_channels = [int(channel) for channel in model_channels]
        self.latent_channels = int(latent_channels)
        self.dtype = torch.float16 if use_fp16 else torch.float32
        block_type = list(block_type or ['SparseConvNeXtBlock3d'] * 5)
        up_block_type = list(up_block_type or ['SparseC2SResBlock3d'] * 4)
        if block_type != ['SparseConvNeXtBlock3d'] * 5:
            raise ValueError(f'Unsupported decoder block_type: {block_type}')
        if up_block_type != ['SparseC2SResBlock3d'] * 4:
            raise ValueError(f'Unsupported decoder up_block_type: {up_block_type}')
        block_args = list(block_args or [{} for _ in range(5)])
        if len(block_args) != 5:
            raise ValueError('block_args must contain five entries')
        self.from_latent = sp.SparseLinear(self.latent_channels, self.model_channels[0])
        self.stages = nn.ModuleList()
        self.ups = nn.ModuleList()
        for level in range(5):
            args = dict(block_args[level])
            self.stages.append(nn.ModuleList([
                SparseConvNeXtBlock3d(self.model_channels[level], **args)
                for _ in range(int(num_blocks[level]))
            ]))
            if level < 4:
                self.ups.append(SparseC2SResBlock3d(
                    self.model_channels[level], self.model_channels[level + 1], **args
                ))
        self.output_layer = sp.SparseLinear(self.model_channels[-1], self.out_channels)
        self._initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def _initialize_weights(self):
        def init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.apply(init)

    def convert_to_fp16(self):
        self.stages.apply(convert_module_to_f16)
        self.ups.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        self.stages.apply(convert_module_to_f32)
        self.ups.apply(convert_module_to_f32)

    def decode(self, z: sp.SparseTensor, guide_caches: List[dict]) -> sp.SparseTensor:
        h = self.from_latent(z).type(self.dtype)
        for level, stage in enumerate(self.stages):
            for block in stage:
                h = block(h)
            if level < 4:
                h = self.ups[level](h, guide_caches[-1 - level])
        h = h.type(z.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        out = self.output_layer(h)
        return out


class SparsePBRSCVAEModel(nn.Module):
    """Combined sparse SCVAE encoder/decoder for full 6-channel PBR reconstruction."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 6,
        encoder: Optional[dict] = None,
        decoder: Optional[dict] = None,
        use_fp16: bool = False,
        **kwargs,
    ):
        super().__init__()
        if kwargs:
            print(f"[SparsePBRSCVAEModel] ignored: {list(kwargs.keys())}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.use_fp16 = bool(use_fp16)

        enc_args = dict(encoder or {})
        enc_args.setdefault('in_channels', self.in_channels)
        dec_args = dict(decoder or {})
        dec_args.setdefault('out_channels', self.out_channels)
        enc_args['use_fp16'] = bool(use_fp16)
        dec_args['use_fp16'] = bool(use_fp16)
        self.encoder = SparsePBRSCVAEEncoder(**enc_args)
        self.decoder = SparsePBRSCVAEDecoder(**dec_args)
        n_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(
            f"[SparsePBRSCVAEModel] enc_channels={self.encoder.model_channels}, "
            f"latent={self.encoder.latent_channels}, dec_channels={self.decoder.model_channels}, "
            f"in={self.in_channels} out={self.out_channels}, params={n_params:.1f}M"
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @staticmethod
    def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return 0.5 * (mu.float().pow(2) + logvar.float().exp() - 1.0 - logvar.float()).mean()

    def forward(self, x: sp.SparseTensor, sample: bool = True, **kwargs):
        z, mu, logvar, caches = self.encoder.encode(x, sample_posterior=sample, return_raw=True)
        recon_t = self.decoder.decode(z, guide_caches=caches)
        recon = x.replace(recon_t.feats.type(x.dtype))
        return {
            "recon": recon,
            "mu": z.replace(mu),
            "logvar": z.replace(logvar),
            "z": z,
            "kl_loss": self.kl_loss(mu, logvar),
        }