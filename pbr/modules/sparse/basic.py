"""最小化纯 PyTorch 稀疏张量基础设施 (对应 gpainter/modules/sparse/basic.py)。

去掉 spconv / torchsparse 后端依赖, 保留 attn conv / VAE 所需的全部接口:

- ``feats``  [T, C]  每个体素的特征
- ``coords`` [T, 4]  (batch_idx, x, y, z), 同一 batch 的数据必须连续存放
- ``shape``  [B, C]  batch 大小 + 特征通道
- ``layout`` List[slice] 每个 batch 在 feats/coords 中的区间
- ``replace`` 换特征(可选换坐标), 共享 spatial_cache (邻居配对等跨 block 复用)
"""
from __future__ import annotations

from typing import List, Optional

import torch

__all__ = ['SparseTensor']


class SparseTensor:
    """纯 PyTorch 稀疏张量 (无 spconv/torchsparse 后端)。"""

    def __init__(
        self,
        feats: torch.Tensor,
        coords: torch.Tensor,
        shape: Optional[torch.Size] = None,
        layout: Optional[List[slice]] = None,
        spatial_cache: Optional[dict] = None,
    ):
        assert feats.shape[0] == coords.shape[0], \
            f"feats/coords 数量不一致: {feats.shape} vs {coords.shape}"
        self._feats = feats
        self._coords = coords
        if shape is None:
            shape = torch.Size([int(coords[:, 0].max().item()) + 1, *feats.shape[1:]])
        if layout is None:
            seq_len = torch.bincount(coords[:, 0].long(), minlength=shape[0])
            offset = torch.cumsum(seq_len, dim=0)
            layout = [slice((offset[i] - seq_len[i]).item(), offset[i].item()) for i in range(shape[0])]
        self._shape = torch.Size(shape)
        self._layout = layout
        # spatial_cache 通过 replace() 共享引用传播, 用于缓存窗口划分 / RoPE 相位等
        self._spatial_cache = spatial_cache if spatial_cache is not None else {}

    # ── 基本属性 ──────────────────────────────────────────────
    @property
    def feats(self) -> torch.Tensor:
        return self._feats

    @feats.setter
    def feats(self, value: torch.Tensor):
        self._feats = value

    @property
    def coords(self) -> torch.Tensor:
        return self._coords

    @coords.setter
    def coords(self, value: torch.Tensor):
        self._coords = value

    @property
    def shape(self) -> torch.Size:
        return self._shape

    @property
    def layout(self) -> List[slice]:
        return self._layout

    @property
    def dtype(self):
        return self.feats.dtype

    @property
    def device(self):
        return self.feats.device

    # ── 变换 ─────────────────────────────────────────────────
    def replace(self, feats: torch.Tensor, coords: Optional[torch.Tensor] = None) -> 'SparseTensor':
        new_shape = torch.Size([self._shape[0], *feats.shape[1:]])
        return SparseTensor(
            feats, self._coords if coords is None else coords,
            new_shape, self._layout, self._spatial_cache,
        )

    def to(self, device=None, dtype=None, non_blocking: bool = False) -> 'SparseTensor':
        return self.replace(self.feats.to(device=device, dtype=dtype, non_blocking=non_blocking),
                            self.coords.to(device=device, non_blocking=non_blocking))

    def type(self, dtype) -> 'SparseTensor':
        return self.replace(self.feats.type(dtype))

    def cpu(self) -> 'SparseTensor':
        return self.to(device='cpu')

    def cuda(self) -> 'SparseTensor':
        return self.to(device='cuda')

    def half(self) -> 'SparseTensor':
        return self.replace(self.feats.half())

    def float(self) -> 'SparseTensor':
        return self.replace(self.feats.float())

    def detach(self) -> 'SparseTensor':
        return self.replace(self.feats.detach(), self.coords.detach())

    def reshape(self, *shape) -> 'SparseTensor':
        return self.replace(self.feats.reshape(self.feats.shape[0], *shape))

    def unbind(self, dim: int) -> List['SparseTensor']:
        assert dim != 0, "unbind(dim=0) 请按 batch 用 __getitem__"
        return [self.replace(f) for f in self.feats.unbind(dim)]

    def dense(self) -> torch.Tensor:
        """展成稠密张量 [B, X, Y, Z, C] (仅用于小规模可视化/调试)。"""
        xyz = self.coords[:, 1:].long()
        spatial = (xyz.max(dim=0).values + 1).tolist()
        out = self.feats.new_zeros(self._shape[0], *spatial, self.feats.shape[-1])
        b, x, y, z = self.coords[:, 0].long(), xyz[:, 0], xyz[:, 1], xyz[:, 2]
        out[b, x, y, z] = self.feats
        return out

    def __getitem__(self, idx) -> 'SparseTensor':
        if isinstance(idx, int):
            idx = [idx]
        elif isinstance(idx, slice):
            idx = range(*idx.indices(self._shape[0]))
        coords, feats = [], []
        for new_idx, old_idx in enumerate(idx):
            c = self.coords[self.layout[old_idx]].clone()
            c[:, 0] = new_idx
            coords.append(c)
            feats.append(self.feats[self.layout[old_idx]])
        return SparseTensor(torch.cat(feats, 0).contiguous(), torch.cat(coords, 0).contiguous())

    # ── 逐元素运算 (与标量/稠密张量/同坐标稀疏张量) ─────────────
    def __elemwise__(self, other, op):
        if isinstance(other, SparseTensor):
            other = other.feats
        elif (isinstance(other, torch.Tensor) and other.ndim >= 2
              and other.shape[0] == self._shape[0]
              and tuple(other.shape[1:]) == tuple(self.feats.shape[1:])):
            # dense [B, C...] 按 layout 广播到 token 维 (adaLN modulation 等)
            counts = torch.tensor([sl.stop - sl.start for sl in self.layout],
                                  device=other.device, dtype=torch.long)
            other = other.repeat_interleave(counts, dim=0)
        return self.replace(op(self.feats, other))

    def __add__(self, other):
        return self.__elemwise__(other, torch.add)

    def __radd__(self, other):
        return self.__elemwise__(other, torch.add)

    def __sub__(self, other):
        return self.__elemwise__(other, torch.sub)

    def __mul__(self, other):
        return self.__elemwise__(other, torch.mul)

    def __rmul__(self, other):
        return self.__elemwise__(other, torch.mul)

    def __truediv__(self, other):
        return self.__elemwise__(other, torch.div)

    def __neg__(self):
        return self.replace(-self.feats)

    # ── spatial cache (窗口划分 / RoPE 相位等跨 block 复用) ─────
    def register_spatial_cache(self, key, value) -> None:
        self._spatial_cache[key] = value

    def get_spatial_cache(self, key=None):
        if key is None:
            return self._spatial_cache
        return self._spatial_cache.get(key, None)

    def __repr__(self):
        return (f"SparseTensor(shape={tuple(self._shape)}, feats={tuple(self.feats.shape)}, "
                f"dtype={self.dtype}, device={self.device})")