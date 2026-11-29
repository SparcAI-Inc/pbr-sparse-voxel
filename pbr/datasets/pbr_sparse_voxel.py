"""Surface-only sparse PBR voxel dataset (对应 gpainter/datasets/pbr_sparse_voxel.py, 精简版)。

每个占据体素是一个 6 通道 token: [base_color_r, g, b, metallic, roughness, alpha]。
真实数据: 扫描 roots/*/blocks/*.npz (block_coords/masks/feats/resolution/grid_blocks)。
合成数据: SyntheticPBRSparseVoxelDataset 生成光滑函数特征, 供无真实数据时独立跑通训练。
"""

from __future__ import annotations

import glob
import math
import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch

from ..modules import sparse as sp

PBR_CHANNELS = 6
GRID_BLOCKS = 64
PBR_BLOCK_SIZE = 8
PBR_RESOLUTION = GRID_BLOCKS * PBR_BLOCK_SIZE


class PBRSparseVoxelDataset(torch.utils.data.Dataset):
    """Surface-only sparse PBR voxel dataset (native 512^3 sparse surface structure)."""

    value_range = (0, 1)

    def __init__(
        self,
        roots: Union[str, List[str]],
        *,
        block_dir: str = "blocks",
        max_voxels: int = 0,
        target_channels: int = 6,
        max_samples: int = 0,
        shuffle_voxels: bool = True,
        check_files_on_init: bool = True,
        **_: Any,
    ):
        super().__init__()
        self.roots = roots if isinstance(roots, list) else [r.strip() for r in roots.split(",") if r.strip()]
        self.block_dir = str(block_dir)
        self.max_voxels = int(max_voxels)
        self.target_channels = int(target_channels)
        self.shuffle_voxels = bool(shuffle_voxels)
        self.check_files_on_init = bool(check_files_on_init)
        if self.target_channels not in {0, 3, 6}:
            raise ValueError(f"target_channels must be 0, 3, or 6, got {target_channels}.")

        self.instances: List[str] = []
        for root in self.roots:
            paths = sorted(glob.glob(os.path.join(root, self.block_dir, "*.npz")))
            self.instances.extend(paths)
        if max_samples and max_samples > 0:
            self.instances = self.instances[: int(max_samples)]
        if not self.instances:
            raise FileNotFoundError(f"No block npz found under roots={self.roots}, block_dir={self.block_dir}")
        if self.check_files_on_init:
            self.loads = [self._estimate_load(path) for path in self.instances]
        else:
            self.loads = [1] * len(self.instances)

    def _estimate_load(self, path: str) -> int:
        try:
            with np.load(path) as data:
                return max(1, int(data["masks"].sum()))
        except Exception:
            return 1

    def __len__(self) -> int:
        return len(self.instances)

    def __str__(self) -> str:
        return (f"{self.__class__.__name__}\n  - Total instances: {len(self)}"
                f"\n  - Block dir: {self.block_dir}\n  - Max voxels: {self.max_voxels}")

    def _load_npz(self, path: str) -> Dict[str, np.ndarray]:
        with np.load(path) as data:
            block_coords = data["block_coords"].astype(np.int32)
            masks = data["masks"].astype(np.bool_)
            feats = data["feats"].astype(np.float32) / 255.0
            resolution = int(data["resolution"].item()) if "resolution" in data.files else PBR_RESOLUTION
            grid_blocks = int(data["grid_blocks"].item()) if "grid_blocks" in data.files else GRID_BLOCKS

        block_size = resolution // grid_blocks
        nz = np.argwhere(masks)
        if nz.size == 0:
            raise ValueError(f"Empty PBR sparse voxel sample: {path}")
        block_ids = nz[:, 0]
        local = nz[:, 1:4].astype(np.int32)
        coords = block_coords[block_ids].astype(np.int32) * block_size + local
        pbr = feats[block_ids, local[:, 0], local[:, 1], local[:, 2]].astype(np.float32)
        if self.target_channels > 0 and pbr.shape[-1] > self.target_channels:
            pbr = pbr[:, :self.target_channels]

        if self.max_voxels > 0 and coords.shape[0] > self.max_voxels:
            if self.shuffle_voxels:
                choice = np.random.choice(coords.shape[0], self.max_voxels, replace=False)
                choice.sort()
            else:
                choice = np.arange(self.max_voxels)
            coords = coords[choice]
            pbr = pbr[choice]

        return {
            "coords": coords.astype(np.int32),
            "pbr_feats": pbr.astype(np.float32),
            "resolution": np.array(resolution, dtype=np.int32),
        }

    def __getitem__(self, index: int) -> Dict[str, Any]:
        try:
            path = self.instances[index]
            pack = self._load_npz(path)
            pack["sha256"] = os.path.splitext(os.path.basename(path))[0]
            return pack
        except Exception as exc:
            print(f"[PBRSparseVoxelDataset] failed index={index}: {exc}")
            return self.__getitem__(np.random.randint(0, len(self)))

    @staticmethod
    def _pack_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        coords_parts = []
        feat_parts = []
        cond_parts = []
        layout = []
        sha256 = []
        resolutions = []
        start = 0
        for batch_idx, item in enumerate(batch):
            coords = torch.as_tensor(item["coords"], dtype=torch.int32)
            batch_col = torch.full((coords.shape[0], 1), batch_idx, dtype=torch.int32)
            coords_parts.append(torch.cat([batch_col, coords], dim=1))
            feat_parts.append(torch.as_tensor(item["pbr_feats"], dtype=torch.float32))
            layout.append(slice(start, start + coords.shape[0]))
            start += coords.shape[0]
            sha256.append(item.get("sha256", ""))
            resolutions.append(int(item.get("resolution", PBR_RESOLUTION)))
            cond = item.get("cond")
            if isinstance(cond, torch.Tensor):
                cond_parts.append(cond.float())
            elif cond is not None:
                cond_parts.append(torch.as_tensor(cond, dtype=torch.float32))

        coords = torch.cat(coords_parts, dim=0).contiguous()
        feats = torch.cat(feat_parts, dim=0).contiguous()
        x_0 = sp.SparseTensor(
            feats=feats,
            coords=coords,
            shape=torch.Size([len(batch), feats.shape[-1]]),
            layout=layout,
        )
        pack = {
            "x_0": x_0,
            "coords": coords,
            "layout": layout,
            "sha256": sha256,
            "resolution": resolutions,
        }
        if cond_parts:
            pack["cond"] = torch.stack(cond_parts, dim=0).contiguous()
        return pack

    @staticmethod
    def _balanced_collate(batch: List[Dict[str, Any]], split_size: int, pack_fn):
        sizes = [item["coords"].shape[0] for item in batch]
        order = sorted(range(len(batch)), key=lambda i: sizes[i], reverse=True)
        groups = [[] for _ in range(split_size)]
        loads = [0 for _ in range(split_size)]
        for idx in order:
            gid = min(range(split_size), key=lambda i: loads[i])
            groups[gid].append(batch[idx])
            loads[gid] += sizes[idx]
        return [pack_fn(group) for group in groups if group]

    @classmethod
    def collate_fn(cls, batch: List[Dict[str, Any]], split_size: Optional[int] = None):
        if split_size is None or split_size <= 1:
            return cls._pack_batch(batch)
        return cls._balanced_collate(batch, split_size, cls._pack_batch)


class SyntheticPBRSparseVoxelDataset(PBRSparseVoxelDataset):
    """合成稀疏体素数据: resolution³ 网格内随机取 num_voxels 个占据体素,
    6 通道特征取坐标的光滑函数 + 噪声 (使重建可学习)。resolution 须为 16 的倍数 (4 级 2x 下采样)。
    """

    def __init__(self, resolution: int = PBR_RESOLUTION, num_voxels: int = 4096,
                 target_channels: int = 6, max_samples: int = 1024, seed: int = 0, **_: Any):
        torch.utils.data.Dataset.__init__(self)
        assert resolution % 16 == 0, 'resolution 须为 16 的倍数 (4 级 2x 下采样)'
        self.resolution = int(resolution)
        self.num_voxels = min(int(num_voxels), resolution ** 3)
        self.target_channels = int(target_channels)
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.instances = list(range(self.max_samples))
        self.loads = [self.num_voxels] * len(self.instances)

    def __str__(self) -> str:
        return (f"{self.__class__.__name__}\n  - Total instances: {len(self)}"
                f"\n  - Resolution: {self.resolution}\n  - Voxels per sample: {self.num_voxels}")

    def __getitem__(self, index: int) -> Dict[str, Any]:
        g = torch.Generator().manual_seed(self.seed + index)
        R = self.resolution
        flat = torch.randperm(R ** 3, generator=g)[:self.num_voxels]
        xyz = torch.stack([flat // (R * R), (flat // R) % R, flat % R], dim=1)
        n = xyz.float() / R
        chans = []
        for c in range(self.target_channels):
            phase = c * math.pi / self.target_channels
            chans.append(torch.sin(2 * math.pi * (n[:, 0] + n[:, 1] + n[:, 2]) + phase))
        feats = torch.stack(chans, dim=1) + 0.05 * torch.randn(self.num_voxels, self.target_channels, generator=g)
        return {
            "coords": xyz.numpy().astype(np.int32),
            "pbr_feats": feats.numpy().astype(np.float32),
            "resolution": np.array(R, dtype=np.int32),
            "sha256": f"synthetic_{index:06d}",
        }