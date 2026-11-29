"""O-Voxel feature-npz PBR 数据集 (对应 gpainter/datasets/pbr_ovoxel.py 的精简版)。

优先读 root/metadata.csv (sha256,split,num_voxels,...) 按 split 选样本并直接取 loads;
无 metadata 时回退扫描 roots/{pbr_voxel_dir}/*.npz。
复用父类的 _pack_batch / collate_fn / __getitem__。
"""

from __future__ import annotations

import csv
import glob
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional, Union

import numpy as np
import torch

from .pbr_sparse_voxel import PBRSparseVoxelDataset

# 相对 root 一律相对项目根 (pbr 包的上一级) 解析, 与启动目录无关。
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class PBROVoxelDataset(PBRSparseVoxelDataset):
    """Non-block sparse PBR voxel dataset (o_voxel flexible dual grid 输出格式)。"""

    def __init__(
        self,
        roots: Union[str, List[str]],
        *,
        pbr_voxel_dir: str = "pbr_voxel_{resolution}",
        resolution: int = 256,
        split: Optional[str] = None,
        metadata_name: str = "metadata.csv",
        target_channels: int = 6,
        max_voxels: int = 0,
        max_samples: int = 0,
        exclude_prefixes: Union[str, List[str], None] = None,
        shuffle_voxels: bool = True,
        check_files_on_init: bool = True,
        index_workers: int = 16,
        **_: Any,
    ):
        torch.utils.data.Dataset.__init__(self)
        self.roots = roots if isinstance(roots, list) else [r.strip() for r in roots.split(",") if r.strip()]
        self.roots = [r if os.path.isabs(r) else os.path.normpath(os.path.join(_PROJECT_ROOT, r)) for r in self.roots]
        self.pbr_voxel_dir = str(pbr_voxel_dir).format(resolution=int(resolution))
        self.resolution = int(resolution)
        self.split = split
        self.metadata_name = str(metadata_name)
        self.target_channels = int(target_channels)
        self.max_voxels = int(max_voxels)
        self.max_samples = int(max_samples)
        self.shuffle_voxels = bool(shuffle_voxels)
        self.check_files_on_init = bool(check_files_on_init)
        if self.target_channels not in {0, 3, 6}:
            raise ValueError(f"target_channels must be 0, 3, or 6, got {target_channels}.")
        if isinstance(exclude_prefixes, str):
            exclude_prefixes = [p.strip() for p in exclude_prefixes.split(",") if p.strip()]
        self.exclude_prefixes = tuple(exclude_prefixes or ())

        self.instances: List[str] = []
        self.loads: List[int] = []
        excluded = 0
        for root in self.roots:
            metadata_path = os.path.join(root, self.metadata_name)
            if os.path.exists(metadata_path):
                # metadata 驱动: 按 split 选样本, loads 直接取 num_voxels (免扫描 npz)
                with open(metadata_path, newline="") as f:
                    rows = list(csv.DictReader(f))
                if self.split is not None:
                    rows = [row for row in rows if row.get("split", "train") == self.split]
                for row in rows:
                    sha = str(row["sha256"])
                    if any(sha.startswith(prefix) for prefix in self.exclude_prefixes):
                        excluded += 1
                        continue
                    path = os.path.join(root, self.pbr_voxel_dir, f"{sha}.npz")
                    if not os.path.exists(path):
                        continue
                    self.instances.append(path)
                    self.loads.append(max(1, int(row.get("num_voxels", 1))))
            else:
                # 无 metadata: 扫描 npz + 估计 loads
                paths = []
                for path in sorted(glob.glob(os.path.join(root, self.pbr_voxel_dir, "*.npz"))):
                    sha = os.path.splitext(os.path.basename(path))[0]
                    if any(sha.startswith(prefix) for prefix in self.exclude_prefixes):
                        excluded += 1
                        continue
                    paths.append(path)
                if self.check_files_on_init:
                    workers = max(1, int(index_workers))
                    if workers > 1 and len(paths) >= 128:
                        with ThreadPoolExecutor(max_workers=workers) as executor:
                            loads = list(executor.map(self._estimate_load, paths))
                    else:
                        loads = [self._estimate_load(path) for path in paths]
                else:
                    loads = [1] * len(paths)
                self.instances.extend(paths)
                self.loads.extend(loads)
        if self.max_samples and self.max_samples > 0:
            self.instances = self.instances[: int(self.max_samples)]
            self.loads = self.loads[: int(self.max_samples)]
        if not self.instances:
            raise FileNotFoundError(
                f"No o_voxel npz found under roots={self.roots}, dir={self.pbr_voxel_dir}, split={self.split}"
            )
        if excluded:
            print(f"[PBROVoxelDataset] excluded {excluded} samples by prefix filter")

    def __str__(self) -> str:
        return (f"{self.__class__.__name__}\n  - Total instances: {len(self)}"
                f"\n  - PBR voxel dir: {self.pbr_voxel_dir}\n  - Resolution: {self.resolution}"
                f"\n  - Split: {self.split}\n  - Max voxels: {self.max_voxels}")

    def _estimate_load(self, path: str) -> int:
        try:
            with np.load(path) as data:
                coord_key = "pbr_coord" if "pbr_coord" in data.files else "coord"
                return max(1, int(data[coord_key].shape[0]))
        except Exception:
            return 1

    def _load_npz(self, path: str):
        with np.load(path) as data:
            coord_key = "pbr_coord" if "pbr_coord" in data.files else "coord"
            coords = data[coord_key].astype(np.int32)
            if "pbr" in data.files:
                pbr = data["pbr"].astype(np.float32) / 255.0
            else:
                required = ["base_color", "metallic", "roughness", "alpha"]
                missing = [key for key in required if key not in data.files]
                if missing:
                    raise ValueError(f"Missing PBR fields: {missing}")
                pbr = np.concatenate([data[key].astype(np.float32) / 255.0 for key in required], axis=-1)
            resolution = int(data["resolution"].item()) if "resolution" in data.files else self.resolution
        if coords.shape[0] == 0:
            raise ValueError(f"Empty PBR o_voxel sample: {path}")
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