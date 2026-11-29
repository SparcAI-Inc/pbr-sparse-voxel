"""多视角图像条件 O-Voxel PBR 数据集 (移植自 gpainter/datasets/pbr_ovoxel_multiview.py)。

适配 pbr 精简版 PBROVoxelDataset (instances 为 npz 全路径):
- init 后按 root/renders_cond/<sha>/transforms.json 存在性过滤实例;
- __getitem__ 按 transforms.json frames 随机取 num_cond_views 视角,
  RGBA 读图 -> alpha 非零 bbox 裁紧 (1.2x) -> resize image_size -> rgb*alpha 背景置零;
- cond: [V, 3, image_size, image_size], collate 后 [B, V, 3, H, W]。
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Union

import numpy as np
import torch
from PIL import Image

from .pbr_ovoxel import PBROVoxelDataset


class MultiViewImageConditionedMixin:
    image_root_name = "renders_cond"

    def __init__(self, roots, *, image_size=518, image_root_name=None, num_cond_views: int = 4, **kwargs):
        self.image_size = int(image_size)
        self.num_cond_views = int(num_cond_views)
        if self.num_cond_views <= 0:
            raise ValueError(f"num_cond_views must be > 0, got {num_cond_views}.")
        if image_root_name is not None:
            self.image_root_name = image_root_name
        super().__init__(roots, **kwargs)
        # 精简版无 filter_metadata: init 后按 transforms.json 存在性过滤
        kept: List[str] = []
        kept_loads: List[int] = []
        for path, load in zip(self.instances, self.loads):
            root = os.path.dirname(os.path.dirname(path))
            sha = os.path.splitext(os.path.basename(path))[0]
            if os.path.exists(os.path.join(root, self.image_root_name, sha, "transforms.json")):
                kept.append(path)
                kept_loads.append(load)
        n_drop = len(self.instances) - len(kept)
        self.instances, self.loads = kept, kept_loads
        if n_drop:
            print(f"[MultiViewImageConditionedMixin] dropped {n_drop} samples without transforms.json")
        if not self.instances:
            raise FileNotFoundError(f"No sample with {self.image_root_name}/<sha>/transforms.json under roots={self.roots}")

    @staticmethod
    def _load_and_crop_rgba(image_path: str, image_size: int) -> torch.Tensor:
        image = Image.open(image_path).convert("RGBA")
        alpha = np.array(image.getchannel(3))
        nz = np.array(alpha).nonzero()
        if nz[0].size == 0:
            h, w = alpha.shape
            bbox = [0, 0, w - 1, h - 1]
        else:
            bbox = [nz[1].min(), nz[0].min(), nz[1].max(), nz[0].max()]
        center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        hsize = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 2
        aug_hsize = hsize * 1.2
        aug_bbox = [
            int(center[0] - aug_hsize),
            int(center[1] - aug_hsize),
            int(center[0] + aug_hsize),
            int(center[1] + aug_hsize),
        ]
        image = image.crop(aug_bbox)
        image = image.resize((image_size, image_size), Image.Resampling.LANCZOS)
        alpha = image.getchannel(3)
        image = image.convert("RGB")
        image = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255.0
        alpha = torch.tensor(np.array(alpha)).float() / 255.0
        return image * alpha.unsqueeze(0)

    def _cond_image_root(self, sha: str) -> str:
        for root in self.roots:
            image_root = os.path.join(root, self.image_root_name, sha)
            if os.path.exists(os.path.join(image_root, "transforms.json")):
                return image_root
        raise FileNotFoundError(f"{self.image_root_name}/{sha}/transforms.json not found under roots={self.roots}")

    def __getitem__(self, index: int) -> Dict[str, Any]:
        pack = super().__getitem__(index)
        # 用 pack 内 sha256 (基类失败重试可能换样本), 而非 instances[index]
        image_root = self._cond_image_root(pack["sha256"])
        with open(os.path.join(image_root, "transforms.json")) as f:
            metadata = json.load(f)
        frames = metadata["frames"]
        n_views = len(frames)
        if n_views <= 0:
            raise ValueError(f"No condition views found in {image_root}/transforms.json")
        replace = n_views < self.num_cond_views
        view_indices = np.random.choice(n_views, size=self.num_cond_views, replace=replace)
        images = []
        for view_index in view_indices:
            frame = frames[int(view_index)]
            image_path = os.path.join(image_root, frame["file_path"])
            images.append(self._load_and_crop_rgba(image_path, self.image_size))
        pack["cond"] = torch.stack(images, dim=0).contiguous()
        return pack


class MultiViewImageConditionedPBROVoxelDataset(MultiViewImageConditionedMixin, PBROVoxelDataset):
    image_root_name = "renders_cond"


__all__ = ["MultiViewImageConditionedPBROVoxelDataset"]