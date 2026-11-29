"""6-channel sparse PBR VAE trainers (对应 gpainter/trainers/flow_matching/pbr_sparse_voxel_pbr_vae.py)。

重建全部 6 个 PBR 通道 ``[base_color_r, base_color_g, base_color_b, metallic, roughness, alpha]``
(省去原版 RGB 3ch 中间层, 方法体与原版一致)。Patch trainer 在随机 3D 空间 patch 上训练,
snapshot 保持全体积, 并离线渲染 GT/Recon 对比图。
"""

from __future__ import annotations

import copy
import functools
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from easydict import EasyDict as edict
from torch.utils.data import DataLoader

from ...modules import sparse as sp
from ...datasets.pbr_sparse_voxel import PBR_RESOLUTION
from ...utils.data_utils import cycle, BalancedResumableSampler
from ..basic import BasicTrainer

PBR_CHANNELS = 6
RGB_CHANNELS = 3


class SparsePBRVoxelVAETrainer(BasicTrainer):
    """Sparse PBR VAE trainer that reconstructs all 6 PBR channels (not just RGB)."""

    def __init__(
        self,
        *args,
        kl_weight: float = 1e-6,
        recon_loss_type: str = "l1",
        render_resolution: int = 384,
        render_up_axis: str = "-z",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.kl_weight = float(kl_weight)
        self.recon_loss_type = str(recon_loss_type)
        self.render_resolution = int(render_resolution)
        self.render_up_axis = str(render_up_axis)
        print(f"[SparsePBRVoxelVAETrainer] recon_loss_type={self.recon_loss_type}, kl_weight={self.kl_weight}, render_up_axis={self.render_up_axis}")

    def prepare_dataloader(self, **kwargs):
        self.data_sampler = BalancedResumableSampler(
            self.dataset, shuffle=True, batch_size=self.batch_size_per_gpu,
        )
        num_gpus = max(torch.cuda.device_count(), 1)
        cores_per_gpu = max(1, (os.cpu_count() or 1) // num_gpus)
        env_workers = os.environ.get("GPAINTER_DATALOADER_WORKERS")
        num_workers = int(env_workers) if env_workers is not None else max(1, min(cores_per_gpu, 16))
        prefetch_factor = int(os.environ.get("GPAINTER_PREFETCH_FACTOR", "2"))
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            collate_fn=functools.partial(self.dataset.collate_fn, split_size=self.batch_split),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)

    @staticmethod
    def _rgb_sparse(x: sp.SparseTensor) -> sp.SparseTensor:
        # Keep every PBR channel instead of slicing to RGB.
        return x

    @staticmethod
    def _image_to_uint8(image: torch.Tensor) -> np.ndarray:
        image = image.detach().cpu().float().clamp(0, 1)
        if image.ndim == 3 and image.shape[0] in {1, 3, 4}:
            image = image[:3].permute(1, 2, 0)
        elif image.ndim == 3 and image.shape[-1] in {1, 3, 4}:
            image = image[..., :3]
        else:
            raise ValueError(f"Unsupported condition image shape: {tuple(image.shape)}")
        if image.shape[-1] == 1:
            image = image.expand(*image.shape[:-1], 3)
        return (image.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

    def training_losses(self, x_0=None, cond=None, **kwargs):
        assert x_0 is not None
        x_0 = self._rgb_sparse(x_0)
        terms = edict()

        out = self.training_models["denoiser"](x_0, sample=True)
        recon = out["recon"]
        residual = recon.feats - x_0.feats

        if self.recon_loss_type in {"l1", "mae"}:
            diff = torch.abs(residual)
        elif self.recon_loss_type in {"mse", "l2"}:
            diff = residual ** 2
        elif self.recon_loss_type in {"smooth_l1", "huber"}:
            diff = F.smooth_l1_loss(recon.feats, x_0.feats, reduction="none")
        else:
            raise ValueError(f"Unknown sparse PBR VAE recon_loss_type: {self.recon_loss_type}")

        per_sample = torch.stack([diff[sl].mean() for sl in x_0.layout])
        recon_loss = per_sample.mean()
        kl_loss = out["kl_loss"]
        terms["recon_loss"] = recon_loss
        terms["kl_loss"] = kl_loss
        terms["loss"] = recon_loss + self.kl_weight * kl_loss
        terms["surface_mse"] = torch.stack([(residual[sl] ** 2).mean() for sl in x_0.layout]).mean()
        with torch.no_grad():
            terms["surface_mse_base_color"] = (residual ** 2).mean()
            terms["target_std_base_color"] = x_0.feats.std()
            terms["recon_mean"] = recon.feats.mean()
            terms["recon_std"] = recon.feats.std()
            terms["latent_mu_abs_mean"] = out["mu"].feats.float().abs().mean()
            terms["latent_logvar_mean"] = out["logvar"].feats.float().mean()
        return terms, {}

    @torch.no_grad()
    def snapshot(self, suffix=None, num_samples=None, batch_size=1, steps=None, **kwargs):
        if suffix is None:
            suffix = f"step{self.step:07d}"
        if num_samples is None:
            num_samples = self.num_samples
        snapshot_dir = os.path.join(self.output_dir, "samples", suffix)
        details_dir = os.path.join(snapshot_dir, "details")
        if self.is_master:
            os.makedirs(details_dir, exist_ok=True)
            print(f"\n[Sparse PBR VAE Snapshot] Step {self.step}: {num_samples} reconstructions (6ch)")
        if self.world_size > 1:
            dist.barrier()

        model_states = {name: model.training for name, model in self.models.items()}
        for model in self.models.values():
            model.eval()

        try:
            snap_dataset = (
                self.test_dataset
                if getattr(self, "test_dataset", None) is not None
                else copy.deepcopy(self.dataset)
            )
            dataloader = DataLoader(
                snap_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0,
                collate_fn=getattr(snap_dataset, "collate_fn", None),
            )
            data_iter = iter(dataloader)
            samples_per_rank = int(np.ceil(num_samples / self.world_size))
            my_start = self.rank * samples_per_rank
            my_end = min(my_start + samples_per_rank, num_samples)
            my_count = max(0, my_end - my_start)
            model = getattr(self.models["denoiser"], "module", self.models["denoiser"])
            use_amp = hasattr(self, "accelerator") and self.accelerator.mixed_precision != "no"
            saved = 0
            while saved < my_count:
                try:
                    data = next(data_iter)
                except StopIteration:
                    data_iter = iter(dataloader)
                    data = next(data_iter)
                for key, value in list(data.items()):
                    if hasattr(value, "cuda"):
                        data[key] = value.cuda()
                x_0 = self._rgb_sparse(data.pop("x_0"))
                sha256_list = data.pop("sha256", None)
                data.pop("coords", None)
                data.pop("layout", None)
                resolutions = data.pop("resolution", None)
                cond_images = (
                    data.get("cond")
                    if isinstance(data.get("cond"), torch.Tensor) and data["cond"].ndim == 4
                    else None
                )

                with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                    out = model(x_0, sample=False)
                    recon = out["recon"]
                actual_batch = len(x_0.layout)
                for batch_index in range(min(actual_batch, my_count - saved)):
                    sl = x_0.layout[batch_index]
                    global_idx = my_start + saved
                    gt = x_0.feats[sl].detach().cpu().float().numpy()
                    pred = recon.feats[sl].detach().cpu().float().numpy()
                    gt_rgb = np.clip(gt[:, :RGB_CHANNELS], 0, 1).astype(np.float16)
                    pred_rgb = np.clip(pred[:, :RGB_CHANNELS], 0, 1).astype(np.float16)
                    # 逐样本真实分辨率 (渲染归一化依赖它, 不能写死 512)
                    sample_res = (
                        int(resolutions[batch_index])
                        if resolutions is not None and batch_index < len(resolutions)
                        else PBR_RESOLUTION
                    )
                    pack = {
                        "coords": x_0.coords[sl, 1:].detach().cpu().numpy().astype(np.uint16),
                        "gt_rgb": gt_rgb,
                        "pred_rgb": pred_rgb,
                        "gt_pbr": np.clip(gt, 0, 1).astype(np.float16),
                        "pred_pbr": np.clip(pred, 0, 1).astype(np.float16),
                        "resolution": np.array(sample_res, dtype=np.int32),
                    }
                    if sha256_list is not None and batch_index < len(sha256_list):
                        pack["sha256"] = np.array(str(sha256_list[batch_index]))
                    if cond_images is not None and batch_index < cond_images.shape[0]:
                        pack["cond_image"] = self._image_to_uint8(cond_images[batch_index])
                    np.savez_compressed(os.path.join(details_dir, f"sample_{global_idx:03d}.npz"), **pack)
                    saved += 1
            if self.world_size > 1:
                dist.barrier()
            if self.is_master:
                self._offline_render(snapshot_dir, num_samples, self.render_resolution, self.render_up_axis)
        finally:
            for name, model in self.models.items():
                model.train(model_states[name])

    @staticmethod
    def _offline_render(snapshot_dir: str, num_samples: int, render_resolution: int = 384, up_axis: str = "-z"):
        """Render saved surface-sparse PBR samples in a subprocess."""
        import subprocess
        import sys

        details_dir = os.path.join(snapshot_dir, "details")
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        script = f'''
import os, glob, sys, numpy as np, torch
sys.path.insert(0, "{project_root}")
from PIL import Image
from pbr.dataset_toolkits.mesh2voxel import DEFAULT_AABB, render_voxel_compare

def sparse_pbr_to_feature_npz(coords, pbr, output_path, resolution=512):
    coords = coords.astype(np.int32)
    attrs = (np.clip(pbr.astype(np.float32), 0.0, 1.0) * 255.0).round().clip(0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez_compressed(
        output_path,
        coord=coords.astype(np.uint16),
        pbr_coord=coords.astype(np.uint16),
        dual_vertices=np.zeros((len(coords), 3), dtype=np.uint8),
        intersected=np.zeros((len(coords), 1), dtype=np.uint8),
        base_color=attrs[:, :3],
        metallic=attrs[:, 3:4],
        roughness=attrs[:, 4:5],
        alpha=attrs[:, 5:6],
        resolution=np.array(resolution, dtype=np.int32),
        aabb=np.asarray(DEFAULT_AABB, dtype=np.float32),
    )
    return output_path

def simple_voxel_compare(gt_path, pred_path, output_path, resolution=512, image_size={int(render_resolution)}, max_points=200000):
    def load_points(path):
        data = np.load(path)
        return data["pbr_coord"].astype(np.float32), data["base_color"].astype(np.float32) / 255.0
    def render_views(coords, colors):
        if max_points > 0 and coords.shape[0] > max_points:
            idx = np.linspace(0, coords.shape[0] - 1, max_points).astype(np.int64)
            coords = coords[idx]
            colors = colors[idx]
        views = []
        for axes, depth_axis, depth_sign in [((0, 1), 2, -1), ((0, 1), 2, 1), ((1, 2), 0, -1), ((1, 2), 0, 1)]:
            image = np.zeros((image_size, image_size, 3), dtype=np.float32)
            px = np.clip((coords[:, axes[0]] * image_size / resolution).astype(np.int32), 0, image_size - 1)
            py = np.clip((coords[:, axes[1]] * image_size / resolution).astype(np.int32), 0, image_size - 1)
            z = depth_sign * coords[:, depth_axis]
            pix = py * image_size + px
            order = np.lexsort((z, pix))
            sorted_pix = pix[order]
            _, first = np.unique(sorted_pix, return_index=True)
            keep = order[first]
            image.reshape(-1, 3)[pix[keep]] = colors[keep]
            views.append((image * 255).clip(0, 255).astype(np.uint8))
        return views
    gt_coords, gt_colors = load_points(gt_path)
    pred_coords, pred_colors = load_points(pred_path)
    gt_views = render_views(gt_coords, gt_colors)
    pred_views = render_views(pred_coords, pred_colors)
    grid = Image.new("RGB", (image_size * 4, image_size * 2), (30, 30, 30))
    for i, arr in enumerate(gt_views):
        grid.paste(Image.fromarray(arr).convert("RGB"), (i * image_size, 0))
    for i, arr in enumerate(pred_views):
        grid.paste(Image.fromarray(arr).convert("RGB"), (i * image_size, image_size))
    grid.save(output_path, quality=90)

details = "{details_dir}"
rendered = 0
for npz_path in sorted(glob.glob(os.path.join(details, "sample_[0-9][0-9][0-9].npz")))[:{int(num_samples)}]:
    try:
        data = np.load(npz_path)
        coords = data["coords"].astype(np.int32)
        gt = data["gt_pbr"].astype(np.float32)
        pred = data["pred_pbr"].astype(np.float32)
        cond = data["cond_image"] if "cond_image" in data.files else None
        resolution = int(data["resolution"].item()) if "resolution" in data.files else 512
        base = os.path.splitext(os.path.basename(npz_path))[0]
        gt_npz = os.path.join(details, f"{{base}}_gt_voxel.npz")
        pred_npz = os.path.join(details, f"{{base}}_pred_voxel.npz")
        compare_jpg = os.path.join(details, f"{{base}}_compare.jpg")
        sparse_pbr_to_feature_npz(coords, gt, gt_npz, resolution=resolution)
        sparse_pbr_to_feature_npz(coords, pred, pred_npz, resolution=resolution)
        try:
            render_voxel_compare(gt_npz, pred_npz, compare_jpg, resolution=resolution, render_resolution={int(render_resolution)}, num_views=4, up_axis="{up_axis}", verbose=False)
        except Exception as render_error:
            print(f"  Voxel renderer failed for {{base}}, using projection fallback: {{render_error}}")
            simple_voxel_compare(gt_npz, pred_npz, compare_jpg, resolution=resolution, image_size={int(render_resolution)})
        # 将条件图拼到 compare 图左侧
        if cond is not None and os.path.exists(compare_jpg):
            try:
                cond_img = Image.fromarray(np.asarray(cond).astype(np.uint8)).convert("RGB")
                cmp = Image.open(compare_jpg).convert("RGB")
                cond_h = cmp.height
                cond_w = max(1, int(cond_img.width * cond_h / max(cond_img.height, 1)))
                cond_img = cond_img.resize((cond_w, cond_h), Image.Resampling.LANCZOS)
                combined = Image.new("RGB", (cond_w + cmp.width, cond_h), (30, 30, 30))
                combined.paste(cond_img, (0, 0))
                combined.paste(cmp, (cond_w, 0))
                combined.save(compare_jpg, quality=90)
            except Exception as cond_error:
                print(f"  Cond attach fail {{base}}: {{cond_error}}")
        rendered += 1
        print(f"  Rendered {{base}}")
    except Exception as exc:
        print(f"  Render fail {{npz_path}}: {{exc}}")
        torch.cuda.empty_cache()

imgs = []
for i in range({int(num_samples)}):
    path = os.path.join(details, f"sample_{{i:03d}}_compare.jpg")
    if os.path.exists(path):
        imgs.append(Image.open(path).convert("RGB"))
if imgs:
    for image in imgs:
        image.thumbnail((900, 900), Image.Resampling.LANCZOS)
    width, height = imgs[0].size
    cols = min(4, len(imgs))
    rows = (len(imgs) + cols - 1) // cols
    grid = Image.new("RGB", (width * cols, height * rows), (30, 30, 30))
    for i, image in enumerate(imgs):
        row, col = divmod(i, cols)
        grid.paste(image, (col * width, row * height))
    grid.save(os.path.join("{snapshot_dir}", "overview_compare.jpg"), quality=90)
    print(f"  Overview compare: {{len(imgs)}} samples")
print(f"  Rendered compare images: {{rendered}}")
'''
        try:
            result = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=600,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": os.environ.get("RENDER_GPU", os.environ.get("CUDA_VISIBLE_DEVICES", "0")),
                },
            )
            if result.stdout:
                print(result.stdout)
            if result.returncode != 0:
                print(f"  [Render subprocess] exit={result.returncode}")
                if result.stderr:
                    print(result.stderr[-500:])
        except subprocess.TimeoutExpired:
            print("  [Render subprocess] timed out (600s)")
        except Exception as exc:
            print(f"  [Render subprocess] error: {exc}")


class SparsePBRVoxelPatchVAETrainer(SparsePBRVoxelVAETrainer):
    """Train a 6-channel sparse PBR VAE on random 3D spatial patches; snapshot stays full-volume.

    Patch cropping uses a "random-voxel-center" strategy: pick a random occupied voxel
    and center the patch on it with a small random jitter.  This guarantees at least one
    voxel in the patch with zero retries, avoiding the expensive random-search loop.
    """

    def __init__(
        self,
        *args,
        patch_resolution: int = 128,
        full_resolution: int = PBR_RESOLUTION,
        patch_jitter_ratio: float = 0.25,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.patch_resolution = int(patch_resolution)
        self.full_resolution = int(full_resolution)
        self.patch_jitter_ratio = float(patch_jitter_ratio)
        if self.patch_resolution <= 0:
            raise ValueError(f"patch_resolution must be > 0, got {patch_resolution}.")
        if self.patch_resolution > self.full_resolution:
            raise ValueError(
                f"patch_resolution must be <= full_resolution ({self.full_resolution}), got {patch_resolution}."
            )
        if not 0.0 <= self.patch_jitter_ratio <= 1.0:
            raise ValueError(f"patch_jitter_ratio must be in [0, 1], got {patch_jitter_ratio}.")
        print(
            f"[SparsePBRVoxelPatchVAETrainer] patch_resolution={self.patch_resolution}, "
            f"full_resolution={self.full_resolution}, jitter_ratio={self.patch_jitter_ratio}"
        )

    def _crop_sparse_patch(self, x: sp.SparseTensor) -> sp.SparseTensor:
        coords_parts = []
        feats_parts = []
        layout = []
        offset = 0
        device = x.device
        max_start = max(0, self.full_resolution - self.patch_resolution)

        for batch_index, sample_slice in enumerate(x.layout):
            sample_coords = x.coords[sample_slice]
            sample_feats = x.feats[sample_slice]
            xyz = sample_coords[:, 1:].long()
            if xyz.shape[0] == 0:
                raise ValueError("Cannot crop sparse patch from an empty sparse sample.")

            # Pick a random occupied voxel, center the patch on it, then jitter
            center = xyz[torch.randint(0, xyz.shape[0], (1,), device=device)].squeeze(0)
            half = self.patch_resolution // 2
            jitter_range = max(1, int(half * self.patch_jitter_ratio))
            jitter = torch.randint(-jitter_range, jitter_range + 1, (3,), device=device)

            start = (center - half + jitter).clamp(min=0, max=max_start)
            end = start + self.patch_resolution
            keep = ((xyz >= start.view(1, 3)) & (xyz < end.view(1, 3))).all(dim=1)

            new_coords = sample_coords[keep].clone()
            new_coords[:, 0] = batch_index
            new_feats = sample_feats[keep].contiguous()
            coords_parts.append(new_coords.contiguous())
            feats_parts.append(new_feats)
            next_offset = offset + new_feats.shape[0]
            layout.append(slice(offset, next_offset))
            offset = next_offset

        coords = torch.cat(coords_parts, dim=0)
        feats = torch.cat(feats_parts, dim=0)
        shape = torch.Size([len(layout), *feats.shape[1:]])
        return sp.SparseTensor(feats=feats, coords=coords, shape=shape, layout=layout)

    def training_losses(self, x_0=None, cond=None, **kwargs):
        assert x_0 is not None
        x_0 = self._rgb_sparse(x_0)
        patch = self._crop_sparse_patch(x_0)
        terms, status = super().training_losses(x_0=patch, cond=cond, **kwargs)
        with torch.no_grad():
            terms["patch_tokens"] = torch.tensor(float(patch.feats.shape[0]), device=patch.device)
            terms["patch_tokens_per_sample"] = torch.tensor(
                float(patch.feats.shape[0]) / max(1, len(patch.layout)), device=patch.device
            )
        return terms, status

    @torch.no_grad()
    def snapshot(self, suffix=None, num_samples=None, batch_size=1, steps=None, **kwargs):
        SparsePBRVoxelVAETrainer.snapshot(
            self, suffix=suffix, num_samples=num_samples, batch_size=batch_size, **kwargs
        )