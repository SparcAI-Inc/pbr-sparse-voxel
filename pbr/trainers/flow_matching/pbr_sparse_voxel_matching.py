from __future__ import annotations

from typing import *
import functools
import os

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from easydict import EasyDict as edict
from torch.utils.data import DataLoader

from ...modules import sparse as sp
from ...pipelines import samplers
from ...utils.data_utils import cycle, BalancedResumableSampler
from .flow_matching import FlowMatchingTrainer
from .mixins.classifier_free_guidance import ClassifierFreeGuidanceMixin
from .mixins.image_conditioned import ImageConditionedMixin
from .mixins.dino_attnres_conditioned import DINOAttnResImageConditionedMixin

PBR_CHANNELS = 6
PBR_RESOLUTION = 512


class SparsePBRVoxelFlowTrainer(FlowMatchingTrainer):
    """Flow trainer for surface-only sparse 512^3 PBR voxel tokens."""

    def __init__(
        self,
        *args,
        noise_scale: float = 1.0,
        loss_type: str = "x0_l1",
        prediction_type: str = "x_pred",
        cond_noise_std: float = 0.0,
        snapshot_steps: int = 50,
        render_resolution: int = 384,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.noise_scale = float(noise_scale)
        self.loss_type = str(loss_type)
        self.prediction_type = str(prediction_type)
        self.cond_noise_std = float(cond_noise_std)
        self.snapshot_steps = int(snapshot_steps)
        self.render_resolution = int(render_resolution)
        print(f"[SparsePBRVoxelFlowTrainer] loss_type={self.loss_type}, prediction_type={self.prediction_type}, noise_scale={self.noise_scale}")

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
    def _expand_t(t: torch.Tensor, layout: List[slice], T: int) -> torch.Tensor:
        counts = torch.tensor([sl.stop - sl.start for sl in layout], device=t.device, dtype=torch.long)
        return t.repeat_interleave(counts).unsqueeze(1)

    def diffuse(self, x_0, t, noise=None):
        if isinstance(x_0, sp.SparseTensor):
            if noise is None:
                noise = x_0.replace(torch.randn_like(x_0.feats) * self.noise_scale)
            t_tok = self._expand_t(t, x_0.layout, x_0.feats.shape[0])
            x_t = t_tok * x_0.feats + (1.0 - t_tok) * noise.feats
            return x_0.replace(x_t)
        return super().diffuse(x_0, t, noise=noise)

    def training_losses(self, x_0=None, cond=None, **kwargs):
        assert x_0 is not None
        B = len(x_0.layout)
        T = x_0.feats.shape[0]
        device = x_0.device
        terms = edict()

        cond = self.get_cond(cond, **kwargs)
        if self.cond_noise_std > 0:
            cond = cond + self.cond_noise_std * torch.randn_like(cond)

        with torch.no_grad():
            noise = x_0.replace(self.noise_scale * torch.randn_like(x_0.feats))
            t = self.sample_t(B).to(device).float()
            x_t = self.diffuse(x_0, t, noise=noise)

        pred = self.training_models["denoiser"](x_t, t, cond)
        residual = pred.feats - x_0.feats
        t_tok = self._expand_t(t, x_0.layout, T)

        if self.loss_type in {"v_loss", "v_mse"}:
            diff = (residual / (1.0 - t_tok).clamp(min=0.05)) ** 2
        elif self.loss_type in {"v_l1", "v_mae"}:
            diff = torch.abs(residual / (1.0 - t_tok).clamp(min=0.05))
        elif self.loss_type in {"mse", "x0_mse", "x_loss", "x0_l2"}:
            diff = residual ** 2
        elif self.loss_type in {"smooth_l1", "x0_smooth_l1"}:
            diff = F.smooth_l1_loss(pred.feats, x_0.feats, reduction="none")
        elif self.loss_type in {"l1", "x0_l1"}:
            diff = torch.abs(residual)
        else:
            raise ValueError(f"Unknown sparse PBR loss_type: {self.loss_type}")

        per_sample = torch.stack([diff[sl].mean() for sl in x_0.layout])
        terms["flow_loss"] = per_sample.mean()
        terms["loss"] = terms["flow_loss"]
        terms["surface_mse"] = torch.stack([(residual[sl] ** 2).mean() for sl in x_0.layout]).mean()
        with torch.no_grad():
            sq = residual ** 2
            terms["surface_mse_base_color"] = sq[:, :3].mean()
            terms["surface_mse_metallic"] = sq[:, 3].mean()
            terms["surface_mse_roughness"] = sq[:, 4].mean()
            terms["surface_mse_alpha"] = sq[:, 5].mean()
            target = x_0.feats
            terms["target_std_base_color"] = target[:, :3].std()
            terms["target_std_metallic"] = target[:, 3].std()
            terms["target_std_roughness"] = target[:, 4].std()
            terms["target_std_alpha"] = target[:, 5].std()
            for lo, hi in [(0.0, 0.3), (0.3, 0.7), (0.7, 1.0)]:
                mask = (t >= lo) & (t < hi)
                if mask.any():
                    terms[f"loss_t{lo:.1f}_{hi:.1f}"] = per_sample[mask].mean()
        return terms, {}

    @torch.no_grad()
    def snapshot(self, suffix=None, num_samples=None, batch_size=1, steps=None, cfg_strength=1.5, cfg_interval=(0.0, 1.0), **kwargs):
        if suffix is None:
            suffix = f"step{self.step:07d}"
        if num_samples is None:
            num_samples = self.num_samples
        if steps is None:
            steps = self.snapshot_steps
        snapshot_dir = os.path.join(self.output_dir, "samples", suffix)
        details_dir = os.path.join(snapshot_dir, "details")
        if self.is_master:
            os.makedirs(details_dir, exist_ok=True)
            print(f"\n[Sparse PBR Snapshot] Step {self.step}: {num_samples} samples per split")
        if self.world_size > 1:
            dist.barrier()

        model_states = {name: model.training for name, model in self.models.items()}
        for model in self.models.values():
            model.eval()

        try:
            # test 与 train 各采 num_samples 个 (无 test_dataset 时仅 train)
            sources = []
            test_ds = getattr(self, "test_dataset", None)
            if test_ds is not None:
                sources.append(("test", test_ds))
            sources.append(("train", self.dataset))
            samples_per_rank = int(np.ceil(num_samples / self.world_size))
            my_start = self.rank * samples_per_rank
            my_end = min(my_start + samples_per_rank, num_samples)
            my_count = max(0, my_end - my_start)
            sampler = self.get_sampler()
            model = getattr(self.models["denoiser"], "module", self.models["denoiser"])
            use_amp = hasattr(self, "accelerator") and self.accelerator.mixed_precision != "no"
            for split_idx, (split_name, snap_dataset) in enumerate(sources):
                dataloader = DataLoader(snap_dataset, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=getattr(snap_dataset, "collate_fn", None))
                data_iter = iter(dataloader)
                split_offset = split_idx * num_samples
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
                    x_0 = data.pop("x_0")
                    sha256_list = data.pop("sha256", None)
                    resolutions = data.pop("resolution", None)
                    cond_imgs = data.get("cond")
                    data.pop("coords", None)
                    data.pop("layout", None)
                    noise = x_0.replace(self.noise_scale * torch.randn_like(x_0.feats))
                    args = self.get_inference_cond(**data)
                    with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                        res = sampler.sample(
                            model,
                            noise=noise,
                            **args,
                            steps=steps,
                            cfg_strength=cfg_strength,
                            cfg_interval=cfg_interval,
                            use_heun=False,
                            verbose=False,
                        )
                        pred = res.samples
                    actual_batch = len(x_0.layout)
                    for b in range(min(actual_batch, my_count - saved)):
                        sl = x_0.layout[b]
                        global_idx = split_offset + my_start + saved
                        sample_res = int(resolutions[b]) if resolutions is not None and b < len(resolutions) else PBR_RESOLUTION
                        pack = {
                            "coords": x_0.coords[sl, 1:].detach().cpu().numpy().astype(np.uint16),
                            "gt_pbr": np.clip(x_0.feats[sl].detach().cpu().float().numpy(), 0, 1).astype(np.float16),
                            "pred_pbr": np.clip(pred.feats[sl].detach().cpu().float().numpy(), 0, 1).astype(np.float16),
                            "resolution": np.array(sample_res, dtype=np.int32),
                            "split": np.array(split_name),
                        }
                        if sha256_list is not None and b < len(sha256_list):
                            pack["sha256"] = np.array(str(sha256_list[b]))
                        # 条件图存 uint8 (多视角沿宽拼接), 渲染时拼到 compare 图左侧
                        if cond_imgs is not None:
                            c = cond_imgs[b].detach().cpu().float().clamp(0, 1)
                            views = (c.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
                            pack["cond_image"] = np.concatenate(list(views), axis=1)
                        np.savez_compressed(os.path.join(details_dir, f"sample_{global_idx:03d}.npz"), **pack)
                        saved += 1
            if self.world_size > 1:
                dist.barrier()
            if self.is_master:
                self._offline_render(snapshot_dir, num_samples * len(sources), self.render_resolution)
        finally:
            for name, model in self.models.items():
                model.train(model_states[name])

    @staticmethod
    def _offline_render(snapshot_dir: str, num_samples: int, render_resolution: int = 384):
        """Render saved surface-sparse PBR samples in a subprocess."""
        import subprocess
        import sys

        details_dir = os.path.join(snapshot_dir, "details")
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        script = f'''
import os, glob, sys, numpy as np, torch
sys.path.insert(0, "{project_root}")
from PIL import Image, ImageDraw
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
        split = str(data["split"]) if "split" in data.files else ""
        sha = str(data["sha256"])[:8] if "sha256" in data.files else ""
        gt_npz = os.path.join(details, f"{{base}}_gt_voxel.npz")
        pred_npz = os.path.join(details, f"{{base}}_pred_voxel.npz")
        compare_jpg = os.path.join(details, f"{{base}}_compare.jpg")
        sparse_pbr_to_feature_npz(coords, gt, gt_npz, resolution=resolution)
        sparse_pbr_to_feature_npz(coords, pred, pred_npz, resolution=resolution)
        try:
            render_voxel_compare(gt_npz, pred_npz, compare_jpg, resolution=resolution, render_resolution={int(render_resolution)}, num_views=4, verbose=False)
        except Exception as render_error:
            print(f"  Voxel renderer failed for {{base}}, using projection fallback: {{render_error}}")
            simple_voxel_compare(gt_npz, pred_npz, compare_jpg, resolution=resolution, image_size={int(render_resolution)})
        # 标注 split/sha, 便于区分 train/test 与定位 case
        if os.path.exists(compare_jpg):
            try:
                labeled = Image.open(compare_jpg).convert("RGB")
                draw = ImageDraw.Draw(labeled)
                draw.text((8, 8), f"{{base}} [{{split}}] {{sha}}", fill=(255, 255, 0))
                labeled.save(compare_jpg, quality=90)
            except Exception:
                pass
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
for path in sorted(glob.glob(os.path.join(details, "sample_[0-9][0-9][0-9]_compare.jpg"))):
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


class SparsePBRVoxelFlowCFGTrainer(ClassifierFreeGuidanceMixin, SparsePBRVoxelFlowTrainer):
    pass


class ImageConditionedSparsePBRVoxelFlowCFGTrainer(ImageConditionedMixin, SparsePBRVoxelFlowCFGTrainer):
    def get_sampler(self, **kwargs):
        return samplers.FlowGuidanceIntervalSampler(**kwargs)


class DINOAttnResImageConditionedSparsePBRVoxelFlowCFGTrainer(
    DINOAttnResImageConditionedMixin, SparsePBRVoxelFlowCFGTrainer,
):
    def get_sampler(self, **kwargs):
        return samplers.FlowGuidanceIntervalSampler(**kwargs)


class MultiViewImageConditionedMixin:
    """多视角条件: [B, V, 3, H, W] 逐视角过 DINOv2, patch token 沿序列维拼接直注
    (无 attn_res 融合), 输出 [B, V*L, C]。"""

    def encode_image(self, image):
        if isinstance(image, torch.Tensor) and image.ndim == 5:
            batch_size, num_views = image.shape[:2]
            flat_image = image.flatten(0, 1).contiguous()
            flat_cond = super().encode_image(flat_image)
            return flat_cond.reshape(batch_size, num_views * flat_cond.shape[1], flat_cond.shape[2]).contiguous()
        return super().encode_image(image)


class MultiViewImageConditionedSparsePBRVoxelFlowCFGTrainer(
    MultiViewImageConditionedMixin, ImageConditionedSparsePBRVoxelFlowCFGTrainer,
):
    pass