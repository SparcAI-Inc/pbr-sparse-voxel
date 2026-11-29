"""体素 PBR 渲染工具 (对应 gpainter/dataset_toolkits/mesh2voxel.py 的渲染子集)。

仅保留 snapshot 离线渲染所需: feature npz 加载 + o_voxel 体素光栅化 + GT/Recon 对比图。
"""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw

DEFAULT_RESOLUTION = 512
DEFAULT_AABB = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]
ATTR_ORDER = ("base_color", "metallic", "roughness", "alpha")


def _import_o_voxel():
    try:
        import o_voxel
        return o_voxel
    except Exception as exc:
        raise RuntimeError("o_voxel not importable. Install the o_voxel extension first.") from exc


def _load_feature_npz(path: str):
    data = np.load(path)
    coords = torch.from_numpy(data["coord"].astype(np.int32))
    pbr_coords = torch.from_numpy(data["pbr_coord"].astype(np.int32)) if "pbr_coord" in data.files else coords
    attrs = {key: torch.from_numpy(data[key].astype(np.uint8)) for key in ATTR_ORDER}
    dual_vertices = torch.from_numpy(data["dual_vertices"].astype(np.uint8)).float() / 255.0
    packed_intersected = torch.from_numpy(data["intersected"].astype(np.uint8))
    intersected = torch.cat([
        packed_intersected % 2,
        packed_intersected // 2 % 2,
        packed_intersected // 4 % 2,
    ], dim=-1).bool()
    resolution = int(data["resolution"].item()) if "resolution" in data.files else DEFAULT_RESOLUTION
    aabb = data["aabb"].astype(np.float32) if "aabb" in data.files else np.asarray(DEFAULT_AABB, dtype=np.float32)
    return coords, dual_vertices, intersected, pbr_coords, attrs, resolution, aabb


def render_voxel_compare(
    gt_path: str,
    recon_path: str,
    output_path: str,
    resolution: Optional[int] = None,
    render_resolution: int = 512,
    ssaa: int = 2,
    num_views: int = 4,
    azimuths: Optional[List[float]] = None,
    radius: Optional[float] = None,
    elev: Optional[float] = None,
    fov: Optional[float] = None,
    up_axis: str = "-z",
    fit_to_bbox: bool = False,
    fit_fraction: float = 0.85,
    verbose: bool = True,
) -> str:
    """Render GT/reconstructed voxel PBR features with identical cameras."""
    default_azimuths, default_radius, default_elev, default_fov = _voxel_render_camera(num_views)
    azimuths = default_azimuths if azimuths is None else azimuths
    radius = default_radius if radius is None else float(radius)
    elev = default_elev if elev is None else float(elev)
    fov = default_fov if fov is None else float(fov)
    gt_images = _render_voxel_images(
        gt_path,
        resolution=resolution,
        render_resolution=render_resolution,
        ssaa=ssaa,
        num_views=num_views,
        azimuths=azimuths,
        radius=radius,
        elev=elev,
        fov=fov,
        up_axis=up_axis,
        fit_to_bbox=fit_to_bbox,
        fit_fraction=fit_fraction,
    )
    recon_images = _render_voxel_images(
        recon_path,
        resolution=resolution,
        render_resolution=render_resolution,
        ssaa=ssaa,
        num_views=num_views,
        azimuths=azimuths,
        radius=radius,
        elev=elev,
        fov=fov,
        up_axis=up_axis,
        fit_to_bbox=fit_to_bbox,
        fit_fraction=fit_fraction,
    )
    grid = _make_compare_grid(gt_images, recon_images)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(grid).save(output_path)
    if verbose:
        print(f"Saved GT/recon voxel comparison render: {output_path}")
    return output_path


def _voxel_render_camera(num_views: int):
    # Orbit cameras matching scripts/preview_toys4k_ovoxel_256.py: diagonal
    # azimuths, radius 1.9 and ~20 deg elevation keep unit-cube-normalized
    # assets fully in frame with a natural three-quarter view.
    if num_views == 4:
        azimuths = [45.0, 135.0, 225.0, 315.0]
    else:
        azimuths = [45.0 + i * 360.0 / max(num_views, 1) for i in range(num_views)]
    return azimuths, 1.9, 0.35, 45.24


# toys4k GLBs are mostly -Z up; keep this as the default so trainers that do
# not pass up_axis explicitly (e.g. already-running processes) render upright.
_UP_VECTORS = {
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
    "-y": (0.0, -1.0, 0.0),
    "-z": (0.0, 0.0, -1.0),
}


def _look_at(eye, up):
    """OpenCV-style world->camera extrinsics (camera looks along +Z)."""
    eye = np.asarray(eye, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    z = -eye
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    ext = np.eye(4, dtype=np.float32)
    ext[:3, :3] = R
    ext[:3, 3] = -R @ eye
    return torch.from_numpy(ext)


def _render_voxel_images(
    input_path: str,
    resolution: Optional[int],
    render_resolution: int,
    ssaa: int,
    num_views: int,
    azimuths: Optional[List[float]] = None,
    radius: float = 1.9,
    elev: float = 0.35,
    fov: float = 45.24,
    up_axis: str = "-z",
    fit_to_bbox: bool = False,
    fit_fraction: float = 0.85,
) -> List[np.ndarray]:
    o_voxel = _import_o_voxel()
    _, _, _, pbr_coords, attrs, npz_resolution, _ = _load_feature_npz(input_path)
    resolution = resolution or npz_resolution
    # Voxel centers (not corners), same as the preview renderer.
    position = (pbr_coords.float() + 0.5) / resolution - 0.5
    voxel_size = 1.0 / resolution
    if fit_to_bbox and pbr_coords.shape[0] > 0:
        bbox_min = position.amin(dim=0)
        bbox_max = position.amax(dim=0)
        center = (bbox_min + bbox_max) * 0.5
        extent = (bbox_max - bbox_min).amax().clamp(min=voxel_size)
        scale = extent / max(float(fit_fraction), 1e-6)
        position = (position - center) / scale
        voxel_size = voxel_size / float(scale.item())
    position = position.cuda()
    base_color = (attrs["base_color"].float() / 255.0).cuda()

    renderer = o_voxel.rasterize.VoxelRenderer(
        rendering_options={"resolution": render_resolution, "ssaa": ssaa}
    )
    images = []
    if azimuths is None:
        azimuths, radius, elev, fov = _voxel_render_camera(num_views)
    up_axis = str(up_axis).lower()
    if up_axis not in _UP_VECTORS:
        raise ValueError(f"up_axis must be one of {sorted(_UP_VECTORS)}, got {up_axis!r}.")
    up = np.asarray(_UP_VECTORS[up_axis], dtype=np.float64)
    focal = 0.5 / np.tan(np.radians(fov) / 2.0)
    intr = torch.tensor([[focal, 0, 0.5], [0, focal, 0.5], [0, 0, 1]],
                        dtype=torch.float32).cuda()
    for i in range(num_views):
        azim = np.radians(azimuths[i])
        horiz = np.array([np.cos(azim), np.sin(azim), 0.0])
        horiz -= up * np.dot(horiz, up)
        horiz /= np.linalg.norm(horiz)
        eye = radius * (horiz * np.cos(elev) + up * np.sin(elev))
        extr = _look_at(eye, up).cuda()
        output = renderer.render(
            position=position,
            attrs=base_color,
            voxel_size=voxel_size,
            extrinsics=extr,
            intrinsics=intr,
        )
        # Composite over a light background instead of raw black: matches the
        # preview renders and keeps dark assets readable.
        color = output.attr.permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        alpha = output.alpha.clamp(0, 1).cpu().numpy()[..., None]
        image = color * alpha + 0.92 * (1 - alpha)
        images.append((image * 255).clip(0, 255).astype(np.uint8))
    return images


def _make_compare_grid(gt_images, recon_images):
    if len(gt_images) != len(recon_images):
        raise ValueError("GT and recon image counts must match")
    if not gt_images:
        raise ValueError("No images to compare")
    h, w = gt_images[0].shape[:2]
    view_cols = 2 if len(gt_images) <= 4 else min(3, len(gt_images))
    view_rows = (len(gt_images) + view_cols - 1) // view_cols
    label_w = max(72, min(128, w // 4))
    divider = 2
    canvas = Image.new(
        "RGB",
        (label_w + view_cols * w, 2 * view_rows * h + divider),
        (255, 255, 255),
    )
    draw = ImageDraw.Draw(canvas)
    row_h = view_rows * h
    draw.text((16, row_h // 2 - 6), "GT", fill=(20, 20, 20))
    draw.text((16, row_h + divider + row_h // 2 - 6), "Recon", fill=(20, 20, 20))
    draw.line((0, row_h, label_w + view_cols * w, row_h), fill=(220, 220, 220), width=divider)
    for i, (gt, recon) in enumerate(zip(gt_images, recon_images)):
        r, c = divmod(i, view_cols)
        x = label_w + c * w
        canvas.paste(Image.fromarray(gt), (x, r * h))
        canvas.paste(Image.fromarray(recon), (x, row_h + divider + r * h))
    return np.asarray(canvas)