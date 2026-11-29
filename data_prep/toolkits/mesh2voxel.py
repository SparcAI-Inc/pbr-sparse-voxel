"""GLB <-> sparse O-Voxel PBR features (TRELLIS.2-aligned).

Pipeline:
    encode:       GLB -> NPZ (geometry + PBR voxels)
    decode:       NPZ -> GLB (mesh extraction + texture baking)
    render_voxel: NPZ -> image (direct voxel rasterization)
    render_mesh:  GLB -> image (PBR-shaded mesh rendering)
    roundtrip:    encode -> decode -> render

Reference: TRELLIS.2/o-voxel/examples/{mesh2ovox,ovox2glb,render_ovox}.py
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import types
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

DEFAULT_RESOLUTION = 512
DEFAULT_AABB = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]
ATTR_ORDER = ("base_color", "metallic", "roughness", "alpha")
DEFAULT_BLENDER_PATH = "/mnt/pfs/users/xuyizhao/tools/blender-4.5.1-linux-x64/blender"


# ===================== o-voxel import =====================

def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _ensure_project_root_on_path() -> None:
    root = _project_root()
    if root not in sys.path:
        sys.path.insert(0, root)


def _vendor_ovoxel_path() -> str:
    return os.path.join(_project_root(), "third_party", "o-voxel")


def _import_o_voxel():
    vendor = _vendor_ovoxel_path()
    _ensure_project_root_on_path()
    try:
        import o_voxel
        return o_voxel
    except Exception:
        if os.path.isdir(vendor) and vendor not in sys.path:
            sys.path.insert(0, vendor)
        try:
            import o_voxel
            return o_voxel
        except Exception as exc:
            raise RuntimeError(f"o_voxel not importable. Install: pip install {vendor}") from exc


# ===================== Blender helpers =====================

def _blender_script_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender_script")


def _resolve_blender_path(blender_path: Optional[str] = None) -> str:
    candidates = [
        blender_path,
        os.environ.get("BLENDER_PATH"),
        DEFAULT_BLENDER_PATH,
        os.path.join(_project_root(), "..", "tools", "blender-4.5.1-linux-x64", "blender"),
        "/usr/local/bin/blender",
        "/tmp/blender-4.5.1-linux-x64/blender",
        shutil.which("blender"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    raise RuntimeError(
        f"Blender not found. Set BLENDER_PATH or pass --blender_path. Expected cluster path: {DEFAULT_BLENDER_PATH}"
    )


_BLENDER_PILLOW_READY: set = set()


def _ensure_blender_pillow(blender_path: str, verbose: bool) -> None:
    if blender_path in _BLENDER_PILLOW_READY:
        return
    script = os.path.join(_blender_script_dir(), "install_pillow.py")
    if not os.path.exists(script):
        raise FileNotFoundError(f"Missing Blender helper: {script}")
    proc = subprocess.run(
        [blender_path, "-b", "--python", script],
        stdout=None if verbose else subprocess.PIPE,
        stderr=None if verbose else subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        detail = "" if verbose else f"\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        raise RuntimeError(f"Failed to install Pillow into Blender Python.{detail}")
    _BLENDER_PILLOW_READY.add(blender_path)


def _dump_with_blender(
    input_path: str,
    script_name: str,
    blender_path: Optional[str] = None,
    install_pillow: bool = False,
    verbose: bool = True,
):
    blender = _resolve_blender_path(blender_path)
    if install_pillow:
        _ensure_blender_pillow(blender, verbose=verbose)
    script = os.path.join(_blender_script_dir(), script_name)
    if not os.path.exists(script):
        raise FileNotFoundError(f"Missing Blender script: {script}")
    with tempfile.TemporaryDirectory() as tmp_dir:
        dump_path = os.path.join(
            tmp_dir,
            f"{hashlib.sha256(os.path.abspath(input_path).encode()).hexdigest()}.pickle",
        )
        args = [blender, "-b", "-P", script, "--",
                "--object", os.path.expanduser(input_path),
                "--output_path", dump_path]
        if input_path.lower().endswith(".blend"):
            args.insert(1, input_path)
        proc = subprocess.run(
            args,
            stdout=None if verbose else subprocess.PIPE,
            stderr=None if verbose else subprocess.PIPE,
            text=True,
        )
        if proc.returncode != 0 or not os.path.exists(dump_path):
            error = ""
            error_path = dump_path + "_error.txt"
            if os.path.exists(error_path):
                with open(error_path) as f:
                    error = f.read()
            detail = "" if verbose else f"\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            raise RuntimeError(f"Blender dump failed ({script_name}). {error}{detail}")
        with open(dump_path, "rb") as f:
            return pickle.load(f)


# ===================== Dump preparation =====================

def _prepare_mesh_dump(dump) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, float, np.ndarray]:
    vertices_parts, faces_parts = [], []
    start = 0
    for obj in dump["objects"]:
        if obj["vertices"].size == 0 or obj["faces"].size == 0:
            continue
        vertices_parts.append(obj["vertices"])
        faces_parts.append(obj["faces"] + start)
        start += len(obj["vertices"])
    if not vertices_parts:
        raise ValueError("Blender mesh dump contains no geometry")
    vertices = torch.from_numpy(np.concatenate(vertices_parts, axis=0)).float()
    faces = torch.from_numpy(np.concatenate(faces_parts, axis=0)).long()
    vertices_min = vertices.min(dim=0).values
    vertices_max = vertices.max(dim=0).values
    center = (vertices_min + vertices_max) / 2
    scale = 0.99999 / (vertices_max - vertices_min).max()
    vertices = (vertices - center) * scale
    assert torch.all(vertices >= -0.5) and torch.all(vertices <= 0.5)
    bounds = torch.stack([vertices_min, vertices_max], dim=0).numpy().astype(np.float32)
    return vertices, faces, center.numpy().astype(np.float32), float(scale), bounds


def _prepare_pbr_dump(dump):
    dump = copy.deepcopy(dump)
    for mat in dump["materials"]:
        if mat["alphaTexture"] is not None and mat["alphaMode"] == "OPAQUE":
            mat["alphaMode"] = "BLEND"
    dump["materials"].append({
        "baseColorFactor": [0.8, 0.8, 0.8],
        "alphaFactor": 1.0,
        "metallicFactor": 0.0,
        "roughnessFactor": 0.5,
        "alphaMode": "OPAQUE",
        "alphaCutoff": 0.5,
        "baseColorTexture": None,
        "alphaTexture": None,
        "metallicTexture": None,
        "roughnessTexture": None,
    })
    dump["objects"] = [
        obj for obj in dump["objects"]
        if obj["vertices"].size != 0 and obj["faces"].size != 0
    ]
    if not dump["objects"]:
        raise ValueError("Blender PBR dump contains no geometry")
    vertices = torch.from_numpy(
        np.concatenate([obj["vertices"] for obj in dump["objects"]], axis=0)
    ).float()
    vertices_min = vertices.min(dim=0).values
    vertices_max = vertices.max(dim=0).values
    center = (vertices_min + vertices_max) / 2
    scale = 0.99999 / (vertices_max - vertices_min).max()
    default_mat = len(dump["materials"]) - 1
    for obj in dump["objects"]:
        obj["vertices"] = ((torch.from_numpy(obj["vertices"]).float() - center) * scale).numpy()
        obj["mat_ids"][obj["mat_ids"] == -1] = default_mat
        assert np.all(obj["mat_ids"] >= 0)
        assert np.all(obj["vertices"] >= -0.5) and np.all(obj["vertices"] <= 0.5)
    return dump


def _sort_by_seq(o_voxel, coords: torch.Tensor, *values: torch.Tensor):
    seq = o_voxel.serialize.encode_seq(coords.cpu())
    order = torch.argsort(seq)
    return (coords[order], *(v[order] for v in values))


# ===================== NPZ I/O =====================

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


# ===================== Encode / Decode =====================

def encode(
    input_path: str,
    output_path: str,
    resolution: int = DEFAULT_RESOLUTION,
    compress: bool = True,
    blender_path: Optional[str] = None,
    install_blender_pillow: bool = True,
    keep_dumps: bool = False,
    dump_dir: Optional[str] = None,
    verbose: bool = True,
) -> str:
    del keep_dumps, dump_dir
    o_voxel = _import_o_voxel()
    t0 = time.time()

    if verbose:
        print(f"Encoding {input_path} -> {output_path} @ {resolution}")

    source_sha = hashlib.sha256(open(input_path, "rb").read()).hexdigest()
    mesh_dump = _dump_with_blender(
        input_path,
        "dump_mesh.py",
        blender_path=blender_path,
        install_pillow=False,
        verbose=verbose,
    )
    vertices, faces, mesh_center, mesh_scale, mesh_bounds = _prepare_mesh_dump(mesh_dump)
    coords, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices,
        faces,
        grid_size=resolution,
        aabb=DEFAULT_AABB,
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1e-2,
        timing=verbose,
    )
    coords, dual_vertices, intersected = _sort_by_seq(
        o_voxel, coords.cpu(), dual_vertices.cpu(), intersected.cpu()
    )
    dual_local = dual_vertices.float() * float(resolution) - coords.float()
    dual_local = torch.clamp(dual_local, 0.0, 1.0)
    dual_u8 = torch.clamp(torch.round(dual_local * 255.0), 0, 255).to(torch.uint8)
    intersected_u8 = (
        intersected[:, 0:1].to(torch.uint8)
        + 2 * intersected[:, 1:2].to(torch.uint8)
        + 4 * intersected[:, 2:3].to(torch.uint8)
    )

    pbr_dump = _dump_with_blender(
        input_path,
        "dump_pbr.py",
        blender_path=blender_path,
        install_pillow=install_blender_pillow,
        verbose=verbose,
    )
    pbr_dump = _prepare_pbr_dump(pbr_dump)
    pbr_coords, attrs = o_voxel.convert.blender_dump_to_volumetric_attr(
        pbr_dump,
        grid_size=resolution,
        aabb=DEFAULT_AABB,
        mip_level_offset=0.0,
        verbose=False,
        timing=verbose,
    )
    attrs = {key: attrs[key].cpu().to(torch.uint8) for key in ATTR_ORDER}
    sorted_pbr = _sort_by_seq(o_voxel, pbr_coords.cpu(), *(attrs[key] for key in ATTR_ORDER))
    pbr_coords = sorted_pbr[0]
    attrs = {key: value for key, value in zip(ATTR_ORDER, sorted_pbr[1:])}

    pack = {
        "coord": coords.numpy().astype(np.uint16),
        "dual_vertices": dual_u8.numpy(),
        "intersected": intersected_u8.numpy(),
        "pbr_coord": pbr_coords.numpy().astype(np.uint16),
        "base_color": attrs["base_color"].numpy(),
        "metallic": attrs["metallic"].numpy(),
        "roughness": attrs["roughness"].numpy(),
        "alpha": attrs["alpha"].numpy(),
        "resolution": np.array(resolution, dtype=np.int32),
        "aabb": np.asarray(DEFAULT_AABB, dtype=np.float32),
        "normalization_center": mesh_center.astype(np.float32),
        "normalization_scale": np.array(mesh_scale, dtype=np.float32),
        "source_bounds": mesh_bounds.astype(np.float32),
        "source_sha256": np.array(source_sha),
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if compress:
        np.savez_compressed(output_path, **pack)
    else:
        np.savez(output_path, **pack)
    if verbose:
        print(f"Saved {output_path} ({time.time() - t0:.1f}s)")
    return output_path


def decode(
    input_path: str,
    output_path: str,
    resolution: Optional[int] = None,
    decimation_target: int = 200000,
    texture_size: int = 2048,
    remesh: bool = False,
    verbose: bool = True,
) -> str:
    o_voxel = _import_o_voxel()
    coords, dual_vertices, intersected, pbr_coords, attrs, npz_resolution, aabb = _load_feature_npz(input_path)
    resolution = resolution or npz_resolution
    rec_verts, rec_faces = o_voxel.convert.flexible_dual_grid_to_mesh(
        coords.cuda(),
        dual_vertices.cuda(),
        intersected.cuda(),
        split_weight=None,
        grid_size=resolution,
        aabb=aabb,
    )
    attr_volume = torch.cat([attrs[key].cuda() for key in ATTR_ORDER], dim=-1).float() / 255.0
    attr_layout = {
        "base_color": slice(0, 3),
        "metallic": slice(3, 4),
        "roughness": slice(4, 5),
        "alpha": slice(5, 6),
    }
    mesh = o_voxel.postprocess.to_glb(
        vertices=rec_verts,
        faces=rec_faces,
        attr_volume=attr_volume,
        coords=pbr_coords.cuda(),
        attr_layout=attr_layout,
        grid_size=resolution,
        aabb=aabb,
        decimation_target=decimation_target,
        texture_size=texture_size,
        remesh=remesh,
        verbose=verbose,
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    mesh.export(output_path)
    if verbose:
        print(f"Saved {output_path}")
    return output_path


# ===================== Rendering =====================

def render_voxel(
    input_path: str,
    output_path: str,
    resolution: Optional[int] = None,
    render_resolution: int = 512,
    ssaa: int = 2,
    num_views: int = 4,
    verbose: bool = True,
) -> str:
    """Render voxel features directly using o_voxel.rasterize.VoxelRenderer."""
    images = _render_voxel_images(
        input_path,
        resolution=resolution,
        render_resolution=render_resolution,
        ssaa=ssaa,
        num_views=num_views,
    )
    grid = _make_image_grid(images, num_views)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(grid).save(output_path)
    if verbose:
        print(f"Saved voxel render: {output_path}")
    return output_path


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
    eye_y: Optional[float] = None,
    fov: Optional[float] = None,
    up_axis: str = "y",
    fit_to_bbox: bool = False,
    fit_fraction: float = 0.85,
    verbose: bool = True,
) -> str:
    """Render GT/reconstructed voxel PBR features with identical cameras."""
    default_azimuths, default_radius, default_eye_y, default_fov = _voxel_render_camera(num_views)
    azimuths = default_azimuths if azimuths is None else azimuths
    radius = default_radius if radius is None else float(radius)
    eye_y = default_eye_y if eye_y is None else float(eye_y)
    fov = default_fov if fov is None else float(fov)
    gt_images = _render_voxel_images(
        gt_path,
        resolution=resolution,
        render_resolution=render_resolution,
        ssaa=ssaa,
        num_views=num_views,
        azimuths=azimuths,
        radius=radius,
        eye_y=eye_y,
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
        eye_y=eye_y,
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


def render_voxel_compare_views(
    gt_path: str,
    recon_path: str,
    output_paths: List[str],
    resolution: Optional[int] = None,
    render_resolution: int = 512,
    ssaa: int = 2,
    num_views: int = 4,
    azimuths: Optional[List[float]] = None,
    radius: Optional[float] = None,
    eye_y: Optional[float] = None,
    fov: Optional[float] = None,
    up_axis: str = "y",
    fit_to_bbox: bool = False,
    fit_fraction: float = 0.85,
    verbose: bool = True,
) -> List[str]:
    default_azimuths, default_radius, default_eye_y, default_fov = _voxel_render_camera(num_views)
    azimuths = default_azimuths if azimuths is None else azimuths
    radius = default_radius if radius is None else float(radius)
    eye_y = default_eye_y if eye_y is None else float(eye_y)
    fov = default_fov if fov is None else float(fov)
    gt_images = _render_voxel_images(
        gt_path,
        resolution=resolution,
        render_resolution=render_resolution,
        ssaa=ssaa,
        num_views=num_views,
        azimuths=azimuths,
        radius=radius,
        eye_y=eye_y,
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
        eye_y=eye_y,
        fov=fov,
        up_axis=up_axis,
        fit_to_bbox=fit_to_bbox,
        fit_fraction=fit_fraction,
    )
    if len(output_paths) != len(gt_images):
        raise ValueError(f"Expected {len(gt_images)} output paths, got {len(output_paths)}.")
    for output_path, gt_image, recon_image in zip(output_paths, gt_images, recon_images):
        image = _make_compare_grid([gt_image], [recon_image])
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        Image.fromarray(image).save(output_path)
        if verbose:
            print(f"Saved GT/recon voxel comparison view: {output_path}")
    return output_paths


def _voxel_render_camera(num_views: int):
    # Use diagonal-ish views and a larger orbit radius. The old radius of 1.2
    # was too close for unit-cube-normalized long/thin assets, so snapshot
    # renders were often cropped or visually cramped.
    if num_views == 4:
        azimuths = [45.0, 135.0, 225.0, 315.0]
    else:
        azimuths = [45.0 + i * 360.0 / max(num_views, 1) for i in range(num_views)]
    return azimuths, 1.75, 0.55, 45.0


def _render_voxel_images(
    input_path: str,
    resolution: Optional[int],
    render_resolution: int,
    ssaa: int,
    num_views: int,
    azimuths: Optional[List[float]] = None,
    radius: float = 1.75,
    eye_y: float = 0.55,
    fov: float = 45.0,
    up_axis: str = "y",
    fit_to_bbox: bool = False,
    fit_fraction: float = 0.85,
) -> List[np.ndarray]:
    o_voxel = _import_o_voxel()
    _, _, _, pbr_coords, attrs, npz_resolution, _ = _load_feature_npz(input_path)
    resolution = resolution or npz_resolution
    position = pbr_coords.float() / resolution - 0.5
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

    try:
        import utils3d
    except ImportError:
        raise RuntimeError("utils3d not installed. Install: pip install utils3d")

    renderer = o_voxel.rasterize.VoxelRenderer(
        rendering_options={"resolution": render_resolution, "ssaa": ssaa}
    )
    images = []
    if azimuths is None:
        azimuths, radius, eye_y, fov = _voxel_render_camera(num_views)
    up_axis = str(up_axis).lower()
    if up_axis not in {"y", "z"}:
        raise ValueError(f"up_axis must be 'y' or 'z', got {up_axis!r}.")
    for i in range(num_views):
        azim = azimuths[i]
        if up_axis == "z":
            eye = torch.tensor(
                [radius * np.cos(np.radians(azim)), radius * np.sin(np.radians(azim)), eye_y],
                dtype=torch.float32,
            )
            up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
        else:
            eye = torch.tensor(
                [radius * np.cos(np.radians(azim)), eye_y, radius * np.sin(np.radians(azim))],
                dtype=torch.float32,
            )
            up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
        extr = utils3d.extrinsics_look_at(
            eye=eye,
            look_at=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
            up=up,
        ).cuda()
        intr = utils3d.intrinsics_from_fov_xy(
            fov_x=torch.deg2rad(torch.tensor(fov, dtype=torch.float32)),
            fov_y=torch.deg2rad(torch.tensor(fov, dtype=torch.float32)),
        ).cuda()
        output = renderer.render(
            position=position,
            attrs=base_color,
            voxel_size=voxel_size,
            extrinsics=extr,
            intrinsics=intr,
        )
        image = np.clip(
            output.attr.permute(1, 2, 0).cpu().numpy() * 255, 0, 255
        ).astype(np.uint8)
        images.append(image)
    return images


def render_mesh(
    input_path: str,
    output_path: str,
    render_resolution: int = 512,
    num_views: int = 4,
    blender_path: Optional[str] = None,
    render_mode: str = "material",
    verbose: bool = True,
) -> str:
    """Render GLB mesh with the original nvdiffrast PBR renderer, not Blender."""
    del blender_path
    images = _render_mesh_images(
        input_path,
        render_resolution=render_resolution,
        num_views=num_views,
        render_mode=render_mode,
    )
    grid = _make_image_grid(images, num_views)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(grid).save(output_path)
    if verbose:
        print(f"Saved mesh render: {output_path}")
    return output_path


def render_compare(
    gt_path: str,
    recon_path: str,
    output_path: str,
    render_resolution: int = 512,
    num_views: int = 4,
    blender_path: Optional[str] = None,
    render_mode: str = "material",
    verbose: bool = True,
) -> str:
    """Render GT and reconstructed GLBs with the same nvdiffrast cameras."""
    del blender_path
    elevations, azimuths, radius, fov = _mesh_render_camera(num_views)
    gt_images = _render_mesh_images(
        gt_path,
        render_resolution=render_resolution,
        num_views=num_views,
        render_mode=render_mode,
        elevations=elevations,
        azimuths=azimuths,
        radius=radius,
        fov=fov,
    )
    recon_images = _render_mesh_images(
        recon_path,
        render_resolution=render_resolution,
        num_views=num_views,
        render_mode=render_mode,
        elevations=elevations,
        azimuths=azimuths,
        radius=radius,
        fov=fov,
    )
    grid = _make_compare_grid(gt_images, recon_images)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(grid).save(output_path)
    if verbose:
        print(f"Saved GT/recon comparison render: {output_path}")
    return output_path


def _import_render_mesh_textured():
    from .pbr_renderer import render_mesh_textured
    return render_mesh_textured


def _iter_mesh_instances(scene) -> Iterable[Tuple[str, np.ndarray, object]]:
    import trimesh

    for node_name in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node_name]
        geom = scene.geometry[geom_name]
        if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) and len(geom.faces):
            yield str(node_name), np.asarray(transform, dtype=np.float32), geom
    if not scene.graph.nodes_geometry:
        for name, geom in scene.geometry.items():
            if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) and len(geom.faces):
                yield str(name), np.eye(4, dtype=np.float32), geom


def _transform_vertices(vertices: np.ndarray, transform: np.ndarray) -> np.ndarray:
    homo = np.concatenate(
        [vertices.astype(np.float32), np.ones((len(vertices), 1), dtype=np.float32)],
        axis=1,
    )
    return (homo @ transform.T)[:, :3].astype(np.float32)


def _factor_rgb(value, default=(0.72, 0.72, 0.72)) -> np.ndarray:
    arr = np.asarray(default if value is None else value, dtype=np.float32).reshape(-1)
    if arr.size >= 3:
        arr = arr[:3]
    else:
        arr = np.pad(arr, (0, 3 - arr.size), constant_values=1.0)
    if arr.max(initial=0.0) > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _material_texture(material):
    if material is None:
        return None
    for name in ("baseColorTexture", "image"):
        image = getattr(material, name, None)
        if isinstance(image, Image.Image):
            return image
        if image is not None:
            try:
                return Image.fromarray(np.asarray(image))
            except Exception:
                pass
    return None


def _mr_texture(material):
    if material is None:
        return None
    tex = getattr(material, "metallicRoughnessTexture", None)
    if tex is None:
        return None
    if isinstance(tex, Image.Image):
        return tex.convert("RGB")
    try:
        return Image.fromarray(np.asarray(tex)).convert("RGB")
    except Exception:
        return None


def _material_info(geom) -> Dict[str, object]:
    visual = getattr(geom, "visual", None)
    material = getattr(visual, "material", None)
    factor = getattr(material, "baseColorFactor", None)
    if factor is None:
        factor = getattr(material, "diffuse", None)

    return {
        "albedo_tex": _material_texture(material),
        "mr_tex": _mr_texture(material),
        "bc_factor": _factor_rgb(factor),
        "r_factor": float(getattr(material, "roughnessFactor", 0.5) or 0.5),
        "m_factor": float(getattr(material, "metallicFactor", 0.0) or 0.0),
    }


def _load_textured_mesh_data(path: str, scale_to: float = 0.99999) -> Dict[str, object]:
    import trimesh

    loaded = trimesh.load(path, process=False, force="scene")
    if isinstance(loaded, trimesh.Trimesh):
        loaded = trimesh.Scene({"mesh": loaded})
    if not isinstance(loaded, trimesh.Scene):
        raise ValueError(f"Unsupported mesh type: {type(loaded)!r}")

    instances = list(_iter_mesh_instances(loaded))
    if not instances:
        raise ValueError(f"{path} contains no mesh geometry")

    world_vertices = [_transform_vertices(geom.vertices, transform) for _, transform, geom in instances]
    all_world = np.concatenate(world_vertices, axis=0)
    bounds = np.stack([all_world.min(axis=0), all_world.max(axis=0)], axis=0)
    center = bounds.mean(axis=0)
    extent = float((bounds[1] - bounds[0]).max())
    scale = scale_to / max(extent, 1e-12)

    vertices_all: List[np.ndarray] = []
    faces_all: List[np.ndarray] = []
    face_uvs_all: List[np.ndarray] = []
    face_sub_all: List[np.ndarray] = []
    submeshes: List[Dict[str, object]] = []
    offset = 0

    for sub_idx, ((_, _, geom), vertices_world) in enumerate(zip(instances, world_vertices)):
        vertices = ((vertices_world - center) * scale).astype(np.float32)
        faces = np.asarray(geom.faces, dtype=np.int32)

        uv = getattr(getattr(geom, "visual", None), "uv", None)
        if uv is not None and len(uv) == len(geom.vertices):
            face_uvs = np.asarray(uv, dtype=np.float32)[faces]
        else:
            face_uvs = np.zeros((len(faces), 3, 2), dtype=np.float32)

        vertices_all.append(vertices)
        faces_all.append(faces + offset)
        face_uvs_all.append(face_uvs)
        face_sub_all.append(np.full((len(faces),), sub_idx, dtype=np.int32))
        submeshes.append(_material_info(geom))
        offset += len(vertices)

    return {
        "vertices": np.concatenate(vertices_all, axis=0).astype(np.float32),
        "faces": np.concatenate(faces_all, axis=0).astype(np.int32),
        "face_uvs": np.concatenate(face_uvs_all, axis=0).astype(np.float32),
        "face_submesh": np.concatenate(face_sub_all, axis=0).astype(np.int32),
        "submeshes": submeshes,
    }


def _apply_render_mode(mesh_data: Dict[str, object], render_mode: str) -> None:
    if render_mode == "material":
        return
    if render_mode != "gray":
        raise ValueError(f"Unsupported render_mode: {render_mode}")
    for submesh in mesh_data["submeshes"]:
        submesh["albedo_tex"] = None
        submesh["mr_tex"] = None
        submesh["bc_factor"] = np.array([0.76, 0.76, 0.76], dtype=np.float32)
        submesh["r_factor"] = 0.55
        submesh["m_factor"] = 0.0


def _mesh_render_camera(num_views: int):
    fov = 35.0
    radius = float((np.sqrt(3.0) / 2.0) / np.sin(np.deg2rad(fov) / 2.0) * 1.08)
    elevations = [20.0] * num_views
    azimuths = [i * 360.0 / max(num_views, 1) for i in range(num_views)]
    return elevations, azimuths, radius, fov


def _render_mesh_images(
    input_path: str,
    render_resolution: int,
    num_views: int,
    render_mode: str,
    elevations=None,
    azimuths=None,
    radius: Optional[float] = None,
    fov: Optional[float] = None,
) -> List[np.ndarray]:
    render_mesh_textured = _import_render_mesh_textured()
    mesh_data = _load_textured_mesh_data(input_path)
    _apply_render_mode(mesh_data, render_mode)
    if elevations is None or azimuths is None or radius is None or fov is None:
        elevations, azimuths, radius, fov = _mesh_render_camera(num_views)
    images = render_mesh_textured(
        mesh_data,
        resolution=render_resolution,
        num_views=num_views,
        elevations=elevations,
        azimuths=azimuths,
        radius=radius,
        fov=fov,
        bg_color=(1, 1, 1),
        device="cuda",
    )
    images = images.detach().cpu().clamp(0, 1)
    return [
        (images[i].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        for i in range(num_views)
    ]


def _make_image_grid(images, num_views):
    """Arrange images in a grid."""
    if num_views == 1:
        return images[0]
    cols = 2 if num_views <= 4 else 3
    rows = (num_views + cols - 1) // cols
    h, w = images[0].shape[:2]
    grid = np.ones((rows * h, cols * w, 3), dtype=np.uint8) * 255
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = img
    return grid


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


# ===================== Roundtrip =====================

def roundtrip(
    input_path: str,
    output_dir: str,
    resolution: int = DEFAULT_RESOLUTION,
    decimation_target: int = 200000,
    texture_size: int = 2048,
    compress: bool = True,
    render_resolution: int = 512,
    num_views: int = 4,
    render_mode: str = "material",
    blender_path: Optional[str] = None,
    install_blender_pillow: bool = True,
    keep_dumps: bool = False,
    dump_dir: Optional[str] = None,
    skip_decode: bool = False,
    skip_render_voxel: bool = False,
    skip_render_mesh: bool = False,
    verbose: bool = True,
) -> Dict[str, str]:
    """Full roundtrip: encode -> decode -> render voxel + mesh."""
    os.makedirs(output_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(input_path))[0]
    npz_path = os.path.join(output_dir, f"{name}.npz")
    glb_path = os.path.join(output_dir, f"{name}_recon.glb")
    voxel_img_path = os.path.join(output_dir, f"{name}_voxel.jpg")
    mesh_img_path = os.path.join(output_dir, f"{name}_compare.jpg")

    encode(
        input_path,
        npz_path,
        resolution=resolution,
        compress=compress,
        blender_path=blender_path,
        install_blender_pillow=install_blender_pillow,
        keep_dumps=keep_dumps,
        dump_dir=dump_dir,
        verbose=verbose,
    )
    if not skip_decode:
        decode(
            npz_path,
            glb_path,
            resolution=resolution,
            decimation_target=decimation_target,
            texture_size=texture_size,
            remesh=False,
            verbose=verbose,
        )
    if not skip_render_voxel:
        render_voxel(
            npz_path,
            voxel_img_path,
            resolution=resolution,
            render_resolution=render_resolution,
            num_views=num_views,
            verbose=verbose,
        )
    if not skip_decode and not skip_render_mesh:
        render_compare(
            input_path,
            glb_path,
            mesh_img_path,
            render_resolution=render_resolution,
            num_views=num_views,
            blender_path=blender_path,
            render_mode=render_mode,
            verbose=verbose,
        )
    return {
        "npz": npz_path,
        "glb": glb_path,
        "voxel_img": voxel_img_path,
        "mesh_img": mesh_img_path,
        "compare_img": mesh_img_path,
    }


# ===================== CLI =====================

def main():
    parser = argparse.ArgumentParser(description="GLB <-> voxel roundtrip (TRELLIS.2-aligned)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # encode
    p_enc = subparsers.add_parser("encode", help="GLB -> NPZ")
    p_enc.add_argument("input", help="Input GLB path")
    p_enc.add_argument("output", help="Output NPZ path")
    p_enc.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    p_enc.add_argument("--no_compress", action="store_true")
    p_enc.add_argument("--blender_path", default=None)
    p_enc.add_argument("--skip_blender_pillow", action="store_true")

    # decode
    p_dec = subparsers.add_parser("decode", help="NPZ -> GLB")
    p_dec.add_argument("input", help="Input NPZ path")
    p_dec.add_argument("output", help="Output GLB path")
    p_dec.add_argument("--resolution", type=int, default=None)
    p_dec.add_argument("--decimation_target", type=int, default=200000)
    p_dec.add_argument("--texture_size", type=int, default=2048)
    p_dec.add_argument("--remesh", action="store_true")


    # render_voxel
    p_rv = subparsers.add_parser("render-feats", aliases=["render_voxel"], help="NPZ -> voxel image")
    p_rv.add_argument("input", help="Input NPZ path")
    p_rv.add_argument("output", help="Output image path")
    p_rv.add_argument("--resolution", type=int, default=None)
    p_rv.add_argument("--render_resolution", type=int, default=512)
    p_rv.add_argument("--num_views", type=int, default=4)


    # render_mesh
    p_rm = subparsers.add_parser("render-glb", aliases=["render_mesh"], help="GLB -> mesh image")
    p_rm.add_argument("input", help="Input GLB path")
    p_rm.add_argument("output", help="Output image path")
    p_rm.add_argument("--render_resolution", type=int, default=512)
    p_rm.add_argument("--num_views", type=int, default=4)
    p_rm.add_argument("--render_mode", choices=["material"], default="material")
    p_rm.add_argument("--blender_path", default=None)

    # render_compare
    p_rc = subparsers.add_parser("compare-glb", aliases=["compare_mesh"], help="GT GLB + recon GLB -> comparison image")
    p_rc.add_argument("gt", help="GT GLB path")
    p_rc.add_argument("recon", help="Reconstructed GLB path")
    p_rc.add_argument("output", help="Output comparison image path")
    p_rc.add_argument("--render_resolution", type=int, default=512)
    p_rc.add_argument("--num_views", type=int, default=4)
    p_rc.add_argument("--render_mode", choices=["material"], default="material")
    p_rc.add_argument("--blender_path", default=None)


    # roundtrip
    p_rt = subparsers.add_parser("roundtrip", help="Full roundtrip")
    p_rt.add_argument("input", help="Input GLB path")
    p_rt.add_argument("output_dir", help="Output directory")
    p_rt.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    p_rt.add_argument("--decimation_target", type=int, default=100000)
    p_rt.add_argument("--texture_size", type=int, default=2048)
    p_rt.add_argument("--no_compress", action="store_true")
    p_rt.add_argument("--render_resolution", type=int, default=512)
    p_rt.add_argument("--num_views", type=int, default=4)
    p_rt.add_argument("--render_mode", choices=["material"], default="material")
    p_rt.add_argument("--blender_path", default=None)
    p_rt.add_argument("--skip_blender_pillow", action="store_true")
    p_rt.add_argument("--skip_decode", action="store_true",
                      help="Only encode and optional voxel render; skips NPZ -> GLB/xatlas.")
    p_rt.add_argument("--skip_render_voxel", action="store_true")
    p_rt.add_argument("--skip_render_mesh", action="store_true")

    args = parser.parse_args()

    if args.command == "encode":
        encode(
            args.input,
            args.output,
            resolution=args.resolution,
            compress=not args.no_compress,
            blender_path=args.blender_path,
            install_blender_pillow=not args.skip_blender_pillow,
        )
    elif args.command == "decode":
        decode(
            args.input,
            args.output,
            resolution=args.resolution,
            decimation_target=args.decimation_target,
            texture_size=args.texture_size,
            remesh=args.remesh,
        )
    elif args.command in {"render-feats", "render_voxel"}:
        render_voxel(
            args.input,
            args.output,
            resolution=args.resolution,
            render_resolution=args.render_resolution,
            num_views=args.num_views,
        )
    elif args.command in {"render-glb", "render_mesh"}:
        render_mesh(
            args.input,
            args.output,
            render_resolution=args.render_resolution,
            num_views=args.num_views,
            blender_path=args.blender_path,
            render_mode=args.render_mode,
        )
    elif args.command in {"compare-glb", "compare_mesh"}:
        render_compare(
            args.gt,
            args.recon,
            args.output,
            render_resolution=args.render_resolution,
            num_views=args.num_views,
            blender_path=args.blender_path,
            render_mode=args.render_mode,
        )
    elif args.command == "roundtrip":
        roundtrip(
            args.input,
            args.output_dir,
            resolution=args.resolution,
            decimation_target=args.decimation_target,
            texture_size=args.texture_size,
            compress=not args.no_compress,
            render_resolution=args.render_resolution,
            num_views=args.num_views,
            render_mode=args.render_mode,
            blender_path=args.blender_path,
            install_blender_pillow=not args.skip_blender_pillow,
            skip_decode=args.skip_decode,
            skip_render_voxel=args.skip_render_voxel,
            skip_render_mesh=args.skip_render_mesh,
        )


if __name__ == "__main__":
    main()
