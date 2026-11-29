"""Mesh 渲染工具 (参考 TRELLIS.2-main/trellis2/renderers/mesh_renderer.py 的精简移植)。

仅保留 shape 渲染所需的 mask/normal/depth/coord 分支 (nvdiffrast 光栅化),
去掉 MeshWithVoxel / MeshWithPbrMaterial 的纹理材质分支。
另提供 flexible dual grid -> mesh 提取 + GT/Recon 多视角对比图, 供 snapshot 离线渲染。
相机约定与 TRELLIS.2 FlexiDualGridVisMixin 一致: z-up, radius=2, fov=30deg。
"""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_AABB = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]


class Mesh:
    """Minimal mesh representation (vertices [V,3], faces [F,3] long)."""

    def __init__(self, vertices: torch.Tensor, faces: torch.Tensor):
        self.vertices = vertices
        self.faces = faces


def intrinsics_to_projection(intrinsics: torch.Tensor, near: float, far: float) -> torch.Tensor:
    """OpenCV intrinsics to OpenGL perspective matrix (TRELLIS.2 同名函数)."""
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    ret = torch.zeros((4, 4), dtype=intrinsics.dtype, device=intrinsics.device)
    ret[0, 0] = 2 * fx
    ret[1, 1] = 2 * fy
    ret[0, 2] = 2 * cx - 1
    ret[1, 2] = -2 * cy + 1
    ret[2, 2] = (far + near) / (far - near)
    ret[2, 3] = 2 * near * far / (near - far)
    ret[3, 2] = 1.0
    return ret


class MeshRenderer:
    """Renderer for the Mesh representation (TRELLIS.2 MeshRenderer 的 shape 子集)."""

    def __init__(self, rendering_options=None, device="cuda"):
        import nvdiffrast.torch as dr

        self.rendering_options = {
            "resolution": None,
            "near": None,
            "far": None,
            "ssaa": 1,
            "antialias": True,
        }
        self.rendering_options.update(rendering_options or {})
        self.glctx = dr.RasterizeCudaContext(device=device)
        self.device = device

    def render(
        self,
        mesh: Mesh,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        return_types=("mask", "normal", "depth"),
    ):
        import nvdiffrast.torch as dr

        resolution = self.rendering_options["resolution"]
        near = self.rendering_options["near"]
        far = self.rendering_options["far"]
        ssaa = self.rendering_options["ssaa"]
        antialias = self.rendering_options["antialias"]

        if mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
            ret = {}
            for type in return_types:
                if type == "mask":
                    ret[type] = torch.zeros((resolution, resolution), dtype=torch.float32, device=self.device)
                elif type == "depth":
                    ret[type] = torch.zeros((resolution, resolution), dtype=torch.float32, device=self.device)
                elif type == "normal":
                    ret[type] = torch.full((3, resolution, resolution), 0.5, dtype=torch.float32, device=self.device)
                elif type == "coord":
                    ret[type] = torch.zeros((3, resolution, resolution), dtype=torch.float32, device=self.device)
            return ret

        perspective = intrinsics_to_projection(intrinsics, near, far)
        full_proj = (perspective @ extrinsics).unsqueeze(0)
        extrinsics = extrinsics.unsqueeze(0)

        vertices = mesh.vertices.unsqueeze(0)
        vertices_homo = torch.cat([vertices, torch.ones_like(vertices[..., :1])], dim=-1)
        vertices_camera = torch.bmm(vertices_homo, extrinsics.transpose(-1, -2))
        vertices_clip = torch.bmm(vertices_homo, full_proj.transpose(-1, -2))
        faces = mesh.faces

        if "normal" in return_types:
            v0 = vertices_camera[0, faces[:, 0], :3]
            v1 = vertices_camera[0, faces[:, 1], :3]
            v2 = vertices_camera[0, faces[:, 2], :3]
            face_normal = torch.cross(v1 - v0, v2 - v0, dim=1)
            face_normal = F.normalize(face_normal, dim=1)
            face_normal = torch.where(torch.sum(face_normal * v0, dim=1, keepdim=True) > 0, face_normal, -face_normal)

        rast, _ = dr.rasterize(self.glctx, vertices_clip, faces, (resolution * ssaa, resolution * ssaa))
        out = {}
        for type in return_types:
            if type == "mask":
                img = (rast[..., -1:] > 0).float()
                if antialias:
                    img = dr.antialias(img, rast, vertices_clip, faces)
            elif type == "depth":
                img = dr.interpolate(vertices_camera[..., 2:3].contiguous(), rast, faces)[0]
                if antialias:
                    img = dr.antialias(img, rast, vertices_clip, faces)
            elif type == "normal":
                img = dr.interpolate(
                    face_normal.unsqueeze(0), rast,
                    torch.arange(face_normal.shape[0], dtype=torch.int, device=self.device).unsqueeze(1).repeat(1, 3).contiguous(),
                )[0]
                if antialias:
                    img = dr.antialias(img, rast, vertices_clip, faces)
                img = (img + 1) / 2
            elif type == "coord":
                img = dr.interpolate(vertices, rast, faces)[0]
                if antialias:
                    img = dr.antialias(img, rast, vertices_clip, faces)
            else:
                raise ValueError(f"Unsupported return type: {type}")
            out[type] = img

        for type in return_types:
            img = out[type]
            if ssaa > 1:
                img = F.interpolate(img.permute(0, 3, 1, 2), (resolution, resolution), mode="bilinear", align_corners=False, antialias=True)
                img = img.squeeze(0)
            else:
                img = img.permute(0, 3, 1, 2).squeeze(0)
            out[type] = img
        return out


def build_vis_cameras(num_views: int = 4, radius: float = 2.0, fov_deg: float = 30.0, device="cuda", seed: Optional[int] = None):
    """TRELLIS.2 FlexiDualGridVisMixin 相机: 均匀 yaw + 随机 offset/pitch, z-up, look at 原点."""
    import utils3d

    g = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    yaws = [2 * np.pi * i / num_views for i in range(num_views)]
    yaw_offset = float(torch.rand(1, generator=g).item()) * (np.pi / 2) - np.pi / 4 if g is not None else np.random.uniform(-np.pi / 4, np.pi / 4)
    yaws = [y + yaw_offset for y in yaws]
    exts, ints = [], []
    for yaw in yaws:
        pitch = float(torch.rand(1, generator=g).item()) * (np.pi / 2) - np.pi / 4 if g is not None else np.random.uniform(-np.pi / 4, np.pi / 4)
        orig = torch.tensor([
            np.sin(yaw) * np.cos(pitch),
            np.cos(yaw) * np.cos(pitch),
            np.sin(pitch),
        ]).float().to(device) * radius
        fov = torch.deg2rad(torch.tensor(fov_deg)).to(device)
        exts.append(utils3d.torch.extrinsics_look_at(orig, torch.zeros(3, device=device), torch.tensor([0.0, 0.0, 1.0], device=device)))
        ints.append(utils3d.torch.intrinsics_from_fov(fov_x=fov, fov_y=fov))
    return exts, ints


def dual_grid_to_mesh(
    coords: torch.Tensor,
    dual_vertices: torch.Tensor,
    intersected: torch.Tensor,
    resolution: int,
    aabb=DEFAULT_AABB,
) -> Mesh:
    """flexible dual grid -> mesh (o_voxel.convert.flexible_dual_grid_to_mesh, 推理模式).

    coords [N,3] int, dual_vertices [N,3] float (体素内 0..1 偏移), intersected [N,3] bool.
    """
    from o_voxel.convert import flexible_dual_grid_to_mesh

    vertices, faces = flexible_dual_grid_to_mesh(
        coords.int(), dual_vertices.float(), intersected.bool(), None,
        aabb=aabb, grid_size=int(resolution), train=False,
    )
    return Mesh(vertices, faces)


def unpack_intersected(packed: np.ndarray) -> np.ndarray:
    packed = packed.astype(np.int32).reshape(-1)
    return np.stack([packed % 2, packed // 2 % 2, packed // 4 % 2], axis=-1)


def _to_uint8_image(img: torch.Tensor) -> np.ndarray:
    arr = img.detach().cpu().float().clamp(0, 1).numpy()
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    else:
        if arr.shape[0] == 1:
            arr = np.concatenate([arr] * 3, axis=0)
        arr = arr.transpose(1, 2, 0)
    return (arr * 255).round().clip(0, 255).astype(np.uint8)


@torch.no_grad()
def render_mesh_compare(
    gt_mesh: Mesh,
    recon_mesh: Mesh,
    output_path: str,
    render_resolution: int = 384,
    ssaa: int = 2,
    num_views: int = 4,
    seed: Optional[int] = None,
    device: str = "cuda",
    verbose: bool = True,
) -> str:
    """GT/Recon mesh 同相机 normal+mask 对比图: 上行 GT, 下行 Recon, 每行 num_views 个 normal 视角 + 1 个 mask."""
    renderer = MeshRenderer({"resolution": render_resolution, "near": 1.0, "far": 3.0, "ssaa": ssaa}, device=device)
    exts, ints = build_vis_cameras(num_views=num_views, device=device, seed=seed)
    rows = []
    for mesh in (gt_mesh, recon_mesh):
        tiles = []
        for ext, intr in zip(exts, ints):
            out = renderer.render(mesh, ext, intr, return_types=["normal"])
            tiles.append(_to_uint8_image(out["normal"]))
        out = renderer.render(mesh, exts[0], ints[0], return_types=["mask"])
        tiles.append(_to_uint8_image(out["mask"]))
        rows.append(np.concatenate(tiles, axis=1))
    grid = np.concatenate(rows, axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(grid).save(output_path, quality=90)
    if verbose:
        print(f"Saved GT/recon mesh comparison render: {output_path}")
    return output_path


def save_mesh_ply(mesh: Mesh, path: str):
    """_ascii PLY 导出, 便于外部检查提取的 mesh。"""
    v = mesh.vertices.detach().cpu().float().numpy()
    f = mesh.faces.detach().cpu().long().numpy()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write(f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n")
        fh.write(f"element face {len(f)}\nproperty list uchar int vertex_indices\n")
        fh.write("end_header\n")
        for row in v:
            fh.write(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}\n")
        for row in f:
            fh.write(f"3 {row[0]} {row[1]} {row[2]}\n")