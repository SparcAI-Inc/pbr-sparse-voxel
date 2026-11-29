"""Batch encode GLB assets into sparse O-Voxel mesh geometry NPZ files.

This writes the same shape-only schema used by ``mesh_voxel_512``:

    coord, dual_vertices, intersected, resolution, aabb,
    normalization_center, normalization_scale, source_bounds

Usage:
    python -m toolkits.encode_mesh_voxel --root DATA --rank 0 --world_size 4
"""
from __future__ import annotations

import argparse
import hashlib
import os
import zipfile
from typing import Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .mesh2voxel import (
    DEFAULT_AABB,
    DEFAULT_RESOLUTION,
    _dump_with_blender,
    _import_o_voxel,
    _prepare_mesh_dump,
    _sort_by_seq,
)


def _read_csv_if_exists(path: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def _merge_by_sha256(base: pd.DataFrame, update: Optional[pd.DataFrame]) -> pd.DataFrame:
    if update is None or update.empty or "sha256" not in update.columns:
        return base
    if base.empty:
        return update.drop_duplicates("sha256", keep="last").reset_index(drop=True)
    base_i = base.drop_duplicates("sha256", keep="last").set_index("sha256")
    update_i = update.drop_duplicates("sha256", keep="last").set_index("sha256")
    return update_i.combine_first(base_i).reset_index()


def _load_metadata(root: str) -> pd.DataFrame:
    metadata = _read_csv_if_exists(os.path.join(root, "metadata.csv"))
    if metadata is None:
        raise FileNotFoundError(f"Missing metadata.csv under {root}. Run build_metadata.py first.")
    for rel_path in ("raw/metadata.csv", "mesh_voxel_512/metadata.csv"):
        metadata = _merge_by_sha256(metadata, _read_csv_if_exists(os.path.join(root, rel_path)))
    return metadata


def _filter_instances(metadata: pd.DataFrame, instances: Optional[str]) -> pd.DataFrame:
    if instances is None:
        return metadata
    if os.path.exists(instances):
        with open(instances, "r", encoding="utf-8") as f:
            wanted = {line.strip() for line in f if line.strip()}
    else:
        wanted = {item.strip() for item in instances.split(",") if item.strip()}
    return metadata[metadata["sha256"].astype(str).isin(wanted)].reset_index(drop=True)


def _resolve_asset_path(root: str, local_path: str) -> str:
    if os.path.isabs(local_path):
        return local_path
    return os.path.join(root, local_path)


def _is_done(output_dir: str, sha256: str) -> bool:
    output_path = os.path.join(output_dir, f"{sha256}.npz")
    return os.path.exists(output_path) and zipfile.is_zipfile(output_path)


def _done_record(root: str, output_dir: str, sha256: str, resolution: int) -> dict:
    return {
        "sha256": sha256,
        f"mesh_voxel_{resolution}_encoded": True,
        f"mesh_voxel_{resolution}_path": os.path.relpath(os.path.join(output_dir, f"{sha256}.npz"), root),
        "mesh_voxel_source": "existing",
    }


def _shard_metadata(metadata: pd.DataFrame, rank: int, world_size: int, mode: str) -> pd.DataFrame:
    if mode == "hash":
        keep = metadata["sha256"].astype(str).map(lambda sha256: int(hashlib.sha1(sha256.encode("utf-8")).hexdigest(), 16) % world_size == rank)
        return metadata[keep].reset_index(drop=True)
    if mode == "round_robin":
        return metadata.iloc[rank::world_size].reset_index(drop=True)
    start = len(metadata) * rank // world_size
    end = len(metadata) * (rank + 1) // world_size
    return metadata.iloc[start:end].reset_index(drop=True)


def encode_mesh_voxel(
    input_path: str,
    output_path: str,
    resolution: int = DEFAULT_RESOLUTION,
    blender_path: Optional[str] = None,
    compress: bool = True,
    verbose: bool = True,
) -> str:
    o_voxel = _import_o_voxel()
    mesh_dump = _dump_with_blender(
        input_path,
        "dump_mesh.py",
        blender_path=blender_path,
        install_pillow=False,
        verbose=verbose,
    )
    vertices, faces, center, scale, bounds = _prepare_mesh_dump(mesh_dump)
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
        o_voxel,
        coords.cpu(),
        dual_vertices.cpu(),
        intersected.cpu(),
    )

    dual_local = dual_vertices.float() * float(resolution) - coords.float()
    dual_local = torch.clamp(dual_local, 0.0, 1.0)
    dual_u8 = torch.clamp(torch.round(dual_local * 255.0), 0, 255).to(torch.uint8).numpy()
    intersected_u8 = (
        intersected[:, 0:1].to(torch.uint8)
        + 2 * intersected[:, 1:2].to(torch.uint8)
        + 4 * intersected[:, 2:3].to(torch.uint8)
    ).numpy()
    arrays = {
        "coord": coords.numpy().astype(np.uint16),
        "dual_vertices": dual_u8,
        "intersected": intersected_u8,
        "resolution": np.array(resolution, dtype=np.int32),
        "aabb": np.array(DEFAULT_AABB, dtype=np.float32),
        "normalization_center": center,
        "normalization_scale": np.array(scale, dtype=np.float32),
        "source_bounds": bounds,
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_output_path = f"{output_path}.tmp.{os.getpid()}.npz"
    try:
        save_fn = np.savez_compressed if compress else np.savez
        save_fn(tmp_output_path, **arrays)
        os.replace(tmp_output_path, output_path)
    except Exception:
        if os.path.exists(tmp_output_path):
            os.remove(tmp_output_path)
        raise
    if verbose:
        print(f"Saved {output_path} ({len(arrays['coord'])} voxels)")
    return output_path


def run(args: argparse.Namespace) -> pd.DataFrame:
    root = os.path.abspath(args.root)
    output_dir = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(root, args.output_dir)
    os.makedirs(os.path.join(output_dir, "new_records"), exist_ok=True)

    metadata = _load_metadata(root)
    metadata = metadata[metadata["local_path"].notna()].reset_index(drop=True)
    metadata = _filter_instances(metadata, args.instances)

    if not args.overwrite and "mesh_voxel_512_encoded" in metadata.columns:
        metadata = metadata[metadata["mesh_voxel_512_encoded"] != True].reset_index(drop=True)

    records = []
    todo_rows = []
    skipped_done = 0
    encoded_column = f"mesh_voxel_{args.resolution}_encoded"
    path_column = f"mesh_voxel_{args.resolution}_path"
    count_column = f"num_mesh_voxel_{args.resolution}_voxels"

    if args.shard_after_skip and not args.overwrite:
        for _, row in metadata.iterrows():
            sha256 = str(row["sha256"])
            if not _is_done(output_dir, sha256):
                todo_rows.append(row)
            else:
                skipped_done += 1
        metadata = _shard_metadata(pd.DataFrame(todo_rows), args.rank, args.world_size, args.shard_mode)
        todo_rows = [row for _, row in metadata.iterrows()]
    else:
        metadata = _shard_metadata(metadata, args.rank, args.world_size, "contiguous")

        for _, row in metadata.iterrows():
            sha256 = str(row["sha256"])
            if _is_done(output_dir, sha256) and not args.overwrite:
                records.append(_done_record(root, output_dir, sha256, args.resolution))
            else:
                todo_rows.append(row)

    print(f"[rank {args.rank}/{args.world_size}] Encoding {len(todo_rows)} assets; {len(records)} already done in shard; {skipped_done} skipped before sharding.")
    for row in tqdm(todo_rows, desc=f"encode_mesh_voxel [rank {args.rank}]"):
        if not isinstance(row, pd.Series):
            row = pd.Series(row._asdict())
        sha256 = str(row["sha256"])
        output_path = os.path.join(output_dir, f"{sha256}.npz")
        try:
            local_path = str(row["local_path"])
            asset_path = _resolve_asset_path(root, local_path)
            if not os.path.exists(asset_path):
                raise FileNotFoundError(f"missing asset: {asset_path}")
            encode_mesh_voxel(
                asset_path,
                output_path,
                resolution=args.resolution,
                blender_path=args.blender_path,
                compress=not args.no_compress,
                verbose=args.verbose,
            )
            with np.load(output_path) as data:
                num_voxels = int(data["coord"].shape[0])
            records.append({
                "sha256": sha256,
                encoded_column: True,
                path_column: os.path.relpath(output_path, root),
                count_column: num_voxels,
                "mesh_voxel_source": "blender_mesh_dump",
            })
        except Exception as exc:
            records.append({
                "sha256": sha256,
                encoded_column: False,
                "mesh_voxel_error": repr(exc),
            })
            print(f"Failed {sha256}: {exc}")

    records_df = pd.DataFrame.from_records(records)
    if records_df.empty:
        records_df = pd.DataFrame(columns=["sha256", encoded_column, path_column, count_column])
    out_csv = os.path.join(output_dir, "new_records", f"part_{args.rank}.csv")
    records_df.to_csv(out_csv, index=False)
    print(f"Saved records: {out_csv}")
    return records_df


def main() -> None:
    parser = argparse.ArgumentParser(description="GLB assets -> sparse O-Voxel mesh geometry NPZ")
    parser.add_argument("--root", type=str, required=True, help="Dataset root containing metadata.csv and raw/.")
    parser.add_argument("--output_dir", type=str, default="mesh_voxel_512")
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--blender_path", type=str, default=None)
    parser.add_argument("--instances", type=str, default=None, help="Comma-separated sha256 list or text file.")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--shard_after_skip", action="store_true", help="Skip already encoded outputs globally before assigning work to ranks.")
    parser.add_argument("--shard_mode", choices=("contiguous", "round_robin", "hash"), default="contiguous", help="How to split pending rows when --shard_after_skip is enabled.")
    parser.add_argument("--no_compress", action="store_true", help="Use np.savez instead of np.savez_compressed for faster preprocessing.")
    parser.add_argument("--verbose", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()