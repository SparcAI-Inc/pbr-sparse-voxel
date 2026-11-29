"""Build 256-resolution O-Voxel training caches without block packing.

This is a resumable batch wrapper for two cache types:

* ``mesh_voxel_256``: shape geometry O-Voxel NPZ files.
* ``pbr_voxel_256_clean``: non-block PBR voxel NPZ files that pass white-RGB filtering.

Existing ``pbr_voxel_256`` files can be reused as input; dirty all-white assets are
recorded but not copied into the clean training directory.
"""
from __future__ import annotations

import argparse
import os
import pickle
import shutil
import zipfile
from typing import Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .encode_mesh_voxel import (
    _filter_instances,
    _load_metadata,
    _resolve_asset_path,
    encode_mesh_voxel,
)
from .mesh2voxel import DEFAULT_RESOLUTION, encode as encode_mesh_and_pbr
from .mesh2voxel import ATTR_ORDER, DEFAULT_AABB, _import_o_voxel, _prepare_pbr_dump, _sort_by_seq


DEFAULT_TARGET_RESOLUTION = 256


def _is_valid_npz(path: str) -> bool:
    return os.path.exists(path) and zipfile.is_zipfile(path)


def _atomic_copy(src_path: str, dst_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    tmp_path = f"{dst_path}.tmp.{os.getpid()}.npz"
    try:
        shutil.copy2(src_path, tmp_path)
        os.replace(tmp_path, dst_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _white_rgb_ratio_from_npz(path: str, threshold: int = 250) -> float:
    with np.load(path) as data:
        if "base_color" not in data.files:
            raise ValueError(f"{path} missing base_color")
        rgb = data["base_color"]
    if rgb.size == 0:
        return 1.0
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"Bad base_color shape for {path}: {rgb.shape}")
    return float(np.all(rgb >= int(threshold), axis=-1).mean())


def _npz_resolution(path: str) -> int:
    with np.load(path) as data:
        if "resolution" not in data.files:
            raise ValueError(f"{path} missing resolution")
        return int(data["resolution"])


def _encode_pbr_dump_to_npz(
    pbr_dump_path: str,
    output_path: str,
    resolution: int,
    compress: bool = True,
    verbose: bool = True,
) -> str:
    with open(pbr_dump_path, "rb") as f:
        pbr_dump = pickle.load(f)
    o_voxel = _import_o_voxel()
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
    pbr_coords = sorted_pbr[0].numpy().astype(np.uint16)
    attrs_np = {key: value.numpy().astype(np.uint8) for key, value in zip(ATTR_ORDER, sorted_pbr[1:])}
    pbr = np.concatenate(
        [attrs_np[key] if attrs_np[key].ndim == 2 else attrs_np[key][:, None] for key in ATTR_ORDER],
        axis=-1,
    )

    pack = {
        "pbr_coord": pbr_coords,
        "coord": pbr_coords,
        "pbr": pbr,
        "base_color": attrs_np["base_color"],
        "metallic": attrs_np["metallic"],
        "roughness": attrs_np["roughness"],
        "alpha": attrs_np["alpha"],
        "resolution": np.array(resolution, dtype=np.int32),
        "aabb": np.asarray(DEFAULT_AABB, dtype=np.float32),
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_output_path = f"{output_path}.tmp.{os.getpid()}.npz"
    try:
        save_fn = np.savez_compressed if compress else np.savez
        save_fn(tmp_output_path, **pack)
        os.replace(tmp_output_path, output_path)
    except Exception:
        if os.path.exists(tmp_output_path):
            os.remove(tmp_output_path)
        raise
    return output_path


def _load_rows(root: str, instances: Optional[str]) -> pd.DataFrame:
    metadata = _load_metadata(root)
    metadata = metadata[metadata["local_path"].notna()].reset_index(drop=True)
    metadata = _filter_instances(metadata, instances)
    return metadata


def _shard(metadata: pd.DataFrame, rank: int, world_size: int) -> pd.DataFrame:
    start = len(metadata) * rank // world_size
    end = len(metadata) * (rank + 1) // world_size
    return metadata.iloc[start:end].reset_index(drop=True)


def encode_shape_rows(args: argparse.Namespace, rows: pd.DataFrame) -> pd.DataFrame:
    root = os.path.abspath(args.root)
    output_dir = args.shape_output_dir if os.path.isabs(args.shape_output_dir) else os.path.join(root, args.shape_output_dir)
    os.makedirs(os.path.join(output_dir, "new_records"), exist_ok=True)

    records = []
    todo_rows = []
    encoded_column = f"mesh_voxel_{args.resolution}_encoded"
    path_column = f"mesh_voxel_{args.resolution}_path"
    count_column = f"num_mesh_voxel_{args.resolution}_voxels"

    for _, row in rows.iterrows():
        sha256 = str(row["sha256"])
        output_path = os.path.join(output_dir, f"{sha256}.npz")
        if _is_valid_npz(output_path) and not args.overwrite:
            records.append({
                "sha256": sha256,
                encoded_column: True,
                path_column: os.path.relpath(output_path, root),
                "mesh_voxel_source": "existing",
            })
        else:
            todo_rows.append(row)

    print(f"[shape rank {args.rank}/{args.world_size}] Encoding {len(todo_rows)} assets; {len(records)} already done.")
    for row in tqdm(todo_rows, desc=f"shape256 [rank {args.rank}]"):
        sha256 = str(row["sha256"])
        output_path = os.path.join(output_dir, f"{sha256}.npz")
        try:
            asset_path = _resolve_asset_path(root, str(row["local_path"]))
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
            records.append({"sha256": sha256, encoded_column: False, "mesh_voxel_error": repr(exc)})
            print(f"Failed shape {sha256}: {exc}")

    records_df = pd.DataFrame.from_records(records)
    if records_df.empty:
        records_df = pd.DataFrame(columns=["sha256", encoded_column, path_column, count_column])
    out_csv = os.path.join(output_dir, "new_records", f"part_{args.rank}.csv")
    records_df.to_csv(out_csv, index=False)
    print(f"Saved shape records: {out_csv}")
    return records_df


def encode_pbr_rows(args: argparse.Namespace, rows: pd.DataFrame) -> pd.DataFrame:
    root = os.path.abspath(args.root)
    input_dir = args.pbr_input_dir if os.path.isabs(args.pbr_input_dir) else os.path.join(root, args.pbr_input_dir)
    output_dir = args.pbr_output_dir if os.path.isabs(args.pbr_output_dir) else os.path.join(root, args.pbr_output_dir)
    pbr_dump_dir = args.pbr_dump_dir if os.path.isabs(args.pbr_dump_dir) else os.path.join(root, args.pbr_dump_dir)
    os.makedirs(os.path.join(output_dir, "new_records"), exist_ok=True)

    records = []
    todo_rows = []
    encoded_column = f"pbr_voxel_{args.resolution}_clean_encoded"
    path_column = f"pbr_voxel_{args.resolution}_clean_path"
    count_column = f"num_pbr_voxel_{args.resolution}_voxels"

    for _, row in rows.iterrows():
        sha256 = str(row["sha256"])
        output_path = os.path.join(output_dir, f"{sha256}.npz")
        if _is_valid_npz(output_path) and not args.overwrite:
            try:
                white_ratio = _white_rgb_ratio_from_npz(output_path, args.white_rgb_threshold)
                if white_ratio <= args.max_white_rgb_ratio:
                    records.append({
                        "sha256": sha256,
                        encoded_column: True,
                        path_column: os.path.relpath(output_path, root),
                        "pbr_voxel_source": "existing_clean",
                        "white_rgb_ratio": white_ratio,
                    })
                    continue
            except Exception:
                pass
        todo_rows.append(row)

    print(f"[pbr rank {args.rank}/{args.world_size}] Filtering/copying {len(todo_rows)} assets; {len(records)} already clean.")
    for row in tqdm(todo_rows, desc=f"pbr256-clean [rank {args.rank}]"):
        sha256 = str(row["sha256"])
        input_path = os.path.join(input_dir, f"{sha256}.npz")
        output_path = os.path.join(output_dir, f"{sha256}.npz")
        pbr_dump_path = os.path.join(pbr_dump_dir, f"{sha256}.pkl")
        try:
            source = "existing_pbr_voxel"
            if _is_valid_npz(input_path):
                if _npz_resolution(input_path) != args.resolution:
                    raise ValueError(f"{input_path} resolution != {args.resolution}")
            elif os.path.exists(pbr_dump_path):
                input_path = output_path
                _encode_pbr_dump_to_npz(
                    pbr_dump_path,
                    output_path,
                    resolution=args.resolution,
                    compress=not args.no_compress,
                    verbose=args.verbose,
                )
                source = "pbr_dump"
            elif args.fallback_blender:
                asset_path = _resolve_asset_path(root, str(row["local_path"]))
                if not os.path.exists(asset_path):
                    raise FileNotFoundError(f"missing asset: {asset_path}")
                input_path = output_path
                encode_mesh_and_pbr(
                    asset_path,
                    output_path,
                    resolution=args.resolution,
                    blender_path=args.blender_path,
                    install_blender_pillow=not args.skip_blender_pillow,
                    compress=not args.no_compress,
                    verbose=args.verbose,
                )
                source = "blender_fallback"
            else:
                raise FileNotFoundError(f"missing PBR voxel: {input_path}")

            white_ratio = _white_rgb_ratio_from_npz(input_path, args.white_rgb_threshold)
            if white_ratio > args.max_white_rgb_ratio:
                if os.path.exists(output_path) and os.path.abspath(output_path) != os.path.abspath(input_path):
                    os.remove(output_path)
                raise ValueError(f"white_rgb_ratio={white_ratio:.6f} > {args.max_white_rgb_ratio:.6f}")

            if os.path.abspath(input_path) != os.path.abspath(output_path):
                _atomic_copy(input_path, output_path)
            with np.load(output_path) as data:
                coord_key = "pbr_coord" if "pbr_coord" in data.files else "coord"
                num_voxels = int(data[coord_key].shape[0])
            records.append({
                "sha256": sha256,
                encoded_column: True,
                path_column: os.path.relpath(output_path, root),
                count_column: num_voxels,
                "pbr_voxel_source": source,
                "white_rgb_ratio": white_ratio,
            })
        except Exception as exc:
            records.append({"sha256": sha256, encoded_column: False, "pbr_voxel_error": repr(exc)})
            print(f"Failed pbr {sha256}: {exc}")

    records_df = pd.DataFrame.from_records(records)
    if records_df.empty:
        records_df = pd.DataFrame(columns=["sha256", encoded_column, path_column, count_column, "white_rgb_ratio"])
    out_csv = os.path.join(output_dir, "new_records", f"part_{args.rank}.csv")
    records_df.to_csv(out_csv, index=False)
    print(f"Saved PBR records: {out_csv}")
    return records_df


def run(args: argparse.Namespace) -> None:
    if args.resolution != DEFAULT_TARGET_RESOLUTION:
        print(f"Warning: this wrapper is intended for 256 caches, got resolution={args.resolution}.")
    rows = _shard(_load_rows(os.path.abspath(args.root), args.instances), args.rank, args.world_size)
    if args.mode in ("shape", "both"):
        encode_shape_rows(args, rows)
    if args.mode in ("pbr", "both"):
        encode_pbr_rows(args, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean 256 O-Voxel shape/PBR training caches without blocks.")
    parser.add_argument("--root", type=str, required=True, help="Dataset root containing metadata.csv and raw/.")
    parser.add_argument("--mode", choices=("shape", "pbr", "both"), default="both")
    parser.add_argument("--shape_output_dir", type=str, default="mesh_voxel_256")
    parser.add_argument("--pbr_input_dir", type=str, default="pbr_voxel_256")
    parser.add_argument("--pbr_dump_dir", type=str, default="pbr_dumps")
    parser.add_argument("--pbr_output_dir", type=str, default="pbr_voxel_256_clean")
    parser.add_argument("--resolution", type=int, default=DEFAULT_TARGET_RESOLUTION)
    parser.add_argument("--blender_path", type=str, default=None)
    parser.add_argument("--skip_blender_pillow", action="store_true")
    parser.add_argument("--fallback_blender", action="store_true", help="Generate missing PBR voxels directly from GLB.")
    parser.add_argument("--instances", type=str, default=None, help="Comma-separated sha256 list or text file.")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no_compress", action="store_true", help="Use np.savez instead of np.savez_compressed for generated outputs.")
    parser.add_argument("--max_white_rgb_ratio", type=float, default=0.95, help="Skip PBR assets whose RGB voxels are mostly white. >1 disables filtering.")
    parser.add_argument("--white_rgb_threshold", type=int, default=250)
    parser.add_argument("--verbose", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()