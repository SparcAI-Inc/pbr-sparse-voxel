"""Batch-encode textured Toys4K GLBs into 256-resolution PBR O-Voxel NPZs.

Uses toolkits.mesh2voxel.encode (Blender dump -> o_voxel),
which produces a combined NPZ (shape dual-grid + PBR attrs) per asset.

Output layout (usable as a dataset root with pbr_voxel_dir=pbr_voxel_256):
    <out>/textured_manifest.csv
    <out>/pbr_voxel_256/<sha256>.npz
    <out>/records/part_<rank>.jsonl
    <out>/logs/rank_<rank>.log   (via launcher)

Usage:
    python encode_toys4k_ovoxel_256.py --build_manifest
    python encode_toys4k_ovoxel_256.py --rank 0 --world_size 16
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys
import time
import zipfile

import numpy as np
import pandas as pd

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

DEFAULT_SRC = "/mnt/cephfs42/datasets_public/Toys4K/Toys4k_processed"
DEFAULT_OUT = "/mnt/cephfs/home/diedong/data/toys4k_ovoxel_256"
DEFAULT_BLENDER = "/mnt/cephfs/home/diedong/tools/blender-4.5.1-linux-x64/blender"


def _glb_json(path: str) -> dict:
    with open(path, "rb") as f:
        magic, _ver, _length = struct.unpack("<III", f.read(12))
        if magic != 0x46546C67:
            raise ValueError(f"not a GLB: {path}")
        clen, _ctype = struct.unpack("<II", f.read(8))
        return json.loads(f.read(clen))


def _texture_info(js: dict) -> dict:
    n_bc = n_mr = n_other = 0
    for mat in js.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        if "baseColorTexture" in pbr:
            n_bc += 1
        if "metallicRoughnessTexture" in pbr:
            n_mr += 1
        ext = mat.get("extensions", {})
        if "KHR_materials_pbrSpecularGlossiness" in ext and "diffuseTexture" in ext["KHR_materials_pbrSpecularGlossiness"]:
            n_bc += 1
        if "normalTexture" in mat or "emissiveTexture" in mat or "occlusionTexture" in mat:
            n_other += 1
    return {"n_basecolor_tex": n_bc, "n_mr_tex": n_mr, "n_other_tex": n_other,
            "n_materials": len(js.get("materials", [])), "n_images": len(js.get("images", []))}


def build_manifest(args: argparse.Namespace) -> None:
    rows = []
    files = sorted(glob.glob(os.path.join(args.src, "*.glb")))
    print(f"Scanning {len(files)} GLBs ...")
    for i, path in enumerate(files):
        sha = os.path.splitext(os.path.basename(path))[0]
        try:
            info = _texture_info(_glb_json(path))
            rows.append({"sha256": sha, "glb_path": path, "size_mb": os.path.getsize(path) / 1e6, **info})
        except Exception as exc:
            rows.append({"sha256": sha, "glb_path": path, "size_mb": os.path.getsize(path) / 1e6,
                         "n_basecolor_tex": 0, "n_mr_tex": 0, "n_other_tex": 0,
                         "n_materials": -1, "n_images": -1, "error": repr(exc)})
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(files)}")
    df = pd.DataFrame(rows)
    tex = df[(df["n_basecolor_tex"] > 0) | (df["n_mr_tex"] > 0)].reset_index(drop=True)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "all_manifest.csv"), index=False)
    tex.to_csv(os.path.join(args.out, "textured_manifest.csv"), index=False)
    print(f"Total {len(df)}; textured (baseColor or MR texture) {len(tex)}; "
          f"saved -> {os.path.join(args.out, 'textured_manifest.csv')}")


def _is_valid_npz(path: str) -> bool:
    return os.path.exists(path) and zipfile.is_zipfile(path)


def run(args: argparse.Namespace) -> None:
    from toolkits import mesh2voxel

    manifest_path = os.path.join(args.out, "textured_manifest.csv")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"run --build_manifest first: {manifest_path}")
    df = pd.read_csv(manifest_path, dtype={"sha256": str})
    start = len(df) * args.rank // args.world_size
    end = len(df) * (args.rank + 1) // args.world_size
    rows = df.iloc[start:end].reset_index(drop=True)

    voxel_dir = os.path.join(args.out, f"pbr_voxel_{args.resolution}")
    rec_dir = os.path.join(args.out, "records")
    os.makedirs(voxel_dir, exist_ok=True)
    os.makedirs(rec_dir, exist_ok=True)
    rec_path = os.path.join(rec_dir, f"part_{args.rank}.jsonl")

    blender = args.blender_path
    if not os.path.exists(blender):
        raise FileNotFoundError(f"Blender not found: {blender}")

    todo = []
    done = 0
    for _, row in rows.iterrows():
        out_path = os.path.join(voxel_dir, f"{row['sha256']}.npz")
        if _is_valid_npz(out_path) and not args.overwrite:
            done += 1
        else:
            todo.append(row)
    print(f"[rank {args.rank}/{args.world_size}] {len(rows)} assets, {done} already done, {len(todo)} to encode.", flush=True)

    n_ok = n_fail = 0
    with open(rec_path, "a") as rec_f:
        for i, row in enumerate(todo):
            sha = row["sha256"]
            out_path = os.path.join(voxel_dir, f"{sha}.npz")
            t0 = time.time()
            rec = {"sha256": sha, "rank": args.rank}
            try:
                mesh2voxel.encode(
                    row["glb_path"],
                    out_path,
                    resolution=args.resolution,
                    compress=True,
                    blender_path=blender,
                    install_blender_pillow=False,  # Pillow pre-installed into Blender python
                    verbose=False,
                )
                with np.load(out_path) as data:
                    rec["num_shape_voxels"] = int(data["coord"].shape[0])
                    rec["num_pbr_voxels"] = int(data["pbr_coord"].shape[0])
                    rgb = data["base_color"]
                    rec["white_rgb_ratio"] = float(np.all(rgb >= 250, axis=-1).mean()) if rgb.size else 1.0
                rec["ok"] = True
                n_ok += 1
            except Exception as exc:
                rec["ok"] = False
                rec["error"] = repr(exc)
                n_fail += 1
                if os.path.exists(out_path):
                    try:
                        os.remove(out_path)
                    except OSError:
                        pass
            rec["seconds"] = round(time.time() - t0, 2)
            rec_f.write(json.dumps(rec) + "\n")
            rec_f.flush()
            if (i + 1) % 10 == 0 or not rec["ok"]:
                print(f"[rank {args.rank}] {i + 1}/{len(todo)} ok={n_ok} fail={n_fail} "
                      f"last={sha[:12]} {rec['seconds']}s" + ("" if rec["ok"] else f" ERROR {rec.get('error')}"), flush=True)
    print(f"[rank {args.rank}] FINISHED ok={n_ok} fail={n_fail} skipped={done}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Toys4K textured GLB -> 256 PBR O-Voxel batch encoder")
    parser.add_argument("--src", type=str, default=DEFAULT_SRC)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--blender_path", type=str, default=os.environ.get("BLENDER_PATH", DEFAULT_BLENDER))
    parser.add_argument("--build_manifest", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.build_manifest:
        build_manifest(args)
    else:
        run(args)


if __name__ == "__main__":
    main()