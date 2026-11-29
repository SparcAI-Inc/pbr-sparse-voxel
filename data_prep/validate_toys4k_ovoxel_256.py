"""Validate Toys4K o-voxel NPZs; drop black ones produced by the broken bake.

Assets with COLOR_0 vertex colors encoded while dump_pbr.py had the
circular-bake bug end up with all-black base_color. Detect and remove them
so a resume run re-encodes them with the fixed script.
"""
import glob
import json
import os
import struct
import sys

import numpy as np
import pandas as pd

OUT = "/mnt/cephfs/home/diedong/data/toys4k_ovoxel_256"


def has_color0(path):
    with open(path, "rb") as f:
        f.read(12)
        clen, _ = struct.unpack("<II", f.read(8))
        js = json.loads(f.read(clen))
    return any("COLOR_0" in pr["attributes"]
               for m in js.get("meshes", []) for pr in m["primitives"])


def main():
    df = pd.read_csv(os.path.join(OUT, "textured_manifest.csv"), dtype={"sha256": str})
    vc = [row for _, row in df.iterrows() if has_color0(row.glb_path)]
    print(f"COLOR_0 assets: {len(vc)}")
    removed = 0
    for row in vc:
        p = os.path.join(OUT, "pbr_voxel_256", f"{row.sha256}.npz")
        if not os.path.exists(p):
            continue
        with np.load(p) as d:
            mean = float(d["base_color"].mean())
        if mean < 1.0:
            os.remove(p)
            removed += 1
            print(f"removed black NPZ {row.sha256[:12]} mean={mean:.3f}")
    print(f"removed {removed} black NPZs")

    # overall stats
    files = sorted(glob.glob(os.path.join(OUT, "pbr_voxel_256", "*.npz")))
    print(f"existing NPZs: {len(files)} / {len(df)}")
    missing = [row.sha256 for _, row in df.iterrows()
               if not os.path.exists(os.path.join(OUT, "pbr_voxel_256", f"{row.sha256}.npz"))]
    print(f"missing: {len(missing)}")
    with open(os.path.join(OUT, "missing.txt"), "w") as f:
        f.write("\n".join(missing))


if __name__ == "__main__":
    main()