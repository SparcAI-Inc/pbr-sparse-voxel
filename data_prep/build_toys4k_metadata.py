"""为 Toys4K o_voxel 数据构造 metadata.csv (train/test 划分 + 坏 case 剔除)。

用法:
    python build_toys4k_metadata.py [--data_root ~/data/toys4k_ovoxel_256] [--num_test 100] [--seed 42]

输出 {data_root}/metadata.csv: sha256,split,num_voxels,base_color_mean,resolution
坏 case (data.md 已知 3 个 Cycles bake 全黑资产) 不写入 metadata。
"""
import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# data.md 已知坏 case: Cycles bake 系统性失效 (渲染正常但 bake 全黑)
BAD_PREFIXES = ("4943caf4b812", "868a739d605c", "d4d83b735fa0")


def scan_one(path: str):
    sha = os.path.splitext(os.path.basename(path))[0]
    with np.load(path) as data:
        coord_key = "pbr_coord" if "pbr_coord" in data.files else "coord"
        num_voxels = int(data[coord_key].shape[0])
        base_color_mean = float(data["base_color"].astype(np.float32).mean())
        resolution = int(data["resolution"].item()) if "resolution" in data.files else 0
    return sha, num_voxels, base_color_mean, resolution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=os.path.expanduser("~/data/toys4k_ovoxel_256"))
    parser.add_argument("--pbr_voxel_dir", type=str, default="pbr_voxel_256")
    parser.add_argument("--num_test", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    opt = parser.parse_args()

    voxel_dir = os.path.join(opt.data_root, opt.pbr_voxel_dir)
    paths = sorted(
        os.path.join(voxel_dir, name)
        for name in os.listdir(voxel_dir)
        if name.endswith(".npz")
    )
    print(f"Scanned {len(paths)} npz under {voxel_dir}")

    bad = [p for p in paths if os.path.basename(p).startswith(BAD_PREFIXES)]
    paths = [p for p in paths if not os.path.basename(p).startswith(BAD_PREFIXES)]
    for p in bad:
        print(f"  [bad case excluded] {os.path.basename(p)}")

    with ThreadPoolExecutor(max_workers=opt.workers) as executor:
        rows = list(executor.map(scan_one, paths))

    num_test = min(opt.num_test, len(rows))
    order = np.random.default_rng(opt.seed).permutation(len(rows))
    test_idx = set(order[:num_test].tolist())
    out_path = os.path.join(opt.data_root, "metadata.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sha256", "split", "num_voxels", "base_color_mean", "resolution"])
        for i, (sha, num_voxels, bc_mean, resolution) in enumerate(rows):
            writer.writerow([sha, "test" if i in test_idx else "train", num_voxels, f"{bc_mean:.4f}", resolution])

    train_loads = [r[1] for i, r in enumerate(rows) if i not in test_idx]
    test_loads = [r[1] for i, r in enumerate(rows) if i in test_idx]
    print(f"Wrote {out_path}")
    print(f"  train: {len(train_loads)} samples, voxels median {int(np.median(train_loads))}, max {max(train_loads)}")
    print(f"  test:  {len(test_loads)} samples, voxels median {int(np.median(test_loads))}, max {max(test_loads)}")


if __name__ == "__main__":
    main()