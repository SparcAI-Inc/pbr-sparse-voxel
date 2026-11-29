"""Render conditional views for a local DATA/raw GLB dataset.

This is a simplified TRELLIS.2-style render_cond.py for datasets that are
already present on disk:

    DATA/
      metadata.csv
      raw/*.glb

Run build_metadata.py first, then this script writes:

    DATA/renders_cond/<sha256>/000.png ...
    DATA/renders_cond/<sha256>/transforms.json
    DATA/renders_cond/new_records/part_<rank>.csv
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from .utils import sphere_hammersley_sequence
    from .bos_utils import is_bos_path, join_bos, staged_bos_file, upload_tree_to_bos
except ImportError:
    from utils import sphere_hammersley_sequence
    from bos_utils import is_bos_path, join_bos, staged_bos_file, upload_tree_to_bos


DEFAULT_BLENDER_CANDIDATES = (
    "/mnt/pfs/users/xuyizhao/tools/blender-4.5.1-linux-x64/blender",
    "../tools/blender-4.5.1-linux-x64/blender",
    "/usr/local/bin/blender",
    "/tmp/blender-4.5.1-linux-x64/blender",
)
DEFAULT_ENGINE = "CYCLES"
BLENDER_RUNTIME_DEPS = (
    "libxrender1",
    "libxi6",
    "libxkbcommon-x11-0",
    "libsm6",
    "libxfixes3",
    "libgl1",
)


def _resolve_blender_path(blender_path: Optional[str]) -> str:
    candidates = [
        blender_path,
        os.environ.get("BLENDER_PATH"),
        *DEFAULT_BLENDER_CANDIDATES,
        shutil.which("blender"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    raise RuntimeError(
        "Blender not found. Set BLENDER_PATH or pass --blender_path. "
        "Expected cluster path: /mnt/pfs/users/xuyizhao/tools/blender-4.5.1-linux-x64/blender"
    )


def _script_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _run_blender_version(blender_path: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [blender_path, "--version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _install_blender_runtime_deps() -> None:
    if os.geteuid() != 0:
        raise RuntimeError(
            "Blender runtime dependencies are missing, and this process is not root. "
            "Install: apt-get update && apt-get install -y " + " ".join(BLENDER_RUNTIME_DEPS)
        )
    if shutil.which("apt-get") is None:
        raise RuntimeError("Blender runtime dependencies are missing, but apt-get is unavailable.")
    print("Installing Blender runtime dependencies with apt-get...")
    subprocess.run(["apt-get", "update"], check=True)
    subprocess.run(["apt-get", "install", "-y", *BLENDER_RUNTIME_DEPS], check=True)


def _ensure_blender_works(blender_path: str, auto_install_deps: bool = True) -> None:
    result = _run_blender_version(blender_path)
    if result.returncode == 0:
        first_line = result.stdout.splitlines()[0] if result.stdout.splitlines() else blender_path
        print(f"Blender OK: {first_line}")
        return

    detail = (result.stderr or result.stdout or "").strip()
    if auto_install_deps and "error while loading shared libraries" in detail:
        print(f"Blender failed to start: {detail}")
        _install_blender_runtime_deps()
        result = _run_blender_version(blender_path)
        if result.returncode == 0:
            first_line = result.stdout.splitlines()[0] if result.stdout.splitlines() else blender_path
            print(f"Blender OK after installing deps: {first_line}")
            return
        detail = (result.stderr or result.stdout or "").strip()

    raise RuntimeError(f"Blender preflight failed: {detail}")


def _resolve_asset_path(root: str, local_path: str) -> str:
    local_path = str(local_path)
    if is_bos_path(local_path):
        return local_path
    if os.path.isabs(local_path):
        return local_path
    return os.path.join(root, local_path)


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
    for rel_path in ("raw/metadata.csv", "renders_cond/metadata.csv"):
        metadata = _merge_by_sha256(metadata, _read_csv_if_exists(os.path.join(root, rel_path)))
    return metadata


def _view_seed(sha256: str) -> int:
    try:
        return int(str(sha256)[:8], 16)
    except ValueError:
        return sum(ord(ch) for ch in str(sha256)) & 0xFFFFFFFF


def build_cond_views(
    sha256: str,
    num_views: int,
    fov_min: float,
    fov_max: float,
) -> list[dict[str, float]]:
    rng = np.random.RandomState(_view_seed(sha256))
    offset = (float(rng.rand()), float(rng.rand()))
    yaws, pitchs = [], []
    for i in range(num_views):
        yaw, pitch = sphere_hammersley_sequence(i, num_views, offset)
        yaws.append(float(yaw))
        pitchs.append(float(pitch))

    radius_min = np.sqrt(3.0) / 2.0 / np.sin(np.deg2rad(fov_max) / 2.0)
    radius_max = np.sqrt(3.0) / 2.0 / np.sin(np.deg2rad(fov_min) / 2.0)
    ks = rng.uniform(1.0 / radius_max ** 2, 1.0 / radius_min ** 2, size=num_views)
    radii = 1.0 / np.sqrt(ks)
    fovs = 2.0 * np.arcsin(np.sqrt(3.0) / 2.0 / radii)
    return [
        {"yaw": yaw, "pitch": pitch, "radius": float(radius), "fov": float(fov)}
        for yaw, pitch, radius, fov in zip(yaws, pitchs, radii, fovs)
    ]


def _count_rendered_views(output_folder: str) -> int:
    if not os.path.isdir(output_folder):
        return 0
    return sum(
        1 for filename in os.listdir(output_folder)
        if filename.endswith(".png") and filename[:3].isdigit()
    )


def _is_render_done(output_folder: str, num_views: int) -> bool:
    return (
        os.path.exists(os.path.join(output_folder, "transforms.json"))
        and _count_rendered_views(output_folder) >= num_views
    )


def _tail_text(path: str, max_chars: int = 500) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", errors="replace") as f:
        text = f.read()
    text = text.strip()
    if len(text) > max_chars:
        return text[-max_chars:]
    return text


def _render_one(row, args, blender_path: str) -> Optional[dict[str, object]]:
    sha256 = str(row["sha256"])
    local_path = row.get("local_path")
    if pd.isna(local_path) or not local_path:
        return {"sha256": sha256, "cond_rendered": False, "render_error": "missing local_path"}

    object_path = _resolve_asset_path(args.root, local_path)
    if not is_bos_path(object_path) and not os.path.exists(object_path):
        return {"sha256": sha256, "cond_rendered": False, "render_error": f"missing asset: {object_path}"}

    output_folder = os.path.join(args.render_cond_root, args.cond_output_name, sha256)
    os.makedirs(output_folder, exist_ok=True)
    if _is_render_done(output_folder, args.num_cond_views) and not args.overwrite:
        return {"sha256": sha256, "cond_rendered": True}

    stdout_path = os.path.join(output_folder, "blender_stdout.log")
    stderr_path = os.path.join(output_folder, "blender_stderr.log")
    try:
        with staged_bos_file(
            object_path,
            tmp_dir=os.path.join(args.bos_stage_dir, f"render_cond_{sha256}_{os.getpid()}"),
            filename=os.path.basename(str(local_path)) or f"{sha256}.glb",
            copy_command=args.bos_copy_command,
        ) as staged_object:
            cond_views = build_cond_views(
                sha256=sha256,
                num_views=args.num_cond_views,
                fov_min=args.fov_min,
                fov_max=args.fov_max,
            )
            script = os.path.join(_script_dir(), "blender_script", "render_cond.py")
            command = [
                blender_path,
                "-b",
                "-P",
                script,
                "--",
                "--object",
                os.path.expanduser(staged_object),
                "--cond_views",
                json.dumps(cond_views),
                "--cond_resolution",
                str(args.cond_resolution),
                "--cond_output_folder",
                output_folder,
                "--engine",
                args.engine,
                "--material_mode",
                args.material_mode,
            ]
            if args.light_mode:
                command.extend(["--light_mode", args.light_mode])
            if args.up_axis != "z":
                command.append(f"--up_axis={args.up_axis}")
            if args.render_threads > 0:
                command.append(f"--render_threads={args.render_threads}")
            if args.transparent:
                command.append("--transparent")
            if staged_object.lower().endswith(".blend"):
                command.insert(1, staged_object)

            with open(stdout_path, "w") as stdout, open(stderr_path, "w") as stderr:
                result = subprocess.run(
                    command,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=args.timeout,
                    text=True,
                )
    except subprocess.TimeoutExpired:
        return {"sha256": sha256, "cond_rendered": False, "render_error": "timeout"}
    except Exception as exc:
        return {"sha256": sha256, "cond_rendered": False, "render_error": repr(exc)}

    success = result.returncode == 0 and _is_render_done(output_folder, args.num_cond_views)
    record = {"sha256": sha256, "cond_rendered": bool(success)}
    if success and args.bos_output_prefix:
        record["cond_render_path"] = upload_tree_to_bos(
            output_folder,
            join_bos(args.bos_output_prefix, args.cond_output_name, sha256),
            copy_command=args.bos_copy_command,
        )
    if not success:
        stderr_tail = _tail_text(stderr_path)
        record["render_error"] = f"returncode={result.returncode}" + (f": {stderr_tail}" if stderr_tail else "")
    return record


def _filter_instances(metadata: pd.DataFrame, instances: Optional[str]) -> pd.DataFrame:
    if instances is None:
        return metadata
    if os.path.exists(instances):
        with open(instances) as f:
            wanted = {line.strip() for line in f if line.strip()}
    else:
        wanted = {item.strip() for item in instances.split(",") if item.strip()}
    return metadata[metadata["sha256"].astype(str).isin(wanted)]


def render_cond(args) -> pd.DataFrame:
    args.root = os.path.abspath(args.root)
    args.render_cond_root = os.path.abspath(args.render_cond_root or args.root)
    blender_path = _resolve_blender_path(args.blender_path)
    _ensure_blender_works(blender_path, auto_install_deps=not args.no_install_blender_deps)

    os.makedirs(os.path.join(args.render_cond_root, args.cond_output_name, "new_records"), exist_ok=True)
    metadata = _load_metadata(args.root)
    metadata = metadata[metadata["local_path"].notna()]
    metadata = _filter_instances(metadata, args.instances)

    if args.cond_output_name == "renders_cond" and not args.overwrite and "cond_rendered" in metadata.columns:
        metadata = metadata[metadata["cond_rendered"] != True]

    start = len(metadata) * args.rank // args.world_size
    end = len(metadata) * (args.rank + 1) // args.world_size
    metadata = metadata.iloc[start:end].reset_index(drop=True)

    existing_records = []
    todo_rows = []
    for _, row in metadata.iterrows():
        sha256 = str(row["sha256"])
        output_folder = os.path.join(args.render_cond_root, args.cond_output_name, sha256)
        if _is_render_done(output_folder, args.num_cond_views) and not args.overwrite:
            existing_records.append({"sha256": sha256, "cond_rendered": True})
        else:
            todo_rows.append(row)

    print(f"Rendering {len(todo_rows)} assets; {len(existing_records)} already complete.")
    records = list(existing_records)
    if todo_rows:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = [executor.submit(_render_one, row, args, blender_path) for row in todo_rows]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Rendering condition views"):
                record = future.result()
                if record is not None:
                    records.append(record)

    out_path = os.path.join(args.render_cond_root, args.cond_output_name, "new_records", f"part_{args.rank}.csv")
    records_df = pd.DataFrame.from_records(records)
    if records_df.empty:
        records_df = pd.DataFrame(columns=["sha256", "cond_rendered"])
    records_df.to_csv(out_path, index=False)
    print(f"Saved render records: {out_path}")
    return records_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Render TRELLIS-style conditional views for DATA/raw assets.")
    parser.add_argument("--root", type=str, default="DATA", help="Dataset root with metadata.csv and raw/.")
    parser.add_argument("--render_cond_root", type=str, default=None, help="Output root for renders_cond/. Default: --root")
    parser.add_argument("--cond_output_name", type=str, default="renders_cond", help="Condition-image directory name under --render_cond_root.")
    parser.add_argument("--blender_path", type=str, default=None, help="Blender executable. Defaults to BLENDER_PATH or cluster tools path.")
    parser.add_argument("--instances", type=str, default=None, help="Comma-separated sha256 list or text file of sha256 ids.")
    parser.add_argument("--num_cond_views", type=int, default=8)
    parser.add_argument("--cond_resolution", type=int, default=512)
    parser.add_argument("--engine", type=str, default=DEFAULT_ENGINE, help="Blender engine, e.g. CYCLES or BLENDER_EEVEE.")
    parser.add_argument("--material_mode", type=str, default="original", choices=["original", "unlit_rgb"], help="original keeps lit PBR materials; unlit_rgb converts base color/texture to shadeless RGB.")
    parser.add_argument("--light_mode", type=str, default="studio", choices=["studio", "uniform", "random"])
    parser.add_argument("--transparent", action="store_true")
    parser.add_argument("--up_axis", type=str, default="z", choices=["z", "-z", "y", "-y"], help="Asset up axis in world space (toys4k is mostly -z).")
    parser.add_argument("--render_threads", type=int, default=0, help="Fixed CPU threads per Blender process (0 = auto); set to cores/concurrency to avoid oversubscription.")
    parser.add_argument("--fov_min", type=float, default=30.0)
    parser.add_argument("--fov_max", type=float, default=50.0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--bos_stage_dir", type=str, default=os.path.join(tempfile.gettempdir(), "gpainter_bos_stage"))
    parser.add_argument("--bos_copy_command", type=str, default=None, help="BOS cp command: bcecmd, bos, or boscmd.")
    parser.add_argument("--bos_output_prefix", type=str, default=None, help="Optional BOS dataset prefix to upload renders_cond/<sha>/ files.")
    parser.add_argument("--no_install_blender_deps", action="store_true", help="Do not apt-install missing Blender runtime libraries.")
    parser.add_argument("--log_blender", action="store_true", help="Deprecated: Blender logs are always written per asset.")
    args = parser.parse_args()
    render_cond(args)


if __name__ == "__main__":
    main()
