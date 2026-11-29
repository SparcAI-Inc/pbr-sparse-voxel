"""Small BOS staging helpers for dataset toolkit scripts."""
from __future__ import annotations

import os
import posixpath
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional


def is_bos_path(path: object) -> bool:
    return isinstance(path, str) and path.startswith("bos:/")


def detect_bos_copy_command() -> str:
    if shutil.which("bcecmd"):
        return "bcecmd"
    if shutil.which("bos"):
        return "bos"
    if shutil.which("boscmd"):
        return "boscmd"
    raise RuntimeError("No BOS copy command found: expected bcecmd, bos, or boscmd in PATH.")


def bos_cp(src: str, dst: str, copy_command: Optional[str] = None) -> None:
    command = copy_command or detect_bos_copy_command()
    if os.path.dirname(dst) and not is_bos_path(dst):
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)

    if command == "bcecmd":
        cmd = ["bcecmd", "bos", "cp", src, dst]
    else:
        cmd = [command, "cp", src, dst]
    subprocess.run(cmd, check=True)


def upload_file_to_bos(src: str, dst: str, copy_command: Optional[str] = None) -> str:
    if not is_bos_path(dst):
        raise ValueError(f"Destination is not a BOS path: {dst}")
    bos_cp(src, dst, copy_command=copy_command)
    return dst


def upload_tree_to_bos(src_dir: str, dst_prefix: str, copy_command: Optional[str] = None) -> str:
    if not is_bos_path(dst_prefix):
        raise ValueError(f"Destination is not a BOS path: {dst_prefix}")
    for dirpath, _, filenames in os.walk(src_dir):
        for filename in filenames:
            src = os.path.join(dirpath, filename)
            rel = os.path.relpath(src, src_dir)
            dst = join_bos(dst_prefix, *rel.split(os.sep))
            bos_cp(src, dst, copy_command=copy_command)
    return dst_prefix


def join_bos(prefix: str, *parts: str) -> str:
    prefix = prefix.rstrip("/")
    rel = posixpath.join(*(str(part).strip("/") for part in parts if str(part)))
    return f"{prefix}/{rel}" if rel else prefix


def bos_local_path(prefix: str, sha256: str, ext: str = ".glb", nested: bool = True) -> str:
    filename = f"{sha256}{ext}"
    if nested:
        return join_bos(prefix, sha256[:2], filename)
    return join_bos(prefix, filename)


@contextmanager
def staged_bos_file(
    src: str,
    *,
    tmp_dir: str,
    filename: Optional[str] = None,
    copy_command: Optional[str] = None,
) -> Iterator[str]:
    if not is_bos_path(src):
        yield src
        return

    os.makedirs(tmp_dir, exist_ok=True)
    local = os.path.join(tmp_dir, filename or os.path.basename(src))
    bos_cp(src, local, copy_command=copy_command)
    try:
        yield local
    finally:
        try:
            Path(local).unlink()
        except FileNotFoundError:
            pass
