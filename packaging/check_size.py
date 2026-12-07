"""Installer hard size gate, in decimal MB. Missing/empty artifacts fail closed."""

from __future__ import annotations

import argparse
import math
import os
import stat
from pathlib import Path


def _artifact_bytes(path: Path) -> tuple[int, int]:
    """Return (file count, bytes) of the distinct regular files under ``path``.

    Symlinks are not followed or counted: PyInstaller's macOS bundles link
    libraries to copies elsewhere in the tree, and following them counts those
    bytes twice. Hard links share an inode and are counted once.
    """
    if path.is_file():
        return 1, path.stat().st_size
    seen: set[tuple[int, int]] = set()
    count = size = 0
    for directory, _dirs, names in os.walk(path, followlinks=False):
        for name in names:
            info = os.lstat(os.path.join(directory, name))
            if not stat.S_ISREG(info.st_mode):
                continue
            # Windows can report st_ino == 0 when it cannot identify the file;
            # count such files individually rather than merging them.
            if info.st_ino:
                key = (info.st_dev, info.st_ino)
                if key in seen:
                    continue
                seen.add(key)
            count += 1
            size += info.st_size
    return count, size


def check_size(path: Path, max_mb: float = 500) -> int:
    if not math.isfinite(max_mb) or max_mb <= 0:
        raise ValueError("size limit must be finite and positive")
    count, size = _artifact_bytes(path)
    if not count:
        raise ValueError("no artifacts found")
    if size > max_mb * 1_000_000:
        raise ValueError(f"artifact size {size / 1_000_000:.2f} MB exceeds {max_mb:g} MB")
    return size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--max-mb", type=float, default=500)
    args = parser.parse_args()
    print(f"{check_size(args.path, args.max_mb) / 1_000_000:.2f} MB")
