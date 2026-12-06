"""Installer hard size gate, in decimal MB. Missing/empty artifacts fail closed."""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def check_size(path: Path, max_mb: float = 500) -> int:
    if not math.isfinite(max_mb) or max_mb <= 0:
        raise ValueError("size limit must be finite and positive")
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    if not files:
        raise ValueError("no artifacts found")
    size = sum(p.stat().st_size for p in files)
    if size > max_mb * 1_000_000:
        raise ValueError(f"artifact size {size / 1_000_000:.2f} MB exceeds {max_mb:g} MB")
    return size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--max-mb", type=float, default=500)
    args = parser.parse_args()
    print(f"{check_size(args.path, args.max_mb) / 1_000_000:.2f} MB")
