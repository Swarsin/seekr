"""Build an offline one-directory sidecar from explicitly provisioned resources.

Never downloads models or installs build tools. Run with the project's Python.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from seekr.onnx_backend import ONNX_EMBED_FILES, ONNX_EMBED_OPTIONAL_FILES, read_pooling_mode

ROOT = Path(__file__).resolve().parents[1]


def copy_model(source: Path, destination: Path) -> None:
    # BGE's CLS pooling is part of the embedding identity, not optional packaging.
    names = (*ONNX_EMBED_FILES, *ONNX_EMBED_OPTIONAL_FILES)
    for name in names:
        if not (source / name).is_file():
            raise ValueError(f"missing bundled model resource: {name}")
    if read_pooling_mode(source / "1_Pooling/config.json") != "cls":
        raise ValueError("the bundled BGE model must use CLS pooling")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config.get("hidden_size") != 384:
        raise ValueError("expected BAAI/bge-small-en-v1.5 (384 dimensions)")
    for name in names:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    # ONNX exports may store weights alongside the graph.
    for source_file in (source / "onnx").glob("*.onnx_data"):
        shutil.copyfile(source_file, destination / "onnx" / source_file.name)
    (destination / "seekr-model.json").write_text(
        json.dumps({"model": "BAAI/bge-small-en-v1.5", "backend": "onnx", "format": 1}) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/seekr-sidecar")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error("output already exists; choose a new output directory")
    with sqlite3.connect(":memory:") as connection:
        connection.enable_load_extension(False)
    # Validate resources before starting an expensive build.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="seekr-build-") as temporary:
        staged = Path(temporary)
        copy_model(args.model_dir, staged / "model")
        subprocess.run(
            [sys.executable, "-m", "PyInstaller", "--noconfirm",
             "--distpath", str(staged / "dist"), "--workpath", str(staged / "work"),
             str(ROOT / "packaging/seekr_sidecar.spec")],
            cwd=ROOT, check=True,
            env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                     HF_DATASETS_OFFLINE="1"),
        )
        built = staged / "dist/seekr-sidecar"
        shutil.copytree(staged / "model", built / "model")
        # PyInstaller's macOS framework layouts depend on relative symlinks.
        shutil.copytree(built, out, symlinks=True)


if __name__ == "__main__":
    main()
