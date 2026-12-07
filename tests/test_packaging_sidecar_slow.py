"""Explicitly opted-in frozen acceptance test; never provisions resources."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.slow
def test_frozen_sidecar_and_embedding_equivalence(tmp_path):
    configured = os.environ.get("SEEKR_TEST_MODEL_DIR")
    if not configured:
        pytest.skip("set SEEKR_TEST_MODEL_DIR to the explicitly provisioned BGE snapshot")
    import numpy as np

    from seekr.onnx_backend import OnnxEmbedder
    from test_desktop_packaging import script

    root = Path(__file__).resolve().parents[1]
    source = Path(configured)
    staged = tmp_path / "model"
    script("build_sidecar").copy_model(source, staged)
    texts = ["bias and variance", "hash tables and collisions", "gradient descent"]
    original = OnnxEmbedder("BAAI/bge-small-en-v1.5", model_dir=source)
    bundled = OnnxEmbedder("BAAI/bge-small-en-v1.5", model_dir=staged)
    np.testing.assert_allclose(
        original.embed_documents(texts), bundled.embed_documents(texts), rtol=1e-6, atol=1e-7
    )
    np.testing.assert_allclose(
        original.embed_query(texts[0]), bundled.embed_query(texts[0]), rtol=1e-6, atol=1e-7
    )
    out = tmp_path / "seekr-sidecar"
    subprocess.run(
        [sys.executable, str(root / "packaging/build_sidecar.py"),
         "--model-dir", str(staged), "--out", str(out)],
        cwd=root, check=True, timeout=600,
    )
    subprocess.run(
        [sys.executable, str(root / "packaging/smoke_sidecar.py"), str(out)],
        cwd=root, check=True, timeout=240,
    )
    script("check_size").check_size(out, 400)
