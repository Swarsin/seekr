"""Offline packaging checks: no freezing, models, network or external tools."""

import ast
import importlib.util
import json
from pathlib import Path

import pytest


def test_sidecar_excludes_tooling_and_keeps_runtime_packages():
    spec = Path(__file__).resolve().parents[1] / "packaging/seekr_sidecar.spec"
    tree = ast.parse(spec.read_text(encoding="utf-8"))
    exclusions = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"EXCLUDED_PATHS", "EXCLUDED_MODULES"}
    }
    prefixes = tuple(exclusions["EXCLUDED_PATHS"])
    modules = set(exclusions["EXCLUDED_MODULES"])
    for name in (
        "onnxruntime.transformers", "onnxruntime.quantization", "onnxruntime.tools",
        "onnxruntime.backend", "onnxruntime.datasets", "hypothesis",
    ):
        assert name in modules
        assert name.replace(".", "/") + "/" in prefixes
    assert "pymupdf/mupdf-devel/" in prefixes
    for name in ("PIL.Image", "seekr.demo_course", "snowballstemmer", "onnxruntime.capi"):
        assert not any(name == mod or name.startswith(mod + ".") for mod in modules)
        assert not (name.replace(".", "/") + "/").startswith(prefixes)


def script(name):
    path = Path(__file__).resolve().parents[1] / "packaging" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model(path):
    for name, content in {
        "onnx/model.onnx": "weights",
        "tokenizer.json": "{}",
        "config.json": json.dumps({"hidden_size": 384}),
        "1_Pooling/config.json": json.dumps({"pooling_mode_cls_token": True}),
    }.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)


def test_bundle_preserves_embedding_resources(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    model(source)
    script("build_sidecar").copy_model(source, target)
    assert (source / "1_Pooling/config.json").read_bytes() == (
        target / "1_Pooling/config.json"
    ).read_bytes()
    assert (target / "onnx/model.onnx").read_text() == "weights"


def test_bundle_refuses_missing_or_wrong_pooling(tmp_path):
    model(tmp_path)
    pooling = tmp_path / "1_Pooling/config.json"
    pooling.unlink()
    with pytest.raises(ValueError, match="missing"):
        script("build_sidecar").copy_model(tmp_path, tmp_path / "out")
    pooling.write_text("{}")
    with pytest.raises(ValueError, match="CLS"):
        script("build_sidecar").copy_model(tmp_path, tmp_path / "out")


def test_size_gate_fails_closed(tmp_path):
    check = script("check_size").check_size
    with pytest.raises(ValueError, match="no artifacts"):
        check(tmp_path)
    (tmp_path / "installer").write_bytes(b"a" * 100)
    assert check(tmp_path, .0001) == 100
    with pytest.raises(ValueError, match="exceeds"):
        check(tmp_path, .000099)
    for invalid in (float("nan"), float("inf"), 0, -1):
        with pytest.raises(ValueError, match="finite and positive"):
            check(tmp_path, invalid)


def test_size_gate_counts_symlinked_and_hard_linked_files_once(tmp_path):
    check = script("check_size").check_size
    real = tmp_path / "bundle" / "pkg"
    real.mkdir(parents=True)
    library = real / "libexample.dylib"
    library.write_bytes(b"a" * 100)
    (tmp_path / "bundle" / "other.bin").write_bytes(b"b" * 10)
    try:
        # PyInstaller's macOS layout: a top-level link to a library elsewhere,
        # plus framework-style directory links.
        (tmp_path / "bundle" / "libexample.dylib").symlink_to(library)
        (tmp_path / "bundle" / "Current").symlink_to(real, target_is_directory=True)
        (tmp_path / "bundle" / "dangling").symlink_to(tmp_path / "missing")
    except (OSError, NotImplementedError):
        pytest.skip("this platform or account cannot create symlinks")
    try:
        (real / "hard-link.dylib").hardlink_to(library)
    except (OSError, NotImplementedError):
        pass
    assert check(tmp_path / "bundle", .00011) == 110
    with pytest.raises(ValueError, match="exceeds"):
        check(tmp_path / "bundle", .000109)
    # A directory of nothing but links holds no artifact bytes and fails closed.
    links_only = tmp_path / "links-only"
    links_only.mkdir()
    (links_only / "link").symlink_to(library)
    with pytest.raises(ValueError, match="no artifacts"):
        check(links_only)


def test_icons_have_valid_container_headers(tmp_path):
    import struct

    script("make_icons").generate(tmp_path)
    assert (tmp_path / "icon.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (tmp_path / "icon.ico").read_bytes()[:6] == struct.pack("<HHH", 0, 1, 1)
    icns = (tmp_path / "icon.icns").read_bytes()
    assert icns[:4] == b"icns"
    assert struct.unpack(">I", icns[4:8])[0] == len(icns)


def test_build_preserves_framework_symlinks(tmp_path, monkeypatch):
    import os

    if os.name != "posix":
        pytest.skip("framework symlinks are a macOS/POSIX build concern")
    module = script("build_sidecar")
    source = tmp_path / "model"
    model(source)
    output = tmp_path / "output"

    def fake_freeze(command, **kwargs):
        directory = Path(command[command.index("--distpath") + 1]) / "seekr-sidecar"
        directory.mkdir(parents=True)
        (directory / "runtime.bin").write_bytes(b"native library")
        (directory / "framework-link").symlink_to("runtime.bin")

    monkeypatch.setattr(module.subprocess, "run", fake_freeze)
    monkeypatch.setattr(
        module.sys, "argv",
        ["build_sidecar.py", "--model-dir", str(source), "--out", str(output)],
    )
    module.main()
    assert (output / "framework-link").is_symlink()
    assert (output / "framework-link").read_bytes() == b"native library"
    assert json.loads((output / "model/seekr-model.json").read_text())["backend"] == "onnx"
