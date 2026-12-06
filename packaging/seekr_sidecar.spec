# Build with the default ONNX dependencies only; never freeze a CUDA/Torch venv.
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

root = Path(SPECPATH).parent
datas = collect_data_files("seekr")
binaries = []
hiddenimports = []
for package in ("onnxruntime", "tokenizers", "sqlite_vec", "pymupdf",
                "tree_sitter_language_pack", "docx", "pptx", "snowballstemmer"):
    data, binary, hidden = collect_all(package)
    datas += data
    binaries += binary
    hiddenimports += hidden
hiddenimports += collect_submodules("watchdog.observers")
a = Analysis([str(root / "packaging/sidecar_entry.py")], pathex=[str(root / "src")], binaries=binaries,
             datas=datas, hiddenimports=hiddenimports,
             excludes=["torch", "sentence_transformers", "transformers", "pytest"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="seekr-sidecar", console=True)
coll = COLLECT(exe, a.binaries, a.datas, name="seekr-sidecar")
