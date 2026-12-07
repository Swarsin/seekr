# Build with the default ONNX dependencies only; never freeze a CUDA/Torch venv.
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

root = Path(SPECPATH).parent

# Not needed by the sidecar, which never downloads and only reads PDF text:
# - hf_xet: huggingface_hub's Xet download client (~7.5 MB).
# - pymupdf.layout: PyMuPDF's optional ML layout/table models (~52 MB of ONNX
#   files). seekr only calls page.get_text("text") and page.get_pixmap().
# PIL stays: python-pptx imports it unconditionally (pptx/parts/image.py).
EXCLUDED_MODULES = [
    "torch", "sentence_transformers", "transformers", "pytest", "hypothesis",
    "hf_xet", "pymupdf.layout", "onnxruntime.transformers", "onnxruntime.quantization",
    "onnxruntime.tools", "onnxruntime.backend", "onnxruntime.datasets",
]
EXCLUDED_PATHS = (
    "pymupdf/layout/", "hf_xet/", "pymupdf/mupdf-devel/", "hypothesis/",
    "onnxruntime/transformers/", "onnxruntime/quantization/", "onnxruntime/tools/",
    "onnxruntime/backend/", "onnxruntime/datasets/",
)


def excluded(destination):
    destination = destination.replace("\\", "/")
    return any(destination.startswith(prefix) for prefix in EXCLUDED_PATHS)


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
hiddenimports = [name for name in hiddenimports
                 if not any(name == m or name.startswith(m + ".") for m in EXCLUDED_MODULES)]
a = Analysis([str(root / "packaging/sidecar_entry.py")], pathex=[str(root / "src")], binaries=binaries,
             datas=datas, hiddenimports=hiddenimports, excludes=EXCLUDED_MODULES)
# collect_all() adds package data and binaries explicitly, so drop excluded
# destinations from the analysed TOCs too.
a.datas = [entry for entry in a.datas if not excluded(entry[0])]
a.binaries = [entry for entry in a.binaries if not excluded(entry[0])]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="seekr-sidecar", console=True)
coll = COLLECT(exe, a.binaries, a.datas, name="seekr-sidecar")
