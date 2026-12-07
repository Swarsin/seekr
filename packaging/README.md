# Frozen service (development)

The package version stays 0.3.1, the current PyPI release. This is not a released desktop app.

Use a clean environment with the project's **default ONNX dependencies**, not
the Torch extra. PyInstaller is an additional owner-installed build tool; the
scripts never install anything. On macOS use a uv-managed or Homebrew Python
with SQLite extension loading, not python.org/actions/setup-python.

Provision `BAAI/bge-small-en-v1.5` explicitly on the build machine using
`seekr models pull --yes`. Pass its local snapshot directory to:

```text
python packaging/build_sidecar.py --model-dir <snapshot> --out dist/seekr-sidecar
python packaging/smoke_sidecar.py dist/seekr-sidecar
python packaging/check_size.py dist/seekr-sidecar --max-mb 400
```

The build never downloads; it refuses missing BGE CLS pooling metadata. Model
resources follow `seekr.onnx_backend`'s file lists, preserving the embedding
identity. Only the embedding model is bundled, not a reranker.
The generated `seekr-model.json` binds the bundle to the BGE model and ONNX
backend. A shared config naming another model/backend is refused rather than
silently storing incorrectly identified vectors.
PyInstaller's
one-directory output retains native libraries and packaged UI/demo resources.
Build separately on Windows x64, macOS arm64 and macOS x86_64.

The smoke script uses an explicit temporary config/index, empty Hugging Face
cache and `SEEKR_STATE_DIR` (an explicit state-directory override, supported on
all platforms). No owner discovery/config/index is used. It requires a `ready`
handshake at the current package version, indexes/searches the demo course,
closes stdin, and checks process/discovery cleanup. It never logs the token.

Run the hard 500 MB gate against each **installer**, not the aggregate of all
installers. The target is <=300 MB. Measured bundle/installer sizes, real frozen
smoke results and native execution are still acceptance gates, not established
by the offline unit tests.
