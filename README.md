# seekr

Private, offline hybrid keyword and semantic search for your notes, PDFs, Word documents, slides, Jupyter notebooks, HTML, LaTeX and Org files, code, and lecture transcripts — stored in a single SQLite file on your machine.

[![CI](https://github.com/Swarsin/seekr/actions/workflows/ci.yml/badge.svg)](https://github.com/Swarsin/seekr/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/seekr-search?logo=pypi&logoColor=white)](https://pypi.org/project/seekr-search/)
[![Python](https://img.shields.io/pypi/pyversions/seekr-search?logo=python&logoColor=white)](https://pypi.org/project/seekr-search/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/Swarsin/seekr/blob/main/LICENSE)

![seekr CLI demo](https://raw.githubusercontent.com/Swarsin/seekr/main/docs/img/demo.gif)

## Quickstart

Desktop development is underway, but installers are not released yet. See
[desktop build/acceptance notes](https://github.com/Swarsin/seekr/blob/main/desktop/README.md); the CLI/web quickstart below
remains the supported installation path.

Requires Python 3.11+ on Linux, Windows, or macOS with SQLite loadable extension support (on macOS use Homebrew or a uv-managed Python; see [Install on Windows and macOS](https://github.com/Swarsin/seekr/blob/main/docs/install-windows-macos.md)). Note that the PyPI distribution name is `seekr-search`, while the command, Python import name, and config/data directories stay `seekr`.

```bash
pipx install seekr-search
seekr init ~/Documents/ai-course
seekr search "bias variance tradeoff" --module machine-learning
```

`seekr init` writes `config.toml` to your config directory (`~/.config/seekr` on Linux; see [where files live](https://github.com/Swarsin/seekr/blob/main/docs/install-windows-macos.md#where-files-live) for Windows and macOS), explicitly prompts to download `BAAI/bge-small-en-v1.5` (~130 MB of ONNX model files) and tree-sitter code grammars (via `seekr models pull`), and builds your initial index. The default install runs the models with ONNX Runtime on the CPU and is about 350 MB on disk — no PyTorch required. Want to try it before pointing at your own folders? Run `seekr init --demo` to copy and index the packaged sample course; add `--no-download` to skip downloads on an already provisioned machine, or `--model-dir /path/to/model` to use a local model directory instead. Use `seekr models pull --rerank` / `--all`, `seekr models status`, and `seekr doctor` to inspect local readiness.

### Upgrading from 0.2.0

`seekr daemon` is replaced by `seekr service`. After `pipx upgrade seekr-search`, stop any running `seekr daemon` (Ctrl+C in its terminal, or `systemctl --user restart seekr` if it runs from the systemd unit) so the new code takes over; `seekr service start` refuses to start while an old daemon is still live. If you installed [`contrib/seekr.service`](https://github.com/Swarsin/seekr/blob/main/contrib/seekr.service), change its line to `ExecStart=%h/.local/bin/seekr service start --port 8000` and run `systemctl --user daemon-reload` before 0.4.0, which removes the `seekr daemon` alias.

### GPU / PyTorch backend

The default ONNX Runtime backend gives the same results as PyTorch (mean cosine similarity 1.000 on 1,000 chunks, identical reranker order; see [`docs/benchmarks.md`](https://github.com/Swarsin/seekr/blob/main/docs/benchmarks.md)). To run the models with PyTorch instead — for example on a CUDA GPU — install the extra and switch the backend; existing indexes keep working without a reindex:

```bash
pipx install 'seekr-search[torch]'     # or: pipx inject seekr-search sentence-transformers
echo 'embed_backend = "torch"' >> ~/.config/seekr/config.toml
seekr models pull
```

## What it does

- **CLI (`seekr`)** — one-command setup (`seekr init`, `seekr init --demo`), explicit offline asset provisioning (`seekr models pull`, `seekr models status`), incremental indexing (`seekr index`, `seekr reindex`, `seekr status`), hybrid/keyword/vector queries with `--module`, `--week`, `--material` (`lecture`, `notes`, `past_paper`, `coursework`, `lab`), `--kind`, `--since`, `--path`, `--rerank`, `--spread` (cross-module/week appearance summary), `--json`, `--explain`, stemmed term highlights, and offline `"Did you mean"` spelling suggestions, related-file lookup (`seekr similar`), interactive opening (`seekr pick`, `seekr open` with Windows app launch via `wslview` / `explorer.exe` under WSL; on Windows and macOS PDFs and Office files open in their default app, while code and text files open in `$EDITOR`, Notepad or the macOS text editor so a script is never run; `$SEEKR_OPENER` overrides the opener everywhere), and shell completions (`seekr completion bash|zsh|fish`).
- **Web UI (`seekr web`)** — starts (or reuses) the background service and prints its address; local-only browser workspace (`http://127.0.0.1:8000` by default; `--foreground` serves in the terminal, `--open-browser` opens it, and `/quick` provides a compact keyboard launcher) with a masthead status popover, first-run setup and one-click model download, folder add/remove management, **Module** / **Week** / **Material** / file-type / date filters, collapsible **Topics by week** term chips, pinned study topics, **Appears in** cross-course spread chips, clickable **"Did you mean"** suggestions, stacked result cards with material badges and highlighted snippets, responsive side-by-side or slide-over passage and PDF page preview, and one-click file opening or location copying (with WSL Windows/POSIX path toggle). See [`docs/web.md`](https://github.com/Swarsin/seekr/blob/main/docs/web.md) and [`docs/web-api.md`](https://github.com/Swarsin/seekr/blob/main/docs/web-api.md).
- **Service (`seekr service start|stop|status`)** — one loopback service that keeps the embedding model warm, serves the web UI and CLI/MCP queries (falling back automatically to local search when stopped), and watches configured roots for file changes—automatically switching to polling (`poll_interval_seconds`, default `15`s) on Windows drives (`9p`/`drvfs`) and network mounts (`cifs`, `smb3`, `nfs`, `fuse.sshfs`); includes start-at-login examples for [systemd](https://github.com/Swarsin/seekr/blob/main/contrib/seekr.service), [Task Scheduler](https://github.com/Swarsin/seekr/blob/main/contrib/seekr-task.ps1) and [launchd](https://github.com/Swarsin/seekr/blob/main/contrib/com.seekr.service.plist), and [`contrib/seekr-popup.sh`](https://github.com/Swarsin/seekr/blob/main/contrib/seekr-popup.sh) (Hyprland/rofi launcher). `seekr daemon` is a deprecated alias for `seekr service start` and will be removed in 0.4.0; its old Unix-socket fast path is Linux-only; `seekr status` reports the service state.
- **MCP (`seekr mcp`)** — newline-delimited JSON-RPC 2.0 stdio server exposing `search`, `similar`, `get_section` (read a stored chunk or section by locator, chunk index, or from the start of a document) and `list_modules` (module, document, chunk and week counts) tools, plus a `seekr://modules` resource with the same module listing, for coding agents with zero implicit network calls and stderr-only diagnostics.

![seekr web UI](https://raw.githubusercontent.com/Swarsin/seekr/main/docs/img/web.png)

## Use with Claude Code / Cursor

Register `seekr` in Claude Code with one command:

```bash
claude mcp add seekr -- seekr mcp
```

Or add the stdio MCP server block to Claude Desktop, Cursor, or any MCP host configuration:

```json
{
  "mcpServers": {
    "seekr": {
      "command": "seekr",
      "args": ["mcp"]
    }
  }
}
```

If `seekr` is installed inside a dedicated virtualenv (such as `pipx`), set `"command"` to the full path of that environment's `seekr` binary (`~/.local/bin/seekr` for `pipx` on Linux and macOS; `where seekr` on Windows). Each client's documentation says where its configuration file lives. The server exposes `search` (`query`, `k`, `mode`, `per_file`, `rerank`, `path`, `kind`, `since`, `module`, `week`, `material`, `explain`, `spread`), `similar` (`path`, `k`, `per_file`, `path_prefix`, `kind`, `since`, `module`, `week`, `material`), `get_section` (`path`, `locator`, `chunk_index`, `context_chunks`), and `list_modules` (no arguments), and serves the `seekr://modules` resource.

## How it works

```text
PDF / Markdown / HTML / LaTeX (.tex) / Org / Word (.docx) /
PowerPoint (.pptx) / Jupyter (.ipynb) / code / transcripts /
text (UTF-8, UTF-8/UTF-16 BOM, latin-1 fallback)
                  │
                  ▼
        extract text units + locators + module/week labels
                  │
                  ▼
  chunk: word windows (300/450/50), heading sections,
  tree-sitter AST chunks, transcript cues, slide/cell blocks
                  │
                  ▼
  batched embed locally with ONNX Runtime (BAAI/bge-small-en-v1.5,
  384-d L2-normalised, int8 quantized by default in sqlite-vec)
                  │
                  ▼
        one SQLite WAL index (schema v3)
        ├── documents (indexed on kind/mtime_ns and module/week) + chunks + meta
        ├── chunks_fts (external-content FTS5, porter unicode61)
        └── chunks_vec (sqlite-vec vec0 KNN + scalar filters)
                  ▲
                  │
query ──► BGE query prefix + embed locally
          ├──► FTS5 BM25 (path/kind/since/module/week SQL filters) ──┐
          └──► vec0 KNN or filtered scalar L2 search ────────────────┴──► RRF (k=60)
                                                                               │
                                                                               ▼
                                                                    optional cross-encoder rerank
                                                                               │
                                                                               ▼
                                                        stemmed highlights + optional --spread
                                                                               │
                                                                               ▼
                                                     CLI, web preview, background service, or `seekr mcp`
```

Indexing runs in batches (up to 64 files / 128 chunks per transaction) and keys each chunk by the SHA-256 of its normalised text, so unchanged passages reuse stored vectors across edits and renames. Configuration lives at `$XDG_CONFIG_HOME/seekr/config.toml` (`roots`, `db_path`, `ignore_globs`, `embed_model`, `rerank_model`, `embed_backend`, `vector_quant`, `course_structure`, `week_pattern`, `poll_interval_seconds`, `ocr_mode`, `ocr_min_words`), and `schema_version = 3` migrates older v1/v2 and `float32` databases inside an atomic transaction. Once models are cached locally, `seekr.offline` sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` and disables telemetry; the ONNX backend reads model files straight from the local cache, and the optional PyTorch backend passes `local_files_only=True` and rejects `trust_remote_code`; network access happens only during explicit `seekr models pull` (or the setup download button) and BEIR dataset converters in `eval/beir_*.py` unless `--no-download` is passed.

## Benchmarks

- Hybrid retrieval achieves the best 3-dataset macro-average `ndcg@10` across BEIR SciFact, NFCorpus, and FiQA (`0.4847` vs `0.4176` keyword and `0.4827` vector).
- Default `int8` quantization halves index DB size (`22.35 MiB` vs `44.88 MiB` at 20k chunks) with negligible quality change (`-0.06` pts macro-avg on SciFact+NFCorpus).
- Warm hybrid search runs at ~`11 ms` p95 (`11.39 ms` at 20k chunks, excluding query embedding).

See [`docs/benchmarks.md`](https://github.com/Swarsin/seekr/blob/main/docs/benchmarks.md) for full BEIR tables, single-variable ablations, latency/throughput numbers, 100k-chunk scale results, Windows-drive (`9p`/DrvFS) sync timings, and design notes, and [`docs/eval.md`](https://github.com/Swarsin/seekr/blob/main/docs/eval.md) to evaluate your own corpus.

## Limitations

- Scanned image-only PDFs are indexed without text by default. Set `ocr_mode` to `auto`, `tesseract`, or `rapidocr` for optional offline OCR of pages below `ocr_min_words` embedded words; install `rapidocr_onnxruntime` or the Tesseract executable, and `seekr doctor` reports which backend is ready.
- Runs natively on Linux, Windows and macOS (and WSL2). On macOS, Python must support loadable SQLite extensions (python.org builds do not); run `seekr doctor` to check. The legacy `seekr daemon` Unix-socket fast path is Linux-only and disabled on Windows and macOS.
- Legacy binary Office files (`.doc`, `.ppt`) are skipped with a warning; convert them to `.docx` or `.pptx` to index them.
- No LLM answer generation — seekr retrieves and locates source passages rather than synthesizing prose answers.
- Long conversational queries can still take longer than terse ones: FTS5 tries all-term matches first and falls back to any-term matching, and a query whose words are not in the index reports offline `did_you_mean` spelling suggestions.
- Filtered vector queries (`--path`, `--kind`, `--since`, `--module`, `--week`, `seekr similar`) use sqlite-vec's exact `vec_distance_L2` scalar scan so filters apply before top-k selection, scaling linearly with matching chunk count.
- Transcript locators format timestamps in `open` links as labels without seeking external media players.

## Development

```bash
pip install -e ".[dev]"          # add ,torch to also test the PyTorch backend
ruff check .
pytest -m "not slow"
node --test tests/js             # web UI behavioral tests
pytest -m slow          # real cached models, sqlite-vec int8, and 100k scale test
```

CI ([`.github/workflows/ci.yml`](https://github.com/Swarsin/seekr/blob/main/.github/workflows/ci.yml)) runs `ruff check .` and `pytest -m "not slow"` (which also runs `tests/js` when Node is installed) on Python 3.11–3.13 on Ubuntu, Windows and macOS, the default suite again in a wheel install without PyTorch, and wheel installation checks.

## License

MIT. See [`LICENSE`](https://github.com/Swarsin/seekr/blob/main/LICENSE).
