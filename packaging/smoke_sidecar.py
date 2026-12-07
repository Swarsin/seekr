"""Exercise a real frozen bundle with an empty profile and no model cache.

Never prints the handshake or token. Closing the parent's pipe is the shutdown
channel; the timeout path terminates only the child this script created.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

# Real documents in the packaged demo course, each with a keyword found in that
# file and no other file of its kind. A keyword hit restricted to the kind
# proves the frozen extractor (PyMuPDF, python-docx, python-pptx) read its text.
EXTRACTION_CHECKS = (
    ("pdf", "induction", "4CCS1LGC-logic/week2/structural-induction-and-soundness.pdf"),
    ("pdf", "partitioned", "data-structures/week3/hashing-in-graph-algorithms.pdf"),
    ("pdf", "boosting", "machine-learning/week4/ensemble-methods-handout.pdf"),
    ("word", "subproof", "4CCS1LGC-logic/week2/natural-deduction-worksheet.docx"),
    ("slides", "dijkstra", "data-structures/week3/shortest-paths-dijkstra-slides.pptx"),
)


STACK_DUMP_INTERVAL_S = 10


def smoke(bundle: Path) -> None:
    from seekr import __version__

    executable = bundle / ("seekr-sidecar.exe" if sys.platform == "win32" else "seekr-sidecar")
    course = bundle / "_internal/seekr/demo_course"
    if not (course / "SOURCES.md").is_file():
        raise RuntimeError("bundle is missing its packaged demo course")
    with tempfile.TemporaryDirectory(prefix="seekr-smoke-") as temporary:
        root = Path(temporary)
        config = root / "config.toml"
        config.write_text(
            f"roots = [{json.dumps(str(course))}]\n"
            f"db_path = {json.dumps(str(root / 'index.db'))}\n",
            encoding="utf-8",
        )
        env = dict(os.environ, SEEKR_CONFIG=str(config), HF_HOME=str(root / "hf"),
                   HF_HUB_CACHE=str(root / "hf/hub"), HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                   # Frozen seekr.paths supports this private, explicit profile.
                   SEEKR_STATE_DIR=str(root / "state"),
                   # sidecar_entry.py dumps all thread stacks while this runs.
                   SEEKR_STACK_DUMP_AFTER_S=str(STACK_DUMP_INTERVAL_S))
        stderr_path = root / "sidecar-stderr.log"
        stderr_file = open(stderr_path, "w", encoding="utf-8")  # noqa: SIM115 - closed below
        child = subprocess.Popen(
            [str(executable.resolve()), "service", "start", "--port", "0",
             "--handshake-stdout", "--watch-stdin", "--model-dir", str(bundle / "model")],
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=stderr_file, text=True, encoding="utf-8",
        )
        info: dict = {}
        try:
            lines: queue.Queue[str] = queue.Queue()
            reader = threading.Thread(target=lambda: lines.put(child.stdout.readline()), daemon=True)
            reader.start()
            try:
                info = json.loads(lines.get(timeout=30))
            except (queue.Empty, ValueError):
                raise RuntimeError("sidecar did not emit a valid ready handshake") from None
            if info.get("event") != "ready" or info.get("version") != __version__:
                raise RuntimeError("sidecar ownership/version mismatch")
            if info.get("pid") != child.pid:
                raise RuntimeError("sidecar PID mismatch")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

            def request(path: str, body: object = None) -> dict:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{int(info['port'])}{path}",
                    data=None if body is None else json.dumps(body).encode(),
                    headers={"X-Seekr-Token": info["token"], "Content-Type": "application/json"},
                )
                with opener.open(req, timeout=30) as response:
                    return json.load(response)

            # Startup already starts an initial index; wait for its actual lane.
            deadline = time.monotonic() + 180
            while request("/api/status")["activity"]["lane"] != "idle":
                if time.monotonic() > deadline:
                    raise RuntimeError("initial index timed out")
                time.sleep(0.1)
            job_id = request("/api/index", {})["job_id"]
            while True:
                job = request("/api/jobs/" + job_id)
                if job["state"] != "running":
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError("index timed out")
                time.sleep(0.1)
            report = job.get("report") or {}
            if job["state"] != "succeeded" or report.get("error_total"):
                failed = ", ".join(e.get("path", "?") for e in report.get("errors", []))
                raise RuntimeError(f"frozen index failed ({job['state']}): {failed or job.get('error')}")
            if request("/api/status")["index"].get("last_error_count"):
                raise RuntimeError("frozen index recorded extraction errors")
            if not request("/api/search", {"query": "bias variance"})["hits"]:
                raise RuntimeError("frozen search returned no hits")
            for kind, keyword, relative in EXTRACTION_CHECKS:
                expected = (course / relative).resolve()
                hits = request("/api/search", {"query": keyword, "kind": kind,
                                               "mode": "keyword", "k": 5})["hits"]
                if not hits or Path(hits[0]["path"]).resolve() != expected:
                    found = [Path(hit["path"]).name for hit in hits]
                    raise RuntimeError(
                        f"frozen {kind} extraction failed for {relative}: "
                        f"keyword {keyword!r} returned {found or 'no hits'}"
                    )
            child.stdin.close()
            if child.wait(timeout=5) != 0:
                raise RuntimeError("sidecar exited unsuccessfully")
            if (root / "state/service.json").exists():
                raise RuntimeError("sidecar left its discovery file after EOF")
        except BaseException:
            # Let the sidecar's next periodic stack dump land before stopping it.
            if child.poll() is None:
                time.sleep(STACK_DUMP_INTERVAL_S + 1)
            _report_stderr(child, stderr_file, stderr_path, info.get("token"))
            raise
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
            stderr_file.close()


def _report_stderr(child, stderr_file, stderr_path: Path, token: str | None) -> None:
    """Print the sidecar's stderr (including any stack dumps), token removed."""
    if child.poll() is None:
        child.kill()
        child.wait(timeout=5)
    stderr_file.flush()
    text = stderr_path.read_text(encoding="utf-8", errors="replace")
    if token:
        text = text.replace(token, "<token>")
    lines = text.splitlines()
    print(f"--- sidecar stderr ({len(lines)} lines, last 400) ---", file=sys.stderr)
    print("\n".join(lines[-400:]), file=sys.stderr)
    print("--- end sidecar stderr ---", file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    smoke(parser.parse_args().bundle.resolve())
    print("Frozen index, search, PDF/DOCX/PPTX extraction and EOF shutdown passed")
