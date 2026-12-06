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
                   SEEKR_STATE_DIR=str(root / "state"))
        child = subprocess.Popen(
            [str(executable.resolve()), "service", "start", "--port", "0",
             "--handshake-stdout", "--watch-stdin", "--model-dir", str(bundle / "model")],
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
        )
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
            if job["state"] != "succeeded":
                raise RuntimeError("frozen index failed")
            if not request("/api/search", {"query": "bias variance"})["hits"]:
                raise RuntimeError("frozen search returned no hits")
            child.stdin.close()
            if child.wait(timeout=5) != 0:
                raise RuntimeError("sidecar exited unsuccessfully")
            if (root / "state/service.json").exists():
                raise RuntimeError("sidecar left its discovery file after EOF")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    smoke(parser.parse_args().bundle.resolve())
    print("Frozen index/search and EOF shutdown passed")
