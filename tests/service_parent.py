"""Synthetic desktop parent used only by the crash/EOF regression test."""

import json
import subprocess
import sys
import time

CHILD = """
import sys
from seekr.embed import FakeEmbedder
from seekr.service import SeekrService
service = SeekrService(
    handshake_stdout=True, watch_stdin=True,
    embedder_factory=lambda cfg: FakeEmbedder(),
)
service.start()
service.serve_forever()
"""

if __name__ == "__main__":
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8",
    )
    info = json.loads(child.stdout.readline())
    if info["event"] != "ready" or info["pid"] != child.pid:
        child.kill()
        child.wait()
        raise RuntimeError("test parent did not create its own service")
    # Never forward the token, even from this synthetic service.
    print(json.dumps({"pid": child.pid, "port": info["port"]}), flush=True)
    while True:
        time.sleep(1)
