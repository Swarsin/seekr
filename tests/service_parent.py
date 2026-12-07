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
    # Don't compare info["pid"] with child.pid: in a Windows venv, sys.executable
    # is a launcher that runs the real interpreter as its own child, so the
    # service reports a different PID. The test proves ownership instead by
    # matching the PID against service.json in its private SEEKR_STATE_DIR.
    if info["event"] != "ready":
        child.kill()
        child.wait()
        raise RuntimeError("test parent did not create its own service")
    # Report the PID the service itself announced (not child.pid, see above).
    # Never forward the token, even from this synthetic service.
    print(json.dumps({"pid": info["pid"], "port": info["port"]}), flush=True)
    while True:
        time.sleep(1)
