"""Real-process parent crash closes owned service stdin, on every host OS."""

import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from seekr.service_discovery import read_service_info


def test_parent_crash_stops_owned_service_without_a_shutdown_request(tmp_path):
    state = tmp_path / "state"
    config = tmp_path / "config.toml"
    config.write_text(
        'roots = []\nembed_model = "fake"\n'
        f"db_path = {json.dumps(str(tmp_path / 'index.db'))}\n", encoding="utf-8",
    )
    env = dict(os.environ, SEEKR_CONFIG=str(config), SEEKR_STATE_DIR=str(state),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    parent = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("service_parent.py"))],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        encoding="utf-8",
    )
    lines = queue.Queue()
    reader = threading.Thread(target=lambda: lines.put(parent.stdout.readline()), daemon=True)
    reader.start()
    try:
        # Only safe PID/port fields reach this test's output channel.
        info = json.loads(lines.get(timeout=15))
        assert set(info) == {"pid", "port"}
        assert read_service_info(state / "service.json").pid == info["pid"]
        parent.kill()  # crash the synthetic app, not the service
        parent.wait(timeout=5)
        deadline = time.monotonic() + 10
        while (state / "service.json").exists() and time.monotonic() < deadline:
            time.sleep(.05)
        assert not (state / "service.json").exists(), "service did not clean up after parent EOF"
        with socket.socket() as connection:
            connection.settimeout(1)
            assert connection.connect_ex(("127.0.0.1", info["port"])) != 0
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        reader.join(timeout=5)
        parent.stdout.close()
        # Failure cleanup is scoped to the synthetic service discovery record.
        owned = read_service_info(state / "service.json")
        if owned is not None:
            import urllib.request

            request = urllib.request.Request(
                f"http://127.0.0.1:{owned.port}/api/shutdown", data=b"{}",
                headers={"X-Seekr-Token": owned.token, "Content-Type": "application/json"},
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=2):
                pass
