"""Genuine end-to-end browser acceptance test for the desktop-facing flows.

The driver is ``tests/browser/drive.mjs``: Node built-ins plus the Chrome
DevTools Protocol, using the real packaged assets served by a real
``seekr service`` process and the real cached ONNX embedding model.  No
Playwright, Selenium or npm package is needed.

The test never prints the service token.  The browser obtains its own session
token from the page, exactly as a person using the UI does.
"""

from __future__ import annotations

import glob
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TextIO

import pytest

from seekr import demo_course_path, onnx_backend

pytestmark = pytest.mark.slow

_MODEL = "BAAI/bge-small-en-v1.5"
_SCREENSHOTS = (
    "wizard-ready",
    "search-preview",
    "settings",
    "quick-search",
    "main-390",
    "settings-390",
    "dark-390",
)


def _find_browser() -> Path | None:
    def usable(candidate: Path) -> bool:
        return candidate.is_file() and os.access(candidate, os.X_OK)

    for variable in ("SEEKR_TEST_BROWSER", "CHROME_PATH"):
        raw = os.environ.get(variable)
        if raw:
            candidate = Path(raw).expanduser()
            if usable(candidate):
                return candidate
    home = Path.home()
    patterns = (
        home / ".cache" / "ms-playwright" / "chromium-*" / "chrome-linux64" / "chrome",
        home / ".cache" / "ms-playwright" / "chromium-*" / "chrome-linux" / "chrome",
    )
    for pattern in patterns:
        for match in sorted(glob.glob(str(pattern))):
            candidate = Path(match)
            if usable(candidate):
                return candidate
    return None


def _find_node() -> str | None:
    found = shutil.which("node")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "node"
    return str(candidate) if candidate.is_file() else None


def _model_dir() -> Path:
    try:
        files = onnx_backend.resolve_model_files(
            _MODEL,
            onnx_backend.ONNX_EMBED_FILES,
            onnx_backend.ONNX_EMBED_OPTIONAL_FILES,
        )
    except Exception as exc:  # noqa: BLE001 - a missing cache is a clean skip
        pytest.skip(f"{_MODEL} ONNX files are not resolvable offline: {exc}")
    config = files.get("config.json")
    if config is None or not config.is_file():
        pytest.skip(f"{_MODEL} config.json is not resolvable offline")
    return config.parent


def _readline(stream: TextIO, timeout: float) -> str:
    """Read one line without hanging forever when the service cannot start."""
    lines: queue.Queue[str | None] = queue.Queue()

    def worker() -> None:
        try:
            lines.put(stream.readline())
        except Exception:  # noqa: BLE001 - reported as a failed handshake
            lines.put(None)

    threading.Thread(target=worker, name="seekr-handshake-reader", daemon=True).start()
    try:
        value = lines.get(timeout=timeout)
    except queue.Empty:
        raise AssertionError("the service did not print a ready handshake") from None
    if value is None:
        raise RuntimeError("could not read the service handshake")
    return value


def _stop_service(process: subprocess.Popen[str]) -> None:
    if process.stdin is not None:
        try:
            process.stdin.close()
        except OSError:
            pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    if process.stdout is not None:
        process.stdout.close()


def _run_driver(
    command: list[str], env: dict[str, str], timeout: float = 300
) -> tuple[int, str, str]:
    """Run the node driver, killing its whole process group on timeout.

    The driver owns a Chrome process. Killing only Node would orphan Chrome,
    so a POSIX run gets its own session and a timeout tears down that group.
    """
    options: dict[str, object] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "env": env,
    }
    if os.name == "posix":
        options["start_new_session"] = True
    process = subprocess.Popen(command, **options)  # type: ignore[arg-type]
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        stdout, stderr = process.communicate(timeout=30)
        raise AssertionError(
            f"the browser driver timed out after {timeout:g} s"
            + (f"\nstderr: {stderr[-2000:]}" if stderr else "")
        ) from None
    return process.returncode, stdout, stderr


def test_desktop_flows_in_a_real_browser(tmp_path: Path) -> None:
    browser = _find_browser()
    if browser is None:
        pytest.skip("no Chromium/Chrome executable found for the browser test")
    node = _find_node()
    if node is None:
        pytest.skip("Node is not installed")
    model_dir = _model_dir()
    driver = Path(__file__).parent / "browser" / "drive.mjs"
    if not driver.is_file():
        pytest.skip("the browser driver is not present")

    config_dir = tmp_path / "xdg-config" / "seekr"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "config.toml"
    state_dir = tmp_path / "state"
    shots = tmp_path / "screenshots"
    browser_tmp = tmp_path / "browser-tmp"
    browser_tmp.mkdir()
    config_path.write_text(
        "roots = []\n"
        f"db_path = {json.dumps(str(tmp_path / 'index.db'))}\n"
        f'embed_model = "{_MODEL}"\n',
        encoding="utf-8",
    )
    # Chrome's Unix singleton socket has a ~107-byte path limit, and pytest's
    # tmp_path is commonly longer than that. A short alias points at the real
    # browser_tmp so the profile still lives inside pytest's directory.
    browser_tmp_alias: Path | None = None
    if os.name == "posix":
        browser_tmp_alias = Path(
            tempfile.mkdtemp(prefix="seekr-e2e-", dir=tempfile.gettempdir())
        )
        browser_tmp_alias.rmdir()
        browser_tmp_alias.symlink_to(browser_tmp, target_is_directory=True)
    env = dict(os.environ)
    env.update(
        {
            "SEEKR_CONFIG": str(config_path),
            "SEEKR_STATE_DIR": str(state_dir),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg-config"),
            "XDG_DATA_HOME": str(tmp_path / "xdg-data"),
            "XDG_STATE_HOME": str(tmp_path / "xdg-state"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    stderr_path = tmp_path / "service-stderr.log"
    service: subprocess.Popen[str] | None = None
    stderr_file = stderr_path.open("w", encoding="utf-8")
    try:
        service = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "seekr",
                "service",
                "start",
                "--port",
                "0",
                "--handshake-stdout",
                "--watch-stdin",
                "--model-dir",
                str(model_dir),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            env=env,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        ready_line = _readline(service.stdout, timeout=30)
        assert ready_line, f"no ready handshake; service stderr is in {stderr_path}"
        handshake = json.loads(ready_line)
        del ready_line
        event = handshake.get("event")
        pid = handshake.get("pid")
        port = handshake.get("port")
        token_present = isinstance(handshake.get("token"), str) and bool(handshake["token"])
        del handshake
        assert event == "ready"
        assert pid == service.pid
        assert isinstance(port, int) and 0 < port < 65536
        assert token_present

        driver_env = dict(env)
        driver_env["CHROME_PATH"] = str(browser)
        driver_env["TMPDIR"] = str(browser_tmp)
        driver_env["TEMP"] = str(browser_tmp)
        driver_env["TMP"] = str(browser_tmp)
        if browser_tmp_alias is not None:
            driver_env["SEEKR_CHROME_TMPDIR"] = str(browser_tmp_alias)
        returncode, stdout, stderr = _run_driver(
            [
                node,
                str(driver),
                f"http://127.0.0.1:{port}",
                str(demo_course_path()),
                str(shots),
            ],
            driver_env,
        )
        result_lines = [
            line for line in stdout.splitlines() if line.startswith("RESULT ")
        ]
        assert returncode == 0, (
            "the browser driver failed"
            + (f": {result_lines[-1]}" if result_lines else "")
            + (f"\nstderr: {stderr[-2000:]}" if stderr else "")
        )
        assert len(result_lines) == 1, (
            "expected exactly one RESULT line from the browser driver, got "
            f"{len(result_lines)}"
        )
        payload = json.loads(result_lines[0][len("RESULT "):])
        assert payload.get("ok") is True, result_lines[0]
        assert "files" in str(payload.get("summary", "")).lower()
        assert payload.get("firstHit")
        assert payload.get("highlightedTerms", 0) >= 1
        assert payload.get("previewChars", 0) > 0
        assert 1 <= payload.get("quickCount", 0) <= 8
        assert payload.get("quickPreviewTitle")
        assert payload.get("consoleErrors") == []
        missing = [
            name
            for name in _SCREENSHOTS
            if not (shots / f"{name}.png").is_file()
            or (shots / f"{name}.png").stat().st_size == 0
        ]
        assert missing == [], f"missing screenshots: {missing}"
        print("browser acceptance: " + json.dumps(payload, sort_keys=True))
    finally:
        if service is not None:
            _stop_service(service)
        stderr_file.close()
        if browser_tmp_alias is not None:
            browser_tmp_alias.unlink(missing_ok=True)
        deadline = time.monotonic() + 5
        while (state_dir / "service.json").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not (state_dir / "service.json").exists(), (
            "the service discovery file survived shutdown"
        )
