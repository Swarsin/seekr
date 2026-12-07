"""Run behavioral flow-controller tests using existing Node, never install it."""

import subprocess
from pathlib import Path

import pytest

from test_web_assets_static import _find_node


def test_wizard_and_settings_behavior():
    node = _find_node()
    if node is None:
        pytest.skip("Node is not installed")
    tests = Path(__file__).parent / "js"
    subprocess.run(
        [node, "--test", str(tests / "flows.test.cjs"), str(tests / "app.test.cjs")],
        check=True, timeout=20,
    )
