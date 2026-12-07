"""Revision-safe settings edits operate on temporary profiles only."""

import os
from unittest import mock

import pytest

from seekr import web_config
from seekr.web_contract import ApiError


def test_settings_preserve_comments_and_regex(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        '# owner comment\nroots = []\nweek_pattern = "week(\\\\d+)"  # keep\n'
        'course_structure = true\nembed_model = "unchanged"\n'
    )
    revision = web_config.config_revision(path)
    result = web_config.set_config_values(
        path, {"week_pattern": "week#(\\d+)", "poll_interval_seconds": 3}, revision
    )
    assert '# keep' in path.read_text()
    assert 'embed_model = "unchanged"' in path.read_text()
    assert result["week_pattern"] == "week#(\\d+)"
    assert result["poll_interval_seconds"] == 3
    assert web_config.config_values(path) == result
    # Editing a regex containing # does not lose its following comment.
    web_config.set_config_values(path, {"week_pattern": "wk(\\d+)"}, result["revision"])
    assert "# keep" in path.read_text()


@pytest.mark.parametrize("values", [
    {"week_pattern": "["}, {"week_pattern": "no-capture"},
    {"poll_interval_seconds": True}, {"poll_interval_seconds": 0},
    {"course_structure": "false"}, {"db_path": "other.db"},
])
def test_settings_reject_invalid_values_without_writes(tmp_path, values):
    path = tmp_path / "config.toml"
    path.write_text("roots = []\n")
    original = path.read_bytes()
    with pytest.raises(ApiError) as error:
        web_config.set_config_values(path, values, web_config.config_revision(path))
    assert error.value.status == 400
    assert path.read_bytes() == original


def test_settings_stale_revision_and_external_edit(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("roots = []\n")
    with pytest.raises(ApiError, match="config changed"):
        web_config.set_config_values(path, {}, "stale")
    revision = web_config.config_revision(path)
    with (
        mock.patch.object(web_config, "_current_raw", return_value=b"# external\n"),
        pytest.raises(ApiError) as error,
    ):
        web_config.set_config_values(path, {"course_structure": False}, revision)
    assert error.value.code == "stale_config"
    assert path.read_text() == "roots = []\n"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(os, "fchmod"), reason="fchmod is POSIX-only"
)
def test_settings_preserve_existing_config_mode(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("roots = []\n")
    path.chmod(0o640)
    revision = web_config.config_revision(path)
    web_config.set_config_values(path, {"course_structure": False}, revision)
    assert path.stat().st_mode & 0o777 == 0o640
