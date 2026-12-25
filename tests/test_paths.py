"""Platform directory resolution."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from seekr import config, paths


class PathsTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "linux paths")
    def test_linux_paths_unchanged(self) -> None:
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": "/x/cfg", "XDG_DATA_HOME": "/x/data"}):
            self.assertEqual(paths.config_dir(), Path("/x/cfg/seekr"))
            self.assertEqual(config.default_db_path(), Path("/x/data/seekr/index.db"))
            self.assertEqual(config.default_data_dir(), Path("/x/data/seekr"))
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("pathlib.Path.home", return_value=Path("/h")),
        ):
            self.assertEqual(paths.config_dir(), Path("/h/.config/seekr"))
            self.assertEqual(paths.data_dir(), Path("/h/.local/share/seekr"))

    def test_seekr_config_takes_precedence(self) -> None:
        with mock.patch.dict(os.environ, {"SEEKR_CONFIG": "/etc/s.toml"}):
            self.assertEqual(config.default_config_path(), Path("/etc/s.toml"))

    @unittest.skipUnless(sys.platform == "win32", "windows paths")
    def test_windows_paths_under_localappdata(self) -> None:
        self.assertIn("AppData\\Local", str(paths.data_dir()))

    def test_service_file_in_state_dir(self) -> None:
        with mock.patch.dict(os.environ, {"XDG_STATE_HOME": "/x/state"}, clear=True):
            self.assertEqual(
                paths.service_file(platform="linux"), Path("/x/state/seekr/service.json")
            )
            self.assertEqual(paths.state_dir(platform="linux"), Path("/x/state/seekr"))

    def test_explicit_state_profile_overrides_all_platforms(self) -> None:
        with mock.patch.dict(os.environ, {"SEEKR_STATE_DIR": "/isolated/state"}):
            for platform in ("linux", "darwin", "win32"):
                self.assertEqual(
                    paths.service_file(platform=platform),
                    Path("/isolated/state/service.json").resolve(),
                )

    def test_explicit_data_profile_overrides_all_platforms(self) -> None:
        with mock.patch.dict(os.environ, {"SEEKR_DATA_DIR": "/isolated/data"}):
            for platform in ("linux", "darwin", "win32"):
                self.assertEqual(
                    paths.data_dir(platform=platform),
                    Path("/isolated/data").resolve(),
                )
            self.assertEqual(
                config.default_db_path(),
                Path("/isolated/data").resolve() / "index.db",
            )

    def test_empty_seekr_data_dir_is_ignored(self) -> None:
        with mock.patch.dict(
            os.environ, {"SEEKR_DATA_DIR": "", "XDG_DATA_HOME": "/x/data"}
        ):
            self.assertEqual(paths.data_dir(platform="linux"), Path("/x/data/seekr"))

    def test_seekr_data_dir_expands_user(self) -> None:
        with mock.patch.dict(os.environ, {"SEEKR_DATA_DIR": "~/seekr-data"}):
            self.assertEqual(
                paths.data_dir(platform="darwin"),
                Path("~/seekr-data").expanduser().resolve(),
            )

    def test_windows_dirs_are_local_not_roaming(self) -> None:
        def fake_folder(csidl: str) -> str:
            return {
                "CSIDL_LOCAL_APPDATA": "C:\\Users\\u\\AppData\\Local",
                "CSIDL_APPDATA": "C:\\Users\\u\\AppData\\Roaming",
            }[csidl]

        with mock.patch("platformdirs.windows.get_win_folder", fake_folder):
            for result in (
                paths.config_dir(platform="win32"),
                paths.data_dir(platform="win32"),
                paths.state_dir(platform="win32"),
                paths.cache_dir(platform="win32"),
                paths.service_file(platform="win32"),
            ):
                text = str(result).replace("/", "\\")
                self.assertIn("AppData\\Local\\seekr", text)
                self.assertNotIn("Roaming", text)
            self.assertEqual(paths.service_file(platform="win32").name, "service.json")

    def test_darwin_dirs_under_library(self) -> None:
        # Set the home folder as the OS does (USERPROFILE on Windows): without HOME,
        # platformdirs may read the password database instead of calling expanduser.
        home = {"HOME": "/Users/u", "USERPROFILE": "/Users/u"}
        with mock.patch.dict(os.environ, home, clear=True):
            self.assertEqual(
                paths.data_dir(platform="darwin"),
                Path("/Users/u/Library/Application Support/seekr"),
            )
            self.assertEqual(
                paths.service_file(platform="darwin").parent,
                paths.state_dir(platform="darwin"),
            )
            self.assertIn("Library", str(paths.state_dir(platform="darwin")))


if __name__ == "__main__":
    unittest.main()
