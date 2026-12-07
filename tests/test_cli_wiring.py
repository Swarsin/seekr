"""Regression tests for wiring the command modules into the root CLI."""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

from _cli_output import strip_ansi

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CLI_PATH = SRC / "seekr" / "cli.py"
_HAS_TYPER = importlib.util.find_spec("typer") is not None


def _has_fts5() -> bool:
    conn = sqlite3.connect(":memory:")
    try:
        options = {row[0] for row in conn.execute("PRAGMA compile_options")}
    finally:
        conn.close()
    return "ENABLE_FTS5" in options


_HAS_REAL_INDEX = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("sqlite_vec") is not None
    and _has_fts5()
)
_REAL_INDEX_REASON = "numpy, sqlite-vec and FTS5 are required"

COMMAND_MODULES = (
    "cli_daemon",
    "cli_eval",
    "cli_index",
    "cli_init",
    "cli_models",
    "cli_open",
    "cli_search",
    "cli_service",
    "cli_web",
)
MODULE_COMMANDS = (
    "daemon",
    "eval",
    "index",
    "init",
    "reindex",
    "status",
    "pick",
    "open",
    "search",
    "web",
)


class CliRegistrationSourceTests(unittest.TestCase):
    """Cheap contracts that also run when Typer is unavailable."""

    def test_command_modules_are_registered_before_main(self) -> None:
        source = CLI_PATH.read_text(encoding="utf-8")
        main_at = source.index('if __name__ == "__main__":')

        for module in COMMAND_MODULES:
            registration = f"{module}.register(app)"
            with self.subTest(registration=registration):
                self.assertIn(registration, source)
                self.assertLess(
                    source.index(registration),
                    main_at,
                    f"{registration} must run before the __main__ entry point",
                )

    def test_module_registrations_are_one_ordered_block(self) -> None:
        source = CLI_PATH.read_text(encoding="utf-8")
        registrations = [
            line.strip()
            for line in source.splitlines()
            if line.strip().endswith(".register(app)")
        ]

        self.assertEqual(
            registrations,
            [f"{module}.register(app)" for module in COMMAND_MODULES],
        )

    def test_version_and_doctor_remain_registered(self) -> None:
        source = CLI_PATH.read_text(encoding="utf-8")

        self.assertIn("--version", source)
        self.assertIn("def doctor(", source)


@unittest.skipUnless(_HAS_TYPER, "typer is not installed")
class CliRegistrationTests(unittest.TestCase):
    @staticmethod
    def _runner() -> Any:
        from typer.testing import CliRunner

        return CliRunner()

    def _invoke(self, args: list[str]) -> Any:
        from seekr.cli import app

        return self._runner().invoke(app, args)

    def test_root_help_lists_all_commands(self) -> None:
        result = self._invoke(["--help"])
        output = strip_ansi(result.output)

        self.assertEqual(result.exit_code, 0, result.output)
        for command in ("doctor", "models", *MODULE_COMMANDS):
            self.assertIn(command, output)

    def test_all_module_command_names_are_on_the_app(self) -> None:
        from seekr.cli import app

        names = {info.name for info in app.registered_commands if info.name}
        groups = {info.name for info in app.registered_groups if info.name}

        self.assertTrue(
            set(MODULE_COMMANDS) <= names,
            f"missing commands: {sorted(set(MODULE_COMMANDS) - names)}",
        )
        self.assertIn("models", groups)

    def test_models_subcommands_have_help(self) -> None:
        models_help = self._invoke(["models", "--help"])
        self.assertEqual(models_help.exit_code, 0, models_help.output)
        models_output = strip_ansi(models_help.output)
        self.assertIn("pull", models_output)
        self.assertIn("status", models_output)

        pull_help = self._invoke(["models", "pull", "--help"])
        self.assertEqual(pull_help.exit_code, 0, pull_help.output)
        pull_output = strip_ansi(pull_help.output)
        for option in ("--rerank", "--grammars", "--all", "--yes"):
            self.assertIn(option, pull_output)

        status_help = self._invoke(["models", "status", "--help"])
        self.assertEqual(status_help.exit_code, 0, status_help.output)

    def test_version_still_works(self) -> None:
        from seekr import __version__

        result = self._invoke(["--version"])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn(f"seekr {__version__}", result.output)

    def test_each_registered_command_has_help(self) -> None:
        expected_options = {
            "daemon": ("--socket", "--debounce"),
            "eval": ("--root", "--queries", "--modes", "--k", "--out"),
            "index": ("PATHS",),
            "init": ("PATH", "--yes", "--no-download", "--demo", "--force"),
            "open": ("TARGET",),
            "pick": ("QUERY", "--per-file", "--rerank", "--path"),
            "reindex": ("--force", "--allow-empty"),
            "status": ("Print",),
            "search": ("QUERY", "--mode", "--per-file", "--rerank", "--path"),
            "web": ("--port", "--open-browser"),
        }
        for command, options in expected_options.items():
            with self.subTest(command=command):
                result = self._invoke([command, "--help"])
                output = strip_ansi(result.output)
                self.assertEqual(result.exit_code, 0, result.output)
                for option in options:
                    self.assertIn(option, output)

    def test_importing_cli_does_not_load_model_backends(self) -> None:
        script = (
            "import sys\n"
            "import seekr.cli\n"
            "heavy = ('http.server', 'seekr.web_server', 'numpy', "
            "'sentence_transformers', 'sqlite_vec', 'torch')\n"
            "print(' '.join(name for name in heavy if name in sys.modules))\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(SRC), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)

        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(_HAS_TYPER, "typer is not installed")
class DaemonAliasTests(unittest.TestCase):
    def test_daemon_warns_ignores_options_and_runs_service(self) -> None:
        from typer.testing import CliRunner

        from seekr.cli import app

        calls: list[dict[str, object]] = []

        class FakeService:
            def __init__(self, **kwargs: object) -> None:
                calls.append(kwargs)

            def start(self) -> int:
                return 4321

            def serve_forever(self) -> None:
                return None

        with mock.patch("seekr.cli_service._create_service", FakeService):
            result = CliRunner().invoke(
                app, ["daemon", "--socket", "/tmp/x.sock", "--debounce", "2"]
            )

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn(
            'warning: "seekr daemon" is deprecated and will be removed in 0.4.0; '
            'use "seekr service start"',
            result.output,
        )
        self.assertIn("--socket and --debounce are ignored", result.output)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["port"], 0)


# --- Material-type filtering and did-you-mean suggestions --------------------

_MATERIAL_CHOICES = ("lecture", "notes", "past_paper", "coursework", "lab")


def _hit_for(path: Path | str, chunk_id: int = 1, snippet: str = "gradient descent") -> Any:
    from seekr.models import Hit

    return Hit(
        chunk_id=chunk_id,
        path=str(path),
        locator="L1",
        loc_start=1.0,
        snippet=snippet,
        score=1.0,
        kind="pdf",
    )


class _RecordingSearcher:
    """Duck-typed injected searcher that records the retrieval call."""

    def __init__(self, hits: list[Any]) -> None:
        self.hits = hits
        self.store = mock.Mock()
        self.get_hits_calls: list[dict[str, Any]] = []

    def get_hits(
        self,
        query: str,
        k: int = 10,
        mode: str = "hybrid",
        per_file: int = 2,
        rerank: bool = False,
        path_prefix: str | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        self.get_hits_calls.append(
            {
                "query": query,
                "k": k,
                "mode": mode,
                "per_file": per_file,
                "rerank": rerank,
                "path_prefix": path_prefix,
            }
        )
        return list(self.hits)


class _RankedSearcher(_RecordingSearcher):
    """Injected searcher that returns only the best ``k`` of its ranked hits."""

    def get_hits(self, query: str, k: int = 10, **kwargs: Any) -> list[Any]:
        super().get_hits(query, k=k, **kwargs)
        return list(self.hits[:k])


class _CrowdedSearcher(_RecordingSearcher):
    """Injected searcher that caps hits per file within a bounded candidate window.

    Like a real searcher it looks at a few candidates per requested hit, so
    large files can use up a window and leave it short of ``k`` hits although
    more files rank below; its store reports how many chunks it ranks.
    """

    def __init__(self, hits: list[Any]) -> None:
        super().__init__(hits)
        self.store.stats.return_value = {
            "documents": len({hit.path for hit in hits}),
            "chunks": len(hits),
        }

    def get_hits(self, query: str, k: int = 10, per_file: int = 2, **kwargs: Any) -> list[Any]:
        super().get_hits(query, k=k, per_file=per_file, **kwargs)
        per_path: dict[str, int] = {}
        capped: list[Any] = []
        for hit in self.hits[: 5 * k]:
            if per_path.get(hit.path, 0) < per_file:
                per_path[hit.path] = per_path.get(hit.path, 0) + 1
                capped.append(hit)
        return capped[:k]


@unittest.skipUnless(_HAS_TYPER, "typer is not installed")
class CliMaterialOptionTests(unittest.TestCase):
    """The ``--material`` option on ``seekr search``."""

    @staticmethod
    def _runner() -> Any:
        from typer.testing import CliRunner

        return CliRunner()

    def test_material_option_reaches_get_hits(self) -> None:
        from seekr.cli import app

        with mock.patch("seekr.cli_search.get_hits", return_value=[]) as get_hits:
            result = self._runner().invoke(
                app, ["search", "x", "--material", "past-paper"]
            )

        self.assertEqual(result.exit_code, 0, result.output)
        get_hits.assert_called_once_with(
            "x",
            k=10,
            mode="hybrid",
            per_file=2,
            rerank=False,
            path_prefix=None,
            material="past-paper",
        )

    def test_search_help_advertises_material(self) -> None:
        from seekr.cli import app

        result = self._runner().invoke(app, ["search", "--help"])
        output = strip_ansi(result.output)

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("--material", output)

    def test_invalid_material_exits_nonzero_with_valid_values(self) -> None:
        from seekr.cli import app

        result = self._runner().invoke(app, ["search", "x", "--material", "bogus"])

        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("unknown material type 'bogus'", result.output)
        for choice in _MATERIAL_CHOICES:
            self.assertIn(choice, result.output)

    def test_search_command_filters_by_material_end_to_end(self) -> None:
        from typer.testing import CliRunner

        from seekr.cli import app

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            root = base / "course"
            lecture = root / "lectures" / "lecture1.pdf"
            paper = root / "exams" / "midterm.pdf"
            plain = root / "week1" / "intro.md"
            config = base / "config.toml"
            config.write_text(
                "\n".join(
                    [
                        f'roots = ["{root.as_posix()}"]',
                        f'db_path = "{(base / "index.db").as_posix()}"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            searcher = _RecordingSearcher(
                [_hit_for(lecture, 1), _hit_for(paper, 2), _hit_for(plain, 3)]
            )
            with (
                mock.patch.dict(os.environ, {"SEEKR_CONFIG": str(config)}),
                mock.patch(
                    "seekr.cli_search._build_searcher", return_value=searcher
                ),
                mock.patch("seekr.cli_search.lifecycle_lock"),
            ):
                result = CliRunner().invoke(
                    app, ["search", "gradient", "--material", "past-paper", "-k", "2"]
                )

        self.assertEqual(result.exit_code, 0, result.output)
        output = strip_ansi(result.output)
        self.assertIn(str(paper), output)
        self.assertNotIn(str(lecture), output)
        self.assertNotIn(str(plain), output)
        self.assertIn("material: past paper", output)
        self.assertGreater(searcher.get_hits_calls[0]["k"], 2)


class MaterialFilterTests(unittest.TestCase):
    """Material filtering inside the shared query entry points."""

    @staticmethod
    def _cfg(root: Path) -> Any:
        from seekr.config import Config

        return Config(roots=(root,), db_path=root / "index.db")

    def test_get_hits_filters_by_material_and_overfetches(self) -> None:
        from seekr.cli_search import get_hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            lecture = root / "lectures" / "lecture1.pdf"
            notes = root / "summary.md"
            paper_a = root / "Past Papers" / "2023.pdf"
            paper_b = root / "exams" / "midterm2.pdf"
            paper_c = root / "mock-exam" / "maths.pdf"
            lab = root / "labs" / "week2.md"
            hits = [
                _hit_for(lecture, 1),
                _hit_for(notes, 2),
                _hit_for(paper_a, 3),
                _hit_for(paper_b, 4),
                _hit_for(paper_c, 5),
                _hit_for(lab, 6),
            ]
            searcher = _RecordingSearcher(hits)

            for raw, expected in (
                ("past paper", [paper_a, paper_b]),
                ("lecture", [lecture]),
                ("lab", [lab]),
            ):
                with self.subTest(material=raw):
                    searcher.get_hits_calls.clear()
                    filtered = get_hits(
                        "gradient",
                        k=2,
                        material=raw,
                        cfg=self._cfg(root),
                        searcher=searcher,
                        use_service=False,
                        use_daemon=False,
                    )
                    self.assertEqual([Path(hit.path) for hit in filtered], expected)
                    self.assertGreater(searcher.get_hits_calls[0]["k"], 2)

    def test_folder_signals_only_count_inside_configured_roots(self) -> None:
        from seekr.cli_search import get_hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            inside = root / "Past Papers" / "2023.pdf"
            outside = Path("/elsewhere") / "Past Papers" / "2023.pdf"
            searcher = _RecordingSearcher([_hit_for(inside, 1), _hit_for(outside, 2)])

            filtered = get_hits(
                "gradient",
                k=5,
                material="past paper",
                cfg=self._cfg(root),
                searcher=searcher,
                use_service=False,
                use_daemon=False,
            )

        self.assertEqual([Path(hit.path) for hit in filtered], [inside])

    def test_get_hits_without_material_keeps_k_and_hits(self) -> None:
        from seekr.cli_search import get_hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            hits = [_hit_for(root / "lectures" / "lecture1.pdf", 1)]
            searcher = _RecordingSearcher(hits)

            returned = get_hits(
                "gradient",
                k=3,
                cfg=self._cfg(root),
                searcher=searcher,
                use_service=False,
                use_daemon=False,
            )

        self.assertEqual(returned, hits)
        self.assertEqual(searcher.get_hits_calls[0]["k"], 3)

    def test_get_hits_rejects_unknown_material(self) -> None:
        from seekr.cli_search import get_hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            searcher = _RecordingSearcher([])
            with self.assertRaisesRegex(ValueError, "unknown material type 'quiz'"):
                get_hits(
                    "gradient",
                    material="quiz",
                    cfg=self._cfg(root),
                    searcher=searcher,
                    use_service=False,
                    use_daemon=False,
                )

    def test_get_similar_hits_filters_by_material(self) -> None:
        from seekr.cli_search import get_similar_hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            lab_a = root / "labs" / "week2.pdf"
            lecture = root / "lectures" / "lecture1.pdf"
            lab_b = root / "tutorials" / "week3.pdf"
            hits = [_hit_for(lab_a, 1), _hit_for(lecture, 2), _hit_for(lab_b, 3)]
            searcher = mock.MagicMock()
            searcher.store.get_document_vectors.return_value = ["vector"]
            searcher.similar.return_value = hits

            filtered = get_similar_hits(
                str(root / "notes" / "a.md"),
                k=2,
                material="lab",
                cfg=self._cfg(root),
                searcher=searcher,
                use_service=False,
            )

        self.assertEqual([Path(hit.path) for hit in filtered], [lab_a, lab_b])
        self.assertGreater(searcher.similar.call_args.kwargs["k"], 2)

    def test_get_hits_widens_until_a_deep_match_is_found(self) -> None:
        from seekr.cli_search import get_hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paper = root / "exams" / "midterm.pdf"
            hits = [
                _hit_for(root / "lectures" / f"lecture{n}.pdf", n) for n in range(1, 301)
            ]
            hits.append(_hit_for(paper, 301))
            searcher = _RankedSearcher(hits)

            filtered = get_hits(
                "gradient",
                k=1,
                material="past paper",
                cfg=self._cfg(root),
                searcher=searcher,
                use_service=False,
                use_daemon=False,
            )

        self.assertEqual([Path(hit.path) for hit in filtered], [paper])
        windows = [call["k"] for call in searcher.get_hits_calls]
        self.assertGreater(len(windows), 1)
        self.assertEqual(windows, sorted(set(windows)))
        self.assertGreater(windows[-1], 300)

    def test_get_hits_stops_widening_once_top_k_is_filled(self) -> None:
        from seekr.cli_search import get_hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            hits = [
                _hit_for(root / "lectures" / f"lecture{n}.pdf", n) for n in range(1, 301)
            ]
            searcher = _RankedSearcher(hits)

            filtered = get_hits(
                "gradient",
                k=3,
                material="lecture",
                cfg=self._cfg(root),
                searcher=searcher,
                use_service=False,
                use_daemon=False,
            )

        self.assertEqual(filtered, hits[:3])
        self.assertEqual(len(searcher.get_hits_calls), 1)

    def test_get_hits_stops_widening_when_the_retriever_runs_out(self) -> None:
        from seekr.cli_search import get_hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            hits = [
                _hit_for(root / "lectures" / f"lecture{n}.pdf", n) for n in range(1, 41)
            ]
            searcher = _RankedSearcher(hits)

            filtered = get_hits(
                "gradient",
                k=5,
                material="lab",
                cfg=self._cfg(root),
                searcher=searcher,
                use_service=False,
                use_daemon=False,
            )

        self.assertEqual(filtered, [])
        windows = [call["k"] for call in searcher.get_hits_calls]
        self.assertGreater(windows[-1], len(hits))
        self.assertTrue(all(window <= len(hits) for window in windows[:-1]), windows)

    def test_get_hits_looks_past_large_files_that_crowd_the_window(self) -> None:
        from seekr.cli_search import get_hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paper = root / "exams" / "midterm.pdf"
            hits = [
                _hit_for(root / "lectures" / f"lecture{deck}.pdf", deck * 100 + chunk)
                for deck in range(3)
                for chunk in range(40)
            ]
            hits.append(_hit_for(paper, 999))
            searcher = _CrowdedSearcher(hits)
            # The first window comes back short without reaching the paper.
            self.assertLess(len(searcher.get_hits("gradient", k=16)), 16)
            searcher.get_hits_calls.clear()

            filtered = get_hits(
                "gradient",
                k=1,
                material="past paper",
                cfg=self._cfg(root),
                searcher=searcher,
                use_service=False,
                use_daemon=False,
            )

        self.assertEqual([Path(hit.path) for hit in filtered], [paper])

    def test_get_hits_stops_at_the_indexed_chunk_count(self) -> None:
        from seekr.cli_search import get_hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            hits = [
                _hit_for(root / "lectures" / f"lecture{deck}.pdf", deck * 100 + chunk)
                for deck in range(3)
                for chunk in range(40)
            ]
            searcher = _CrowdedSearcher(hits)

            filtered = get_hits(
                "gradient",
                k=1,
                material="lab",
                cfg=self._cfg(root),
                searcher=searcher,
                use_service=False,
                use_daemon=False,
            )

        self.assertEqual(filtered, [])
        windows = [call["k"] for call in searcher.get_hits_calls]
        self.assertGreaterEqual(windows[-1], len(hits))
        self.assertTrue(all(window < len(hits) for window in windows[:-1]), windows)

    def test_get_similar_hits_widens_until_a_deep_match_is_found(self) -> None:
        from seekr.cli_search import get_similar_hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            lab = root / "labs" / "week9.pdf"
            hits = [
                _hit_for(root / "lectures" / f"lecture{n}.pdf", n) for n in range(1, 101)
            ]
            hits.append(_hit_for(lab, 101))
            searcher = mock.MagicMock()
            searcher.store.get_document_vectors.return_value = ["vector"]
            searcher.similar.side_effect = lambda vectors, k, **kwargs: list(hits[:k])

            filtered = get_similar_hits(
                str(root / "notes" / "a.md"),
                k=1,
                material="lab",
                cfg=self._cfg(root),
                searcher=searcher,
                use_service=False,
            )

        self.assertEqual([Path(hit.path) for hit in filtered], [lab])
        windows = [call.kwargs["k"] for call in searcher.similar.call_args_list]
        self.assertEqual(windows, sorted(set(windows)))
        self.assertGreater(windows[-1], 100)

    def test_nested_roots_infer_from_the_longest_matching_root(self) -> None:
        from seekr.cli_search import get_hits
        from seekr.config import Config

        with tempfile.TemporaryDirectory() as tmp:
            outer = Path(tmp).resolve()
            inner = outer / "exams" / "module"
            lecture = inner / "lecture1.pdf"
            searcher = _RecordingSearcher([_hit_for(lecture, 1)])
            cfg = Config(roots=(outer, inner), db_path=outer / "index.db")

            by_material = {
                material: get_hits(
                    "gradient",
                    material=material,
                    cfg=cfg,
                    searcher=searcher,
                    use_service=False,
                    use_daemon=False,
                )
                for material in ("lecture", "past paper")
            }

        self.assertEqual([Path(hit.path) for hit in by_material["lecture"]], [lecture])
        self.assertEqual(by_material["past paper"], [])


class MaterialWireWindowTests(unittest.TestCase):
    """Material filtering over the service and daemon wire paths."""

    def setUp(self) -> None:
        from seekr.config import Config
        from seekr.web_contract import LIMITS

        self.k_max = LIMITS["k_max"]
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp).resolve()
        self.cfg = Config(roots=(self.root,), db_path=self.root / "index.db")
        self.paper = self.root / "exams" / "midterm.pdf"
        self.wire_requests: list[int] = []

    def _lectures(self, count: int) -> list[Any]:
        return [
            _hit_for(self.root / "lectures" / f"lecture{n}.pdf", n)
            for n in range(1, count + 1)
        ]

    def _search(
        self,
        *,
        wire: str,
        wire_hits: list[Any],
        local_hits: list[Any],
        k: int,
        material: str | None,
    ) -> tuple[list[Any], _RankedSearcher]:
        from seekr.cli_search import get_hits

        def service(call: str, request: dict[str, Any], cfg: Any) -> list[Any] | None:
            if wire != "service":
                return None
            self.wire_requests.append(request["k"])
            return list(wire_hits[: request["k"]])

        def daemon(cfg: Any, query: str, k: int, *args: Any, **kwargs: Any) -> list[Any] | None:
            if wire != "daemon":
                return None
            self.wire_requests.append(k)
            return list(wire_hits[:k])

        local = _RankedSearcher(local_hits)
        with (
            mock.patch("seekr.cli_search.load_config", return_value=self.cfg),
            mock.patch("seekr.cli_search._service_hits", side_effect=service),
            mock.patch("seekr.cli_search._daemon_search", side_effect=daemon),
            mock.patch("seekr.cli_search._build_searcher", return_value=local),
            mock.patch("seekr.cli_search.lifecycle_lock"),
        ):
            hits = get_hits("gradient", k=k, material=material)
        return hits, local

    def test_wire_query_asks_once_for_the_widest_window(self) -> None:
        ranked = [*self._lectures(30), _hit_for(self.paper, 31)]
        for wire in ("service", "daemon"):
            with self.subTest(wire=wire):
                self.wire_requests.clear()
                hits, local = self._search(
                    wire=wire, wire_hits=ranked, local_hits=[], k=1, material="past paper"
                )
                self.assertEqual([Path(hit.path) for hit in hits], [self.paper])
                self.assertEqual(self.wire_requests, [self.k_max])
                self.assertEqual(local.get_hits_calls, [])

    def test_empty_wire_answer_is_final(self) -> None:
        for wire in ("service", "daemon"):
            with self.subTest(wire=wire):
                self.wire_requests.clear()
                hits, local = self._search(
                    wire=wire,
                    wire_hits=[],
                    local_hits=[_hit_for(self.paper, 99)],
                    k=1,
                    material="past paper",
                )
                self.assertEqual(hits, [])
                self.assertEqual(self.wire_requests, [self.k_max])
                self.assertEqual(local.get_hits_calls, [])

    def test_short_wire_answer_without_enough_matches_searches_locally(self) -> None:
        # A short answer is no proof that nothing ranks below it: large files
        # can use up the candidates of the one window a wire query gets.
        ranked = [*self._lectures(10), _hit_for(self.paper, 11)]
        for wire in ("service", "daemon"):
            with self.subTest(wire=wire):
                self.wire_requests.clear()
                hits, local = self._search(
                    wire=wire,
                    wire_hits=ranked[:10],
                    local_hits=ranked,
                    k=1,
                    material="past paper",
                )
                self.assertEqual([Path(hit.path) for hit in hits], [self.paper])
                self.assertEqual(self.wire_requests, [self.k_max])
                self.assertEqual(len(local.get_hits_calls), 1)

    def test_full_wire_window_without_enough_matches_searches_locally(self) -> None:
        ranked = [*self._lectures(80), _hit_for(self.paper, 81)]
        for wire in ("service", "daemon"):
            with self.subTest(wire=wire):
                self.wire_requests.clear()
                hits, local = self._search(
                    wire=wire, wire_hits=ranked, local_hits=ranked, k=1, material="past paper"
                )
                self.assertEqual([Path(hit.path) for hit in hits], [self.paper])
                self.assertEqual(self.wire_requests, [self.k_max])
                self.assertGreater(local.get_hits_calls[-1]["k"], 80)

    def test_unfiltered_wire_query_keeps_its_k(self) -> None:
        ranked = self._lectures(30)
        for wire in ("service", "daemon"):
            with self.subTest(wire=wire):
                self.wire_requests.clear()
                hits, local = self._search(
                    wire=wire, wire_hits=ranked, local_hits=[], k=3, material=None
                )
                self.assertEqual(hits, ranked[:3])
                self.assertEqual(self.wire_requests, [3])
                self.assertEqual(local.get_hits_calls, [])

    def test_similar_service_window_falls_back_to_the_local_index(self) -> None:
        from seekr.cli_search import get_similar_hits

        ranked = [*self._lectures(80), _hit_for(self.paper, 81)]

        def service(call: str, request: dict[str, Any], cfg: Any) -> list[Any]:
            self.wire_requests.append(request["k"])
            return list(ranked[: request["k"]])

        local_requests: list[int] = []

        class LocalSearcher:
            """Stands in for the searcher over the local index."""

            def __init__(self, store: Any, embedder: Any) -> None:
                del store, embedder

            def similar(
                self, vectors: list[Any], k: int, path_filter: Any = None, **kwargs: Any
            ) -> list[Any]:
                local_requests.append(k)
                return [
                    hit for hit in ranked if path_filter is None or path_filter(hit.path)
                ][:k]

        with (
            mock.patch("seekr.cli_search.load_config", return_value=self.cfg),
            mock.patch("seekr.cli_search._service_hits", side_effect=service),
            mock.patch("seekr.cli_search.lifecycle_lock"),
            mock.patch(
                "seekr.cli_search._validated_store_info",
                return_value=(self.cfg.db_path, 8, "int8"),
            ),
            mock.patch("seekr.cli_search.Store"),
            mock.patch("seekr.cli_search._vectors_for_target", return_value=["vector"]),
            mock.patch("seekr.cli_search.Searcher", LocalSearcher),
        ):
            hits = get_similar_hits(
                str(self.root / "notes" / "a.md"), k=1, material="past paper"
            )

        self.assertEqual([Path(hit.path) for hit in hits], [self.paper])
        self.assertEqual(self.wire_requests, [self.k_max])
        self.assertEqual(local_requests, [1])


@unittest.skipUnless(_HAS_TYPER, "typer is not installed")
class CliDidYouMeanTests(unittest.TestCase):
    """Typo suggestions from the local search reach the human output."""

    def _invoke(self, outcome: Any, args: list[str]) -> Any:
        from typer.testing import CliRunner

        from seekr.cli import app
        from seekr.search import Searcher

        # A real Searcher instance so the local path asks it for metadata;
        # search_with_metadata is stubbed per instance.
        searcher = Searcher(mock.Mock(), mock.Mock())
        searcher.search_with_metadata = mock.Mock(return_value=outcome)  # type: ignore[method-assign]
        with (
            mock.patch.dict(os.environ, {"SEEKR_CONFIG": "/nonexistent/seekr.toml"}),
            mock.patch("seekr.cli_search._build_searcher", return_value=searcher),
            mock.patch("seekr.cli_search.lifecycle_lock"),
        ):
            return CliRunner().invoke(app, args)

    @staticmethod
    def _make_outcome(hits: list[Any], did_you_mean: tuple[str, ...] = ()) -> Any:
        from seekr.search import SearchOutcome

        return SearchOutcome(hits=hits, did_you_mean=did_you_mean)

    def test_search_prints_did_you_mean_for_a_mistyped_query(self) -> None:
        result = self._invoke(
            self._make_outcome([], did_you_mean=("backpropagation",)),
            ["search", "backproperation"],
        )

        self.assertEqual(result.exit_code, 0, result.output)
        output = strip_ansi(result.output)
        self.assertIn("Did you mean: backpropagation?", output)
        self.assertIn("No results.", output)
        self.assertLess(output.index("Did you mean:"), output.index("No results."))

    def test_search_prints_hint_alongside_hits(self) -> None:
        hit = _hit_for("/notes/backpropagation.md", chunk_id=7)
        result = self._invoke(
            self._make_outcome([hit], did_you_mean=("backpropagation",)),
            ["search", "backproperation"],
        )

        self.assertEqual(result.exit_code, 0, result.output)
        output = strip_ansi(result.output)
        self.assertIn("Did you mean: backpropagation?", output)
        self.assertIn("/notes/backpropagation.md", output)
        self.assertLess(
            output.index("Did you mean:"), output.index("/notes/backpropagation.md")
        )

    def test_search_without_suggestions_prints_no_hint(self) -> None:
        result = self._invoke(self._make_outcome([]), ["search", "backpropagation"])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertNotIn("Did you mean", result.output)

    def test_json_output_stays_backward_compatible(self) -> None:
        hit = _hit_for("/notes/backpropagation.md", chunk_id=7)
        result = self._invoke(
            self._make_outcome([hit], did_you_mean=("backpropagation",)),
            ["search", "backproperation", "--json"],
        )

        self.assertEqual(result.exit_code, 0, result.output)
        parsed = json.loads(result.stdout)
        self.assertIsInstance(parsed, list)
        self.assertEqual(parsed[0]["path"], "/notes/backpropagation.md")
        self.assertNotIn("did_you_mean", result.output)


@unittest.skipUnless(_HAS_TYPER, "typer is not installed")
class CliMaterialBadgeTests(unittest.TestCase):
    """Material badges in human output and ``--json`` hit dicts."""

    @staticmethod
    def _run(args: list[str], hits: list[Any]) -> Any:
        from typer.testing import CliRunner

        from seekr.cli import app

        with mock.patch("seekr.cli_search.get_hits", return_value=hits):
            return CliRunner().invoke(app, args)

    def test_text_output_shows_material_line(self) -> None:
        lecture = _hit_for("/course/lectures/lecture1.pdf", 1)
        plain = _hit_for("/course/week1/intro.md", 2)

        result = self._run(["search", "gradient"], [lecture, plain])

        self.assertEqual(result.exit_code, 0, result.output)
        lines = [strip_ansi(line) for line in result.output.splitlines()]
        self.assertIn("  material: lecture", lines)
        self.assertEqual(
            [line for line in lines if line.startswith("  material:")],
            ["  material: lecture"],
        )

    def test_json_hits_include_material_type_when_inferred(self) -> None:
        lecture = _hit_for("/course/lectures/lecture1.pdf", 1)
        plain = _hit_for("/course/week1/intro.md", 2)

        result = self._run(["search", "gradient", "--json"], [lecture, plain])

        self.assertEqual(result.exit_code, 0, result.output)
        parsed = json.loads(result.stdout)
        self.assertEqual(parsed[0]["material_type"], "lecture")
        self.assertNotIn("material_type", parsed[1])


class McpMaterialTests(unittest.TestCase):
    """The optional ``material`` filter on the MCP search/similar tools."""

    @staticmethod
    def _call(server: Any, tool: str, arguments: dict[str, Any]) -> Any:
        return server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments},
            }
        )

    def test_tools_list_advertises_material(self) -> None:
        from seekr.mcp_server import McpServer

        server = McpServer()
        response = server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        )
        assert response is not None
        tools = {tool["name"]: tool for tool in response["result"]["tools"]}
        for tool_name in ("search", "similar"):
            with self.subTest(tool=tool_name):
                props = tools[tool_name]["inputSchema"]["properties"]
                self.assertIn("material", props)
                self.assertEqual(props["material"]["type"], "string")
                self.assertEqual(set(props["material"]["enum"]), set(_MATERIAL_CHOICES))

    def test_search_tool_forwards_canonical_material_and_annotates_hits(self) -> None:
        from seekr.mcp_server import McpServer

        search_calls: list[dict[str, Any]] = []

        def fake_search(*args: Any, **kwargs: Any) -> list[Any]:
            search_calls.append(kwargs)
            return [_hit_for("/course/exams/midterm_2023.pdf", 1)]

        server = McpServer(search_fn=fake_search, similar_fn=lambda *a, **kw: [])
        response = self._call(
            server, "search", {"query": "trees", "material": "past paper"}
        )
        assert response is not None

        self.assertFalse(response["result"]["isError"], response)
        self.assertEqual(search_calls[0]["material"], "past_paper")
        payload = json.loads(response["result"]["content"][0]["text"])
        self.assertEqual(payload[0]["material_type"], "past_paper")

    def test_similar_tool_forwards_material(self) -> None:
        from seekr.mcp_server import McpServer

        similar_calls: list[dict[str, Any]] = []

        def fake_similar(*args: Any, **kwargs: Any) -> list[Any]:
            similar_calls.append(kwargs)
            return [_hit_for("/course/labs/lab1.pdf", 1)]

        server = McpServer(search_fn=lambda *a, **kw: [], similar_fn=fake_similar)
        response = self._call(server, "similar", {"path": "/course/a.md", "material": "lab"})
        assert response is not None

        self.assertFalse(response["result"]["isError"], response)
        self.assertEqual(similar_calls[0]["material"], "lab")
        payload = json.loads(response["result"]["content"][0]["text"])
        self.assertEqual(payload[0]["material_type"], "lab")

    def test_search_rejects_invalid_material_without_searching(self) -> None:
        from seekr.mcp_server import McpServer

        search_calls: list[dict[str, Any]] = []

        def fake_search(*args: Any, **kwargs: Any) -> list[Any]:
            search_calls.append(kwargs)
            return []

        server = McpServer(search_fn=fake_search, similar_fn=lambda *a, **kw: [])
        response = self._call(server, "search", {"query": "trees", "material": "bogus"})
        assert response is not None

        self.assertTrue(response["result"]["isError"], response)
        text = response["result"]["content"][0]["text"]
        self.assertIn("unknown material type 'bogus'", text)
        for choice in _MATERIAL_CHOICES:
            self.assertIn(choice, text)
        self.assertEqual(search_calls, [])

    def test_similar_rejects_invalid_material_without_searching(self) -> None:
        from seekr.mcp_server import McpServer

        similar_calls: list[dict[str, Any]] = []

        def fake_similar(*args: Any, **kwargs: Any) -> list[Any]:
            similar_calls.append(kwargs)
            return []

        server = McpServer(search_fn=lambda *a, **kw: [], similar_fn=fake_similar)
        response = self._call(
            server, "similar", {"path": "/course/a.md", "material": "bogus"}
        )
        assert response is not None

        self.assertTrue(response["result"]["isError"], response)
        text = response["result"]["content"][0]["text"]
        self.assertIn("unknown material type 'bogus'", text)
        for choice in _MATERIAL_CHOICES:
            self.assertIn(choice, text)
        self.assertEqual(similar_calls, [])

    def test_hit_dicts_omit_material_type_when_not_inferred(self) -> None:
        from seekr.mcp_server import McpServer

        def fake_search(*args: Any, **kwargs: Any) -> list[Any]:
            return [_hit_for("/course/week1/intro.md", 1)]

        server = McpServer(search_fn=fake_search, similar_fn=lambda *a, **kw: [])
        response = self._call(server, "search", {"query": "trees"})
        assert response is not None

        self.assertFalse(response["result"]["isError"], response)
        payload = json.loads(response["result"]["content"][0]["text"])
        self.assertNotIn("material_type", payload[0])


# --- Material filtering against a real offline index --------------------------

_QUERY = "zirconium"


def _index_course(base: Path, root: Path) -> Path:
    """Index ``root`` into a real SQLite index under ``base``; return its config file."""
    from seekr.config import Config
    from seekr.embed import FakeEmbedder
    from seekr.indexer import Indexer
    from seekr.store import Store

    db_path = base / "index.db"
    cfg = Config(roots=(root,), db_path=db_path, embed_model="fake")
    store = Store(db_path, "fake", 8, vector_quant="int8")
    try:
        Indexer(store, FakeEmbedder(dim=8), cfg).sync([root])
    finally:
        store.close()
    config = base / "config.toml"
    _write_config(config, root, db_path)
    return config


def _write_config(config: Path, root: Path, db_path: Path) -> None:
    """Write a config file that names ``root`` as the only root of ``db_path``."""
    config.write_text(
        "\n".join(
            [
                f'roots = ["{root.as_posix()}"]',
                f'db_path = "{db_path.as_posix()}"',
                'embed_model = "fake"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )


@contextmanager
def _offline_index(config: Path, reranker: Any = None) -> Iterator[None]:
    """Answer from the local index of ``config``: no service, daemon or model.

    ``reranker`` stands in for the cross-encoder of a ``rerank`` search.
    """
    from seekr.embed import FakeEmbedder

    with (
        mock.patch.dict(os.environ, {"SEEKR_CONFIG": str(config)}),
        mock.patch("seekr.cli_search.build_embedder", return_value=FakeEmbedder(dim=8)),
        mock.patch("seekr.cli_search._build_reranker", return_value=reranker),
        mock.patch("seekr.cli_search._service_hits", return_value=None),
        mock.patch("seekr.cli_search.try_daemon_search", return_value=None),
    ):
        yield


def _write_deep_ranked_course(root: Path, lecture_count: int = 20) -> tuple[list[Path], Path]:
    """Write lectures that all outrank one past paper for ``_QUERY``.

    Every lecture repeats the query word in a short text; the past paper
    mentions it once among unrelated words, so keyword and vector retrieval
    both rank it after every lecture.
    """
    lectures: list[Path] = []
    for number in range(1, lecture_count + 1):
        lecture = root / "lectures" / f"lecture_{number:02d}.md"
        lecture.parent.mkdir(parents=True, exist_ok=True)
        lecture.write_text(
            f"{_QUERY} {_QUERY} {_QUERY} part{number:02d}\n", encoding="utf-8"
        )
        lectures.append(lecture)
    paper = root / "past_papers" / "2023_exam.md"
    paper.parent.mkdir(parents=True)
    filler = " ".join(f"filler{index:02d}" for index in range(60))
    paper.write_text(f"{_QUERY} {filler}\n", encoding="utf-8")
    return lectures, paper


def _write_crowded_course(root: Path) -> tuple[list[Path], Path]:
    """Write three long lectures that crowd one past paper out of a small window.

    Each lecture has forty sections that all outrank the past paper, and hits
    are capped per file, so a first window is used up by three files and comes
    back short of the hits it asked for.
    """
    lectures: list[Path] = []
    for deck in range(1, 4):
        lecture = root / "lectures" / f"lecture_{deck:02d}.md"
        lecture.parent.mkdir(parents=True, exist_ok=True)
        lecture.write_text(
            "\n\n".join(
                f"# Slide {slide}\n\n{_QUERY} {_QUERY} {_QUERY} deck{deck} slide{slide}"
                for slide in range(40)
            )
            + "\n",
            encoding="utf-8",
        )
        lectures.append(lecture)
    paper = root / "past_papers" / "2023_exam.md"
    paper.parent.mkdir(parents=True)
    filler = " ".join(f"filler{index:02d}" for index in range(60))
    paper.write_text(f"{_QUERY} {filler}\n", encoding="utf-8")
    return lectures, paper


def _invoke_search(test: unittest.TestCase, *args: str) -> Any:
    from typer.testing import CliRunner

    from seekr.cli import app

    result = CliRunner().invoke(app, ["search", _QUERY, *args])
    test.assertEqual(result.exit_code, 0, result.output)
    return result


def _mcp_tool_call(server: Any, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    response = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }
    )
    assert response is not None
    return response


@unittest.skipUnless(_HAS_REAL_INDEX and _HAS_TYPER, _REAL_INDEX_REASON)
class CliMaterialRealIndexTests(unittest.TestCase):
    """``seekr search --material`` over a real index with unstubbed retrieval."""

    def _course(self, lecture_count: int = 20) -> tuple[list[Path], Path]:
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root = base / "course"
        lectures, paper = _write_deep_ranked_course(root, lecture_count)
        self.enterContext(_offline_index(_index_course(base, root)))
        return lectures, paper

    def _crowded_course(self, reranker: Any = None) -> tuple[list[Path], Path]:
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root = base / "course"
        lectures, paper = _write_crowded_course(root)
        self.enterContext(_offline_index(_index_course(base, root), reranker))
        return lectures, paper

    def _unfiltered_rank(self, path: Path, mode: str) -> int:
        from seekr.cli_search import get_hits

        ranked = [hit.path for hit in get_hits(_QUERY, k=200, mode=mode)]
        return ranked.index(str(path)) + 1

    def test_text_returns_a_past_paper_ranked_below_twenty_lectures(self) -> None:
        lectures, paper = self._course()
        self.assertGreaterEqual(self._unfiltered_rank(paper, "hybrid"), 17)

        result = _invoke_search(self, "--material", "past-paper", "-k", "1")
        output = strip_ansi(result.output)

        self.assertIn(str(paper), output)
        self.assertIn("  material: past paper", output.splitlines())
        for lecture in lectures:
            self.assertNotIn(str(lecture), output)

    def test_json_returns_a_past_paper_ranked_below_twenty_lectures(self) -> None:
        _, paper = self._course()

        result = _invoke_search(self, "--material", "past-paper", "-k", "1", "--json")
        parsed = json.loads(result.stdout)

        self.assertEqual([hit["path"] for hit in parsed], [str(paper)])
        self.assertEqual(parsed[0]["material_type"], "past_paper")

    def test_every_mode_returns_the_deep_ranked_past_paper(self) -> None:
        _, paper = self._course()
        for mode in ("hybrid", "keyword", "vector"):
            with self.subTest(mode=mode):
                self.assertGreaterEqual(self._unfiltered_rank(paper, mode), 17)

                result = _invoke_search(
                    self, "--material", "past-paper", "-k", "1", "--mode", mode, "--json"
                )

                self.assertEqual(
                    [hit["path"] for hit in json.loads(result.stdout)], [str(paper)]
                )

    def test_material_lecture_returns_only_lectures(self) -> None:
        lectures, paper = self._course()
        lecture_paths = {str(lecture) for lecture in lectures}

        text = strip_ansi(_invoke_search(self, "--material", "lecture", "-k", "3").output)
        parsed = json.loads(
            _invoke_search(self, "--material", "lecture", "-k", "3", "--json").stdout
        )

        self.assertNotIn(str(paper), text)
        self.assertEqual(
            [line for line in text.splitlines() if line.startswith("  material:")],
            ["  material: lecture"] * 3,
        )
        self.assertEqual(len(parsed), 3)
        for hit in parsed:
            self.assertIn(hit["path"], lecture_paths)
            self.assertEqual(hit["material_type"], "lecture")

    def test_material_keeps_widening_past_the_second_window(self) -> None:
        _, paper = self._course(lecture_count=70)
        self.assertGreater(self._unfiltered_rank(paper, "keyword"), 64)

        result = _invoke_search(
            self, "--material", "past-paper", "-k", "1", "--mode", "keyword", "--json"
        )
        parsed = json.loads(result.stdout)

        self.assertEqual([hit["path"] for hit in parsed], [str(paper)])
        self.assertEqual(parsed[0]["material_type"], "past_paper")


    def test_material_looks_past_large_files_that_crowd_the_window(self) -> None:
        from seekr.cli_search import get_hits

        _, paper = self._crowded_course()
        for mode in ("hybrid", "keyword", "vector"):
            with self.subTest(mode=mode):
                # Asked for sixteen hits, the index returns fewer and no paper.
                first_window = get_hits(_QUERY, k=16, mode=mode)
                self.assertLess(len(first_window), 16)
                self.assertNotIn(str(paper), [hit.path for hit in first_window])

                result = _invoke_search(
                    self, "--material", "past-paper", "-k", "1", "--mode", mode, "--json"
                )
                parsed = json.loads(result.stdout)

                self.assertEqual([hit["path"] for hit in parsed], [str(paper)])
                self.assertEqual(parsed[0]["material_type"], "past_paper")


    def test_rerank_returns_the_past_paper_below_the_large_lectures(self) -> None:
        from seekr.rerank import FakeReranker

        # The reranker would put the past paper first, if it were ever shown
        # it: more than its thirty candidates of lecture chunks rank above.
        reranker = FakeReranker({"filler": 9.0})
        _, paper = self._crowded_course(reranker)
        for mode in ("hybrid", "keyword", "vector"):
            with self.subTest(mode=mode):
                reranker.calls.clear()

                result = _invoke_search(
                    self,
                    "--material",
                    "past-paper",
                    "-k",
                    "1",
                    "--rerank",
                    "--mode",
                    mode,
                    "--json",
                )
                parsed = json.loads(result.stdout)

                self.assertEqual([hit["path"] for hit in parsed], [str(paper)])
                self.assertEqual(parsed[0]["material_type"], "past_paper")
                self.assertEqual(len(reranker.calls), 1)
                passages = reranker.calls[0][1]
                self.assertTrue(passages)
                self.assertTrue(all("filler" in passage for passage in passages), passages)

    def test_rerank_text_output_shows_the_past_paper(self) -> None:
        from seekr.rerank import FakeReranker

        lectures, paper = self._crowded_course(FakeReranker({"filler": 9.0}))

        result = _invoke_search(self, "--material", "past-paper", "-k", "1", "--rerank")
        output = strip_ansi(result.output)

        self.assertIn(str(paper), output)
        self.assertIn("  material: past paper", output.splitlines())
        for lecture in lectures:
            self.assertNotIn(str(lecture), output)


@unittest.skipUnless(_HAS_REAL_INDEX and _HAS_TYPER, _REAL_INDEX_REASON)
class MaterialRootAwareOutputTests(unittest.TestCase):
    """The filter and every output read material relative to the configured root."""

    def setUp(self) -> None:
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        # The folder above the root is named like a material type; only names
        # inside the root may decide what a file is.
        root = base / "past_papers" / "my_root"
        self.expected: dict[str, str | None] = {
            str(root / "week1" / "lecture_01.md"): "lecture",
            str(root / "exams" / "lecture_recap.md"): "past_paper",
            str(root / "slides" / "week2" / "topic.md"): "lecture",
            str(root / "week3" / "overview.md"): None,
        }
        for index, raw in enumerate(self.expected):
            path = Path(raw)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{_QUERY} material{index}\n", encoding="utf-8")
        self.enterContext(_offline_index(_index_course(base, root)))

    def _cli_text(self, *args: str) -> dict[str, str | None]:
        lines = strip_ansi(_invoke_search(self, *args).output).splitlines()
        labels: dict[str, str | None] = {}
        for index, line in enumerate(lines):
            for path in self.expected:
                if f"{path}  (" not in line:
                    continue
                following = lines[index + 1] if index + 1 < len(lines) else ""
                prefix = "  material: "
                labels[path] = (
                    following.removeprefix(prefix).replace(" ", "_")
                    if following.startswith(prefix)
                    else None
                )
        return labels

    def _cli_json(self, *args: str) -> dict[str, str | None]:
        parsed = json.loads(_invoke_search(self, *args, "--json").stdout)
        return {hit["path"]: hit.get("material_type") for hit in parsed}

    def _mcp(self, tool: str, arguments: dict[str, Any]) -> dict[str, str | None]:
        from seekr.mcp_server import McpServer

        response = _mcp_tool_call(McpServer(), tool, arguments)
        self.assertFalse(response["result"]["isError"], response)
        payload = json.loads(response["result"]["content"][0]["text"])
        return {hit["path"]: hit.get("material_type") for hit in payload}

    def test_filter_and_every_output_agree_on_material(self) -> None:
        for material in (None, "lecture", "past-paper"):
            canonical = material.replace("-", "_") if material else None
            expected = {
                path: label
                for path, label in self.expected.items()
                if canonical is None or label == canonical
            }
            cli_args = () if material is None else ("--material", material)
            mcp_args = {} if material is None else {"material": material}
            with self.subTest(material=material):
                self.assertEqual(self._cli_text(*cli_args), expected)
                self.assertEqual(self._cli_json(*cli_args), expected)
                self.assertEqual(self._mcp("search", {"query": _QUERY, **mcp_args}), expected)

    def test_mcp_similar_agrees_with_the_filter(self) -> None:
        target = next(path for path, label in self.expected.items() if label is None)
        others = {path: label for path, label in self.expected.items() if path != target}

        self.assertEqual(self._mcp("similar", {"path": target}), others)
        for material in ("lecture", "past-paper"):
            canonical = material.replace("-", "_")
            with self.subTest(material=material):
                self.assertEqual(
                    self._mcp("similar", {"path": target, "material": material}),
                    {path: label for path, label in others.items() if label == canonical},
                )


@unittest.skipUnless(_HAS_REAL_INDEX, _REAL_INDEX_REASON)
class McpMaterialRealIndexTests(unittest.TestCase):
    """MCP ``search`` and ``similar`` material filters through the default entry points."""

    def setUp(self) -> None:
        from seekr.mcp_server import McpServer

        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root = base / "course"
        self.lectures, self.paper = _write_deep_ranked_course(root)
        self.lecture_paths = {str(lecture) for lecture in self.lectures}
        self.enterContext(_offline_index(_index_course(base, root)))
        self.server = McpServer()

    def _hits(self, tool: str, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        response = _mcp_tool_call(self.server, tool, arguments)
        self.assertFalse(response["result"]["isError"], response)
        payload = json.loads(response["result"]["content"][0]["text"])
        self.assertIsInstance(payload, list)
        return payload

    def test_search_material_lecture_returns_only_lectures(self) -> None:
        hits = self._hits("search", {"query": _QUERY, "material": "lecture", "k": 5})

        self.assertEqual(len(hits), 5)
        for hit in hits:
            self.assertIn(hit["path"], self.lecture_paths)
            self.assertEqual(hit["material_type"], "lecture")

    def test_search_material_past_paper_returns_the_deep_ranked_paper(self) -> None:
        unfiltered = self._hits("search", {"query": _QUERY, "k": 50})
        self.assertGreaterEqual(
            [hit["path"] for hit in unfiltered].index(str(self.paper)), 16
        )

        hits = self._hits("search", {"query": _QUERY, "material": "past-paper", "k": 1})

        self.assertEqual(
            [(hit["path"], hit["material_type"]) for hit in hits],
            [(str(self.paper), "past_paper")],
        )

    def test_similar_material_lecture_returns_only_lectures(self) -> None:
        target = str(self.lectures[0])

        hits = self._hits("similar", {"path": target, "material": "lecture", "k": 5})

        self.assertEqual(len(hits), 5)
        for hit in hits:
            self.assertIn(hit["path"], self.lecture_paths - {target})
            self.assertEqual(hit["material_type"], "lecture")

    def test_similar_material_past_paper_returns_the_deep_ranked_paper(self) -> None:
        target = str(self.lectures[0])
        unfiltered = self._hits("similar", {"path": target, "k": 50})
        self.assertGreaterEqual(
            [hit["path"] for hit in unfiltered].index(str(self.paper)), 16
        )

        hits = self._hits("similar", {"path": target, "material": "past-paper", "k": 1})

        self.assertEqual(
            [(hit["path"], hit["material_type"]) for hit in hits],
            [(str(self.paper), "past_paper")],
        )

    def test_invalid_material_is_a_tool_error_listing_the_valid_values(self) -> None:
        for tool, arguments in (
            ("search", {"query": _QUERY}),
            ("similar", {"path": str(self.lectures[0])}),
        ):
            with self.subTest(tool=tool):
                response = _mcp_tool_call(self.server, tool, {**arguments, "material": "quiz"})

                self.assertNotIn("error", response)
                self.assertTrue(response["result"]["isError"], response)
                text = response["result"]["content"][0]["text"]
                self.assertIn("unknown material type 'quiz'", text)
                for choice in _MATERIAL_CHOICES:
                    self.assertIn(choice, text)


@unittest.skipUnless(_HAS_REAL_INDEX, _REAL_INDEX_REASON)
class McpMaterialCrowdedIndexTests(unittest.TestCase):
    """MCP material filters when a few large files use up a candidate window."""

    def setUp(self) -> None:
        from seekr.mcp_server import McpServer
        from seekr.rerank import FakeReranker

        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root = base / "course"
        self.lectures, self.paper = _write_crowded_course(root)
        # The reranker would put the past paper first, if it were shown it.
        self.reranker = FakeReranker({"filler": 9.0})
        self.enterContext(_offline_index(_index_course(base, root), self.reranker))
        self.server = McpServer()

    def _hits(self, tool: str, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        response = _mcp_tool_call(self.server, tool, arguments)
        self.assertFalse(response["result"]["isError"], response)
        return json.loads(response["result"]["content"][0]["text"])

    def test_search_with_rerank_returns_the_past_paper_below_the_large_lectures(self) -> None:
        for mode in ("hybrid", "keyword", "vector"):
            with self.subTest(mode=mode):
                self.reranker.calls.clear()

                hits = self._hits(
                    "search",
                    {
                        "query": _QUERY,
                        "material": "past-paper",
                        "k": 1,
                        "rerank": True,
                        "mode": mode,
                    },
                )

                self.assertEqual(
                    [(hit["path"], hit["material_type"]) for hit in hits],
                    [(str(self.paper), "past_paper")],
                )
                self.assertEqual(len(self.reranker.calls), 1)
                passages = self.reranker.calls[0][1]
                self.assertTrue(passages)
                self.assertTrue(all("filler" in passage for passage in passages), passages)

    def test_search_returns_the_past_paper_below_the_large_lectures(self) -> None:
        hits = self._hits("search", {"query": _QUERY, "material": "past-paper", "k": 1})

        self.assertEqual(
            [(hit["path"], hit["material_type"]) for hit in hits],
            [(str(self.paper), "past_paper")],
        )

    def test_similar_returns_the_past_paper_below_the_large_lectures(self) -> None:
        target = str(self.lectures[0])
        first_window = self._hits("similar", {"path": target, "k": 16})
        self.assertLess(len(first_window), 16)
        self.assertNotIn(str(self.paper), [hit["path"] for hit in first_window])

        hits = self._hits("similar", {"path": target, "material": "past-paper", "k": 1})

        self.assertEqual(
            [(hit["path"], hit["material_type"]) for hit in hits],
            [(str(self.paper), "past_paper")],
        )


@unittest.skipUnless(_HAS_REAL_INDEX, _REAL_INDEX_REASON)
class SearcherPathFilterTests(unittest.TestCase):
    """``Searcher`` path filters over a real index crowded by three large files."""

    _MODES = ("hybrid", "keyword", "vector")

    def setUp(self) -> None:
        from seekr.embed import FakeEmbedder
        from seekr.rerank import FakeReranker
        from seekr.search import Searcher
        from seekr.store import Store

        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root = base / "course"
        self.lectures, self.paper = _write_crowded_course(root)
        _index_course(base, root)
        self.store = Store(base / "index.db", "fake", 8, vector_quant="int8")
        self.addCleanup(self.store.close)
        self.chunk_count = self.store.stats()["chunks"]
        # The reranker would put the past paper first, if it were shown it.
        self.reranker = FakeReranker({"filler": 9.0})
        self.searcher = Searcher(self.store, FakeEmbedder(dim=8), self.reranker)

    def _is_paper(self, path: str) -> bool:
        return path == str(self.paper)

    def _is_lecture(self, path: str) -> bool:
        return path != str(self.paper)

    @contextmanager
    def _index_requests(self) -> Iterator[dict[str, list[int]]]:
        """Record the candidate limit of every keyword and vector retrieval."""
        limits: dict[str, list[int]] = {"keyword": [], "vector": []}
        keyword_search = self.store.keyword_search
        vector_search = self.store.vector_search

        def keyword(match_query: str, limit: int, **kwargs: Any) -> Any:
            limits["keyword"].append(limit)
            return keyword_search(match_query, limit, **kwargs)

        def vector(vec: Any, limit: int, **kwargs: Any) -> Any:
            limits["vector"].append(limit)
            return vector_search(vec, limit, **kwargs)

        with (
            mock.patch.object(self.store, "keyword_search", keyword),
            mock.patch.object(self.store, "vector_search", vector),
        ):
            yield limits

    def test_filter_reaches_a_file_below_the_first_candidates(self) -> None:
        for mode in self._MODES:
            with self.subTest(mode=mode):
                unfiltered = self.searcher.get_hits(_QUERY, k=16, mode=mode)
                self.assertLess(len(unfiltered), 16)
                self.assertNotIn(str(self.paper), [hit.path for hit in unfiltered])

                hits = self.searcher.get_hits(
                    _QUERY, k=1, mode=mode, path_filter=self._is_paper
                )

                self.assertEqual([hit.path for hit in hits], [str(self.paper)])

    def test_every_search_entry_point_takes_the_filter(self) -> None:
        expected = [str(self.paper)]

        searched = self.searcher.search(_QUERY, k=1, path_filter=self._is_paper)
        outcome = self.searcher.search_with_metadata(
            _QUERY, k=1, path_filter=self._is_paper
        )

        self.assertEqual([hit.path for hit in searched], expected)
        self.assertEqual([hit.path for hit in outcome.hits], expected)

    def test_filter_applies_before_the_rerank_cap(self) -> None:
        for mode in self._MODES:
            with self.subTest(mode=mode):
                self.reranker.calls.clear()
                unfiltered = self.searcher.get_hits(_QUERY, k=1, mode=mode, rerank=True)
                # Without a filter the past paper never reaches the reranker.
                self.assertNotEqual([hit.path for hit in unfiltered], [str(self.paper)])

                self.reranker.calls.clear()
                hits = self.searcher.get_hits(
                    _QUERY, k=1, mode=mode, rerank=True, path_filter=self._is_paper
                )

                self.assertEqual([hit.path for hit in hits], [str(self.paper)])
                self.assertEqual(len(self.reranker.calls), 1)
                passages = self.reranker.calls[0][1]
                self.assertEqual(len(passages), 1)
                self.assertIn("filler", passages[0])

    def test_rerank_reads_only_accepted_candidates_up_to_its_cap(self) -> None:
        hits = self.searcher.get_hits(
            _QUERY, k=4, rerank=True, path_filter=self._is_lecture
        )

        self.assertEqual(len(hits), 4)
        self.assertEqual(len(self.reranker.calls), 1)
        passages = self.reranker.calls[0][1]
        self.assertEqual(len(passages), 30)
        self.assertFalse(any("filler" in passage for passage in passages))

    def test_filter_met_by_the_first_candidates_asks_the_index_once(self) -> None:
        for mode in self._MODES:
            with self.subTest(mode=mode), self._index_requests() as limits:
                hits = self.searcher.get_hits(
                    _QUERY, k=3, mode=mode, path_filter=self._is_lecture
                )

                self.assertEqual(len(hits), 3)
                self.assertLessEqual(len(limits["keyword"]), 1)
                self.assertLessEqual(len(limits["vector"]), 1)

    def test_filter_accepting_nothing_stops_once_the_index_is_exhausted(self) -> None:
        for mode in self._MODES:
            with self.subTest(mode=mode), self._index_requests() as limits:
                hits = self.searcher.get_hits(
                    _QUERY, k=1, mode=mode, path_filter=lambda path: False
                )

                self.assertEqual(hits, [])
                for asked in (limits["keyword"], limits["vector"]):
                    if not asked:
                        continue
                    self.assertEqual(asked, sorted(set(asked)))
                    self.assertGreater(asked[-1], self.chunk_count)
                    self.assertTrue(
                        all(limit <= self.chunk_count for limit in asked[:-1]), asked
                    )

    def test_filter_keeps_the_per_file_cap(self) -> None:
        hits = self.searcher.get_hits(
            _QUERY, k=10, per_file=2, path_filter=self._is_lecture
        )

        paths = [hit.path for hit in hits]
        self.assertEqual(sorted(set(paths)), sorted(str(path) for path in self.lectures))
        self.assertEqual(len(paths), 6)

    def test_without_a_filter_the_candidates_are_never_deepened(self) -> None:
        for mode in self._MODES:
            with self.subTest(mode=mode), self._index_requests() as limits:
                hits = self.searcher.get_hits(_QUERY, k=16, mode=mode)

                self.assertLess(len(hits), 16)
                self.assertLessEqual(len(limits["keyword"]), 1)
                self.assertLessEqual(len(limits["vector"]), 1)

    def test_similar_filter_reaches_a_file_below_the_first_candidates(self) -> None:
        target = str(self.lectures[0])
        vectors = self.store.get_document_vectors(target)
        unfiltered = self.searcher.similar(vectors, k=16, exclude_path=target)
        self.assertLess(len(unfiltered), 16)
        self.assertNotIn(str(self.paper), [hit.path for hit in unfiltered])

        hits = self.searcher.similar(
            vectors, k=1, exclude_path=target, path_filter=self._is_paper
        )
        nothing = self.searcher.similar(
            vectors, k=1, exclude_path=target, path_filter=lambda path: False
        )

        self.assertEqual([hit.path for hit in hits], [str(self.paper)])
        self.assertEqual(nothing, [])


@unittest.skipUnless(_HAS_REAL_INDEX and _HAS_TYPER, _REAL_INDEX_REASON)
class MaterialRootsSnapshotTests(unittest.TestCase):
    """Hits are rendered under the roots their query ran with, whatever the config says later."""

    def setUp(self) -> None:
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.base / "course"
        # A past paper by its folder; its file name alone says lecture.
        self.paper = self.root / "exams" / "lecture_recap.md"
        self.lecture = self.root / "slides" / "topic.md"
        for path in (self.paper, self.lecture):
            path.parent.mkdir(parents=True)
            path.write_text(f"{_QUERY} {path.stem}\n", encoding="utf-8")
        self.config = _index_course(self.base, self.root)
        self.enterContext(_offline_index(self.config))

    def _then_replace_config(self, query: Any) -> Any:
        """Wrap ``query`` so the config names another root once its hits are back.

        Under the new root the past paper is a top-level file, which read
        again would make it a lecture.
        """

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            hits = query(*args, **kwargs)
            _write_config(self.config, self.root / "exams", self.base / "index.db")
            return hits

        return wrapped

    def _restore_config(self) -> None:
        _write_config(self.config, self.root, self.base / "index.db")

    def test_cli_renders_under_the_roots_of_the_query(self) -> None:
        from seekr import cli_search

        replacing = self._then_replace_config(cli_search.get_hits)
        with mock.patch("seekr.cli_search.get_hits", replacing):
            text = strip_ansi(_invoke_search(self, "--material", "past-paper").output)
            self._restore_config()
            parsed = json.loads(
                _invoke_search(self, "--material", "past-paper", "--json").stdout
            )

        lines = text.splitlines()
        hit_line = next(index for index, line in enumerate(lines) if str(self.paper) in line)
        self.assertEqual(lines[hit_line + 1], "  material: past paper")
        self.assertNotIn(str(self.lecture), text)
        self.assertEqual(
            [(hit["path"], hit["material_type"]) for hit in parsed],
            [(str(self.paper), "past_paper")],
        )

    def test_mcp_serialises_under_the_roots_of_the_query(self) -> None:
        from seekr import cli_search
        from seekr.mcp_server import McpServer

        server = McpServer(
            search_fn=self._then_replace_config(cli_search.get_hits),
            similar_fn=self._then_replace_config(cli_search.get_similar_hits),
        )
        for tool, arguments in (
            ("search", {"query": _QUERY}),
            ("similar", {"path": str(self.lecture)}),
        ):
            with self.subTest(tool=tool):
                self._restore_config()

                response = _mcp_tool_call(server, tool, {**arguments, "material": "past-paper"})

                self.assertFalse(response["result"]["isError"], response)
                payload = json.loads(response["result"]["content"][0]["text"])
                self.assertEqual(
                    [(hit["path"], hit["material_type"]) for hit in payload],
                    [(str(self.paper), "past_paper")],
                )

    def test_a_query_reads_the_config_once(self) -> None:
        from seekr import cli_search
        from seekr.mcp_server import McpServer

        with mock.patch(
            "seekr.cli_search.load_config", wraps=cli_search.load_config
        ) as load_config:
            _invoke_search(self, "--material", "past-paper", "--json")
            self.assertEqual(load_config.call_count, 1)

            load_config.reset_mock()
            server = McpServer()
            for tool, arguments in (
                ("search", {"query": _QUERY}),
                ("similar", {"path": str(self.lecture)}),
            ):
                with self.subTest(tool=tool):
                    load_config.reset_mock()
                    response = _mcp_tool_call(server, tool, arguments)
                    self.assertFalse(response["result"]["isError"], response)
                    self.assertEqual(load_config.call_count, 1)

    def test_unfiltered_hits_keep_the_roots_of_the_query_too(self) -> None:
        from seekr import cli_search

        replacing = self._then_replace_config(cli_search.get_hits)
        with mock.patch("seekr.cli_search.get_hits", replacing):
            parsed = json.loads(_invoke_search(self, "--json").stdout)

        self.assertEqual(
            {hit["path"]: hit["material_type"] for hit in parsed},
            {str(self.paper): "past_paper", str(self.lecture): "lecture"},
        )


class SearcherUnfilteredOverrideCompatTests(unittest.TestCase):
    """Legacy Searcher subclasses without a path_filter kwarg still work unfiltered."""

    def test_search_omits_unset_path_filter_for_legacy_get_hits_override(self) -> None:
        from seekr.search import Searcher

        seen_kwargs: dict[str, Any] = {}

        class LegacyGetHitsSearcher(Searcher):
            def get_hits(
                self,
                query: str,
                k: int = 10,
                mode: str = "hybrid",
                per_file: int = 2,
                rerank: bool = False,
                path_prefix: str | None = None,
                *,
                explain: bool = False,
                kind: str | None = None,
                since_mtime_ns: int | None = None,
                module: str | None = None,
                week_range: tuple[int, int] | None = None,
            ) -> list[Any]:
                seen_kwargs["query"] = query
                seen_kwargs["k"] = k
                return []

        searcher = LegacyGetHitsSearcher(mock.MagicMock(), mock.MagicMock())
        self.assertEqual(searcher.search("gradients", k=3), [])
        self.assertEqual(seen_kwargs, {"query": "gradients", "k": 3})

    def test_get_hits_omits_unset_path_filter_for_legacy_metadata_override(self) -> None:
        from seekr.search import Searcher, SearchOutcome

        seen_kwargs: dict[str, Any] = {}

        class LegacyMetadataSearcher(Searcher):
            def search_with_metadata(
                self,
                query: str,
                k: int = 10,
                mode: str = "hybrid",
                per_file: int = 2,
                rerank: bool = False,
                path_prefix: str | None = None,
                *,
                explain: bool = False,
                kind: str | None = None,
                since_mtime_ns: int | None = None,
                module: str | None = None,
                week_range: tuple[int, int] | None = None,
                correct_typos: bool = True,
            ) -> SearchOutcome:
                seen_kwargs["query"] = query
                seen_kwargs["k"] = k
                return SearchOutcome(hits=[])

        searcher = LegacyMetadataSearcher(mock.MagicMock(), mock.MagicMock())
        self.assertEqual(searcher.get_hits("gradients", k=4), [])
        self.assertEqual(seen_kwargs, {"query": "gradients", "k": 4})


@unittest.skipUnless(_HAS_REAL_INDEX and _HAS_TYPER, _REAL_INDEX_REASON)
class ServiceRerankMaterialBypassTests(unittest.TestCase):
    """Combined material + rerank bypasses wire shortcuts to filter before reranking."""

    def test_cli_and_mcp_bypass_wire_service_and_daemon_for_material_rerank(self) -> None:
        from seekr import cli_search
        from seekr.mcp_server import McpServer
        from seekr.rerank import FakeReranker
        from seekr.search import Hit

        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root = base / "course"
        _lectures, deep_paper = _write_crowded_course(root)
        early_paper = root / "exams" / "early_exam.md"
        early_paper.parent.mkdir(parents=True, exist_ok=True)
        early_paper.write_text(f"{_QUERY} {_QUERY} early\n", encoding="utf-8")

        cfg = _index_course(base, root)
        self.enterContext(
            _offline_index(cfg, reranker=FakeReranker({"filler": 9.0, "early": 0.0}))
        )

        # Simulate a live loopback service / daemon that reranked its top-30
        # unfiltered candidates and returned only the weak early past paper.
        wire_hit = Hit(
            chunk_id=1,
            path=str(early_paper),
            loc_start=1,
            locator="lines 1-1",
            snippet=f"{_QUERY} early",
            score=0.0,
            kind="markdown",
        )
        with (
            mock.patch("seekr.cli_search._service_hits", return_value=[wire_hit]) as svc,
            mock.patch("seekr.cli_search._daemon_search", return_value=[wire_hit]) as daemon,
        ):
            cli_hits = cli_search.get_hits(
                _QUERY,
                k=1,
                mode="keyword",
                rerank=True,
                material="past-paper",
            )
            self.assertEqual([hit.path for hit in cli_hits], [str(deep_paper)])

            resp = _mcp_tool_call(
                McpServer(),
                "search",
                {"query": _QUERY, "k": 1, "mode": "keyword", "rerank": True, "material": "past-paper"},
            )
            self.assertFalse(resp["result"]["isError"], resp)
            mcp_payload = json.loads(resp["result"]["content"][0]["text"])
            self.assertEqual([hit["path"] for hit in mcp_payload], [str(deep_paper)])
            self.assertEqual(mcp_payload[0]["material_type"], "past_paper")
            self.assertEqual(svc.call_count, 0)
            self.assertEqual(daemon.call_count, 0)
