"""Regression tests for wiring the command modules into the root CLI."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from _cli_output import strip_ansi

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CLI_PATH = SRC / "seekr" / "cli.py"
_HAS_TYPER = importlib.util.find_spec("typer") is not None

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
            return [_hit_for("/course/lectures/lecture1.pdf", 1)]

        server = McpServer(search_fn=fake_search, similar_fn=lambda *a, **kw: [])
        response = self._call(
            server, "search", {"query": "trees", "material": "past paper"}
        )
        assert response is not None

        self.assertFalse(response["result"]["isError"], response)
        self.assertEqual(search_calls[0]["material"], "past_paper")
        payload = json.loads(response["result"]["content"][0]["text"])
        self.assertEqual(payload[0]["material_type"], "lecture")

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
