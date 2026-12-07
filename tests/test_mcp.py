"""Tests for the stdio MCP JSON-RPC 2.0 server (seekr mcp)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

from _platform import short_tempdir
from seekr import cli_search, pathnorm
from seekr.config import Config
from seekr.embed import FakeEmbedder
from seekr.indexer import Indexer
from seekr.mcp_server import McpServer, read_modules, read_section
from seekr.models import ChunkSpec, Hit, HitExplain, text_sha
from seekr.store import Store, StoredChunk

_HAS_NUMPY = importlib.util.find_spec("numpy") is not None
_HAS_SQLITE_VEC = importlib.util.find_spec("sqlite_vec") is not None
_HAS_TYPER = importlib.util.find_spec("typer") is not None


def _has_fts5() -> bool:
    conn = sqlite3.connect(":memory:")
    try:
        options = {row[0] for row in conn.execute("PRAGMA compile_options")}
    finally:
        conn.close()
    return "ENABLE_FTS5" in options


_NEEDS_REAL_SUBPROCESS = _HAS_NUMPY and _HAS_SQLITE_VEC and _HAS_TYPER and _has_fts5()


@contextmanager
def _fake_vector_backend() -> Iterator[None]:
    """Replace the sqlite-vec backend so index fixtures need no vector package."""

    def create_table(conn: sqlite3.Connection, dim: int) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks_vec ("
            "rowid INTEGER PRIMARY KEY, embedding BLOB NOT NULL)"
        )

    def serialize(vector: object) -> bytes:
        if isinstance(vector, (bytes, bytearray)):
            return bytes(vector)
        return vector.tobytes()  # type: ignore[attr-defined]

    with (
        mock.patch("seekr.store._load_vector_extension", lambda conn: None),
        mock.patch("seekr.store._create_vector_table", create_table),
        mock.patch("seekr.store._serialize_vector", serialize),
    ):
        yield


class _InterleavingConnection:
    """Read-only connection proxy that commits a write between two queries."""

    def __init__(
        self, real: sqlite3.Connection, trigger_sql: str, write: Callable[[], None]
    ) -> None:
        self._real = real
        self._trigger_sql = trigger_sql
        self._write = write

    def execute(self, sql: str, params: object = ()) -> Any:
        if self._trigger_sql in sql:
            self._write()
        return self._real.execute(sql, params)

    def close(self) -> None:
        self._real.close()


class McpProtocolTests(unittest.TestCase):
    def test_stdio_protocol_tools_and_error_isolation(self) -> None:
        search_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        similar_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def fake_search(*args: Any, **kwargs: Any) -> list[Hit]:
            search_calls.append((args, kwargs))
            if args[0] == "boom":
                raise RuntimeError("index temporarily unavailable")
            return [
                Hit(
                    chunk_id=3,
                    path="/repo/notes.md",
                    locator="§Intro",
                    loc_start=1.0,
                    snippet="hybrid semantic match",
                    score=0.0328,
                    kind="markdown",
                    explain=HitExplain(keyword_rank=1, keyword_bm25=-3.2, rrf_score=0.0328),
                )
            ]

        def fake_similar(*args: Any, **kwargs: Any) -> list[Hit]:
            similar_calls.append((args, kwargs))
            return [
                Hit(
                    chunk_id=7,
                    path="/repo/related.py",
                    locator="L1-10",
                    loc_start=1.0,
                    snippet="def helper(): ...",
                    score=0.88,
                    kind="code",
                )
            ]

        messages = [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05"},
                }
            ),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "search",
                        "arguments": {
                            "query": "semantic",
                            "k": 5,
                            "mode": "hybrid",
                            "per_file": 1,
                            "path": "/repo",
                            "kind": "markdown",
                            "since": "7d",
                            "explain": True,
                        },
                    },
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "similar",
                        "arguments": {"path": "/repo/notes.md", "k": 3, "kind": "code"},
                    },
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "search", "arguments": {"query": "boom"}},
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {"name": "bogus", "arguments": {}},
                }
            ),
            "{not json",
            "[1, 2, 3]",
            json.dumps({"jsonrpc": "2.0", "id": 8, "method": "unknown/method"}),
        ]

        stdin = io.StringIO("\n".join(messages) + "\n")
        stdout = io.StringIO()
        server = McpServer(search_fn=fake_search, similar_fn=fake_similar, version="0.1.0")
        server.serve_stdio(stdin=stdin, stdout=stdout)

        responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        # 11 input lines minus 1 notification = 10 JSON-RPC responses.
        self.assertEqual(len(responses), 10)

        init = responses[0]
        self.assertEqual(init["id"], 1)
        self.assertEqual(init["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(init["result"]["serverInfo"], {"name": "seekr", "version": "0.1.0"})

        self.assertEqual(responses[1], {"jsonrpc": "2.0", "id": 2, "result": {}})

        tools_res = responses[2]["result"]["tools"]
        self.assertEqual(
            [t["name"] for t in tools_res],
            ["search", "similar", "get_section", "list_modules"],
        )
        self.assertEqual(tools_res[0]["inputSchema"]["required"], ["query"])

        search_res = responses[3]["result"]
        self.assertFalse(search_res["isError"])
        search_hits = json.loads(search_res["content"][0]["text"])
        self.assertEqual(search_hits[0]["path"], "/repo/notes.md")
        self.assertEqual(search_hits[0]["explain"]["keyword_rank"], 1)
        self.assertEqual(
            search_calls[0],
            (
                ("semantic",),
                {
                    "k": 5,
                    "mode": "hybrid",
                    "per_file": 1,
                    "rerank": False,
                    "path_prefix": "/repo",
                    "explain": True,
                    "kind": "markdown",
                    "since": "7d",
                },
            ),
        )

        sim_res = responses[4]["result"]
        self.assertFalse(sim_res["isError"])
        sim_hits = json.loads(sim_res["content"][0]["text"])
        self.assertEqual(sim_hits[0]["path"], "/repo/related.py")
        self.assertEqual(
            similar_calls[0],
            (
                (Path("/repo/notes.md"),),
                {"k": 3, "per_file": 1, "path_prefix": None, "kind": "code", "since": None},
            ),
        )

        boom_res = responses[5]["result"]
        self.assertTrue(boom_res["isError"])
        self.assertIn("temporarily unavailable", boom_res["content"][0]["text"])

        unknown_tool_res = responses[6]["result"]
        self.assertTrue(unknown_tool_res["isError"])
        self.assertIn("unknown tool", unknown_tool_res["content"][0]["text"])

        self.assertEqual(responses[7]["error"]["code"], -32700)
        self.assertEqual(responses[8]["error"]["code"], -32600)
        self.assertEqual(responses[9]["error"]["code"], -32601)


@unittest.skipUnless(
    _NEEDS_REAL_SUBPROCESS,
    "numpy, sqlite-vec, typer and FTS5 are required",
)
class SubprocessMcpRoundtripTests(unittest.TestCase):
    def test_seekr_mcp_subprocess_stdio_search_roundtrip(self) -> None:
        src = Path(__file__).resolve().parents[1] / "src"
        with short_tempdir("seekr-mcp-") as tmp:
            base = Path(tmp)
            root = base / "repo"
            root.mkdir()
            note_md = root / "guide.md"
            note_md.write_text("# Search\n\nzirconium retrieval guide.\n", encoding="utf-8")
            code_py = root / "solver.py"
            code_py.write_text("def solve():\n    return 'zirconium'\n", encoding="utf-8")

            db_path = base / "index.db"
            cfg = Config(roots=(root,), db_path=db_path, embed_model="fake")
            store = Store(db_path, "fake", 8, vector_quant="int8")
            try:
                Indexer(store, FakeEmbedder(dim=8), cfg).sync([root])
            finally:
                store.close()

            cfg_dir = base / "config" / "seekr"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "config.toml").write_text(
                "\n".join(
                    [
                        f'db_path = "{db_path.as_posix()}"',
                        f'roots = ["{root.as_posix()}"]',
                        'embed_model = "fake"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            env = dict(os.environ)
            env["XDG_CONFIG_HOME"] = str(base / "config")
            env["XDG_DATA_HOME"] = str(base / "data")
            env["XDG_RUNTIME_DIR"] = str(base / "runtime")
            # Windows and macOS do not read XDG_CONFIG_HOME.
            env["SEEKR_CONFIG"] = str(cfg_dir / "config.toml")
            env["PYTHONPATH"] = os.pathsep.join(
                [str(src), env.get("PYTHONPATH", "")]
            ).rstrip(os.pathsep)

            payload = "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {
                                "name": "search",
                                "arguments": {
                                    "query": "zirconium",
                                    "mode": "keyword",
                                    "kind": "markdown",
                                    "explain": True,
                                },
                            },
                        }
                    ),
                ]
            ) + "\n"

            proc = subprocess.run(
                [sys.executable, "-m", "seekr.cli", "mcp"],
                input=payload,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=15.0,
            )

        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr.strip(), "")
        responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in responses], [1, 2, 3])
        tool_result = responses[2]["result"]
        self.assertFalse(tool_result["isError"], tool_result)
        hits = json.loads(tool_result["content"][0]["text"])
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["path"], str(note_md.resolve()))
        self.assertEqual(hits[0]["explain"]["keyword_rank"], 1)


class McpModuleWeekTests(unittest.TestCase):
    def test_tools_list_has_module_and_week(self) -> None:
        server = McpServer()
        response = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert response is not None
        tools = {tool["name"]: tool for tool in response["result"]["tools"]}
        for tool_name in ("search", "similar"):
            props = tools[tool_name]["inputSchema"]["properties"]
            self.assertIn("module", props)
            self.assertEqual(props["module"]["type"], "string")
            self.assertIn("week", props)
            self.assertEqual(props["week"]["type"], "string")

    def test_search_tool_passes_module_week(self) -> None:
        search_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        similar_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def fake_search(*args: Any, **kwargs: Any) -> list[Hit]:
            search_calls.append((args, kwargs))
            return [
                Hit(
                    chunk_id=1,
                    path="/course/ml/week4/trees.md",
                    locator="§Intro",
                    loc_start=1.0,
                    snippet="trees",
                    score=0.9,
                    kind="markdown",
                    module="ml",
                    week=4,
                )
            ]

        def fake_similar(*args: Any, **kwargs: Any) -> list[Hit]:
            similar_calls.append((args, kwargs))
            return []

        server = McpServer(search_fn=fake_search, similar_fn=fake_similar)
        search_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "search",
                    "arguments": {"query": "trees", "module": "ml", "week": "3-5"},
                },
            }
        )
        assert search_resp is not None
        self.assertFalse(search_resp["result"]["isError"])
        self.assertEqual(search_calls[0][1]["module"], "ml")
        self.assertEqual(search_calls[0][1]["week"], "3-5")
        payload = json.loads(search_resp["result"]["content"][0]["text"])
        self.assertEqual(payload[0]["module"], "ml")
        self.assertEqual(payload[0]["week"], 4)

        sim_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "similar",
                    "arguments": {"path": "/course/a.md", "module": "ml", "week": "4"},
                },
            }
        )
        assert sim_resp is not None
        self.assertFalse(sim_resp["result"]["isError"])
        self.assertEqual(similar_calls[0][1]["module"], "ml")
        self.assertEqual(similar_calls[0][1]["week"], "4")

    def test_mcp_result_includes_highlights(self) -> None:
        def fake_search(*args: Any, **kwargs: Any) -> list[Hit]:
            return [
                Hit(
                    chunk_id=1,
                    path="/course/ml/week4/trees.md",
                    locator="§Intro",
                    loc_start=1.0,
                    snippet="decision trees",
                    score=0.9,
                    kind="markdown",
                    highlights=((9, 14),),
                )
            ]

        server = McpServer(search_fn=fake_search, similar_fn=lambda *a, **kw: [])
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"query": "trees"}},
            }
        )
        assert resp is not None
        self.assertFalse(resp["result"]["isError"])
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload[0]["highlights"], [[9, 14]])

    def test_tools_list_kind_enums_include_office_and_notebooks(self) -> None:
        server = McpServer()
        response = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert response is not None
        tools = {tool["name"]: tool for tool in response["result"]["tools"]}
        expected = {"code", "markdown", "notebook", "pdf", "slides", "text", "transcript", "word"}
        for tool_name in ("search", "similar"):
            enum_values = set(tools[tool_name]["inputSchema"]["properties"]["kind"]["enum"])
            self.assertEqual(enum_values, expected)

    def test_search_tool_spread(self) -> None:
        list_server = McpServer()
        list_resp = list_server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        )
        assert list_resp is not None
        tools = {tool["name"]: tool for tool in list_resp["result"]["tools"]}
        search_props = tools["search"]["inputSchema"]["properties"]
        self.assertIn("spread", search_props)
        self.assertEqual(search_props["spread"]["type"], "boolean")
        self.assertEqual(search_props["spread"]["default"], False)

        calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        main_hit = Hit(
            chunk_id=10,
            path="/course/machine-learning/week4/trees.md",
            locator="§Trees",
            loc_start=1.0,
            snippet="decision trees",
            score=0.9,
            kind="markdown",
            module="machine-learning",
            week=4,
        )
        spread_hits = [
            main_hit,
            Hit(
                chunk_id=20,
                path="/course/machine-learning/week2/intro.md",
                locator="§Intro",
                loc_start=1.0,
                snippet="trees intro",
                score=0.7,
                kind="markdown",
                module="machine-learning",
                week=2,
            ),
        ]

        def fake_search(*args: Any, **kwargs: Any) -> list[Hit]:
            calls.append((args, kwargs))
            if args[0] == "missing":
                return []
            if len(calls) == 1:
                return [main_hit]
            return spread_hits

        server = McpServer(search_fn=fake_search, similar_fn=lambda *a, **kw: [])
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "search",
                    "arguments": {
                        "query": "trees",
                        "k": 5,
                        "mode": "keyword",
                        "per_file": 1,
                        "rerank": True,
                        "path": "/course",
                        "kind": "markdown",
                        "since": "7d",
                        "module": "ml",
                        "week": "1-6",
                        "explain": True,
                        "spread": True,
                    },
                },
            }
        )
        assert resp is not None
        self.assertFalse(resp["result"]["isError"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][0], ("trees",))
        self.assertEqual(
            calls[1][1],
            {
                "k": 30,
                "mode": "keyword",
                "per_file": 2,
                "rerank": False,
                "path_prefix": "/course",
                "kind": "markdown",
                "since": "7d",
                "module": "ml",
                "week": "1-6",
            },
        )
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(set(payload), {"hits", "spread"})
        self.assertEqual([item["chunk_id"] for item in payload["hits"]], [10])
        self.assertEqual(
            payload["spread"],
            [
                {"module": "machine-learning", "week": 2, "first": True, "chunk_ids": [20]},
                {"module": "machine-learning", "week": 4, "first": False, "chunk_ids": [10]},
            ],
        )

        calls.clear()
        empty_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "search",
                    "arguments": {"query": "missing", "spread": True},
                },
            }
        )
        assert empty_resp is not None
        self.assertFalse(empty_resp["result"]["isError"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            json.loads(empty_resp["result"]["content"][0]["text"]),
            {"hits": [], "spread": []},
        )

        bad_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "search",
                    "arguments": {"query": "trees", "spread": "yes"},
                },
            }
        )
        assert bad_resp is not None
        self.assertTrue(bad_resp["result"]["isError"])


class _SectionIndexTestCase(unittest.TestCase):
    """Shared fixture: a real index with hand-crafted documents and chunks."""

    def setUp(self) -> None:
        self._tmp = short_tempdir("seekr-mcp-section-")
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.db_path = self.base / "index.db"
        self._backend = _fake_vector_backend()
        self._backend.__enter__()
        self.addCleanup(self._backend.__exit__, None, None, None)
        self.store = Store(self.db_path, "fake", 8)
        self.addCleanup(self.store.close)
        self.cfg = Config(roots=(self.base,), db_path=self.db_path, embed_model="fake")

        self.pages_path = str((self.base / "ml" / "week4" / "book.pdf").resolve())
        self.add_document(
            self.pages_path,
            [
                ChunkSpec(text="cover page text", locator="p.1", loc_start=1.0),
                ChunkSpec(text="page four first half", locator="p.4", loc_start=4.0),
                ChunkSpec(text="page four second half", locator="p.4", loc_start=4.0),
                ChunkSpec(text="page forty text", locator="p.40", loc_start=40.0),
                ChunkSpec(text="page forty one text", locator="p.41", loc_start=41.0),
            ],
            kind="pdf",
            module="ml",
            week=4,
        )
        self.notes_path = str((self.base / "ml" / "week4" / "notes.md").resolve())
        self.add_document(
            self.notes_path,
            [
                ChunkSpec(text="intro text", locator="§Intro", loc_start=1.0),
                ChunkSpec(text="basics text", locator="§Intro > §Basics", loc_start=3.0),
                ChunkSpec(text="introduction text", locator="§Introduction", loc_start=5.0),
                ChunkSpec(text="results text", locator="§Results", loc_start=7.0),
            ],
            kind="markdown",
            module="ml",
            week=4,
        )

    def add_document(
        self,
        path: str | Path,
        specs: list[ChunkSpec],
        *,
        kind: str = "markdown",
        module: str | None = None,
        week: int | None = None,
    ) -> int:
        stored_path = str(Path(path).resolve())
        doc_id = self.store.upsert_document(
            stored_path, 1_000_000_000, 128, "deadbeef", kind, module=module, week=week
        )
        stored = [
            StoredChunk(spec=spec, text_sha=text_sha(spec.text), vector=b"\x00" * 32)
            for spec in specs
        ]
        self.store.replace_chunks(doc_id, stored)
        return doc_id

    def empty_index_cfg(self) -> Config:
        db_path = self.base / "empty.db"
        with _fake_vector_backend():
            store = Store(db_path, "fake", 8)
            store.close()
        return Config(roots=(self.base,), db_path=db_path, embed_model="fake")


@unittest.skipUnless(_has_fts5(), "FTS5 is required for the index fixtures")
class McpGetSectionReaderTests(_SectionIndexTestCase):
    def setUp(self) -> None:
        super().setUp()
        # Plain text has no headings, so every chunk stores an empty locator.
        self.plain_path = str((self.base / "ml" / "week4" / "plain.txt").resolve())
        self.add_document(
            self.plain_path,
            [
                ChunkSpec(text="plain alpha text", locator="", loc_start=0.0),
                ChunkSpec(text="plain beta text", locator="", loc_start=0.0),
                ChunkSpec(text="plain gamma text", locator="", loc_start=0.0),
            ],
            kind="text",
            module="ml",
            week=4,
        )

    def test_read_section_empty_locator_matches_plain_text_chunks(self) -> None:
        payload = read_section(self.plain_path, locator="", context_chunks=0, cfg=self.cfg)
        self.assertEqual(payload["total_chunks"], 3)
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [0, 1, 2])
        self.assertEqual(
            [c["text"] for c in payload["chunks"]],
            ["plain alpha text", "plain beta text", "plain gamma text"],
        )
        # An empty locator must not swallow chunks that have real locators.
        with self.assertRaises(LookupError) as ctx:
            read_section(self.pages_path, locator="", cfg=self.cfg)
        self.assertIn("available locators", str(ctx.exception))

    def test_read_section_path_only_anchors_at_first_chunk(self) -> None:
        payload = read_section(self.plain_path, cfg=self.cfg)
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [0, 1])
        payload = read_section(self.plain_path, context_chunks=0, cfg=self.cfg)
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [0])

    def test_read_section_reads_one_consistent_snapshot(self) -> None:
        def concurrent_write() -> None:
            writer = sqlite3.connect(str(self.db_path))
            try:
                writer.execute(
                    "INSERT INTO chunks(doc_id, text, text_sha, locator, loc_start) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (1, "late page four chunk", "late-sha", "p.4", 4.0),
                )
                writer.commit()
            finally:
                writer.close()

        real_open = cli_search._read_only_connection

        def open_proxy(db_path: Path) -> Any:
            return _InterleavingConnection(
                real_open(db_path),
                "SELECT locator, text FROM chunks",
                concurrent_write,
            )

        with (
            mock.patch.object(cli_search, "_read_only_connection", open_proxy),
            mock.patch(
                "seekr.mcp_server._read_only_connection", open_proxy, create=True
            ),
        ):
            payload = read_section(
                self.pages_path, locator="p.4", context_chunks=0, cfg=self.cfg
            )
        self.assertEqual(payload["total_chunks"], 5)
        self.assertNotIn(
            "late page four chunk", [c["text"] for c in payload["chunks"]]
        )

    def test_read_section_exact_path_match_avoids_filesystem_probe(self) -> None:
        real_resolve = Path.resolve

        def refusing_resolve(self: Path, *args: Any, **kwargs: Any) -> Path:
            if self.name == "book.pdf":
                raise AssertionError(
                    "document path was resolved before the database lookup"
                )
            return real_resolve(self, *args, **kwargs)

        with mock.patch.object(Path, "resolve", refusing_resolve):
            payload = read_section(
                self.pages_path, locator="p.4", context_chunks=0, cfg=self.cfg
            )
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [1, 2])

    def test_read_section_matches_unicode_normalized_path_variants(self) -> None:
        nfc = str((self.base / "ml" / "week4" / "caf\u00e9-notes.md").resolve())
        self.add_document(
            nfc,
            [ChunkSpec(text="cafe notes text", locator="§Notes", loc_start=1.0)],
            module="ml",
        )
        nfd = nfc.replace("caf\u00e9", "cafe\u0301")
        with mock.patch.object(pathnorm, "_PLATFORM", "darwin"):
            payload = read_section(nfd, locator="§Notes", context_chunks=0, cfg=self.cfg)
        self.assertEqual(payload["path"], nfc)
        self.assertEqual([c["text"] for c in payload["chunks"]], ["cafe notes text"])

    def test_read_section_case_folding_follows_platform_rules(self) -> None:
        mismatched = self.pages_path.replace("book.pdf", "Book.PDF")
        with (
            mock.patch.object(pathnorm, "_PLATFORM", "linux"),
            self.assertRaises(LookupError),
        ):
            read_section(mismatched, locator="p.4", cfg=self.cfg)
        with mock.patch.object(pathnorm, "_PLATFORM", "darwin"):
            payload = read_section(
                mismatched, locator="p.4", context_chunks=0, cfg=self.cfg
            )
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [1, 2])

    def test_read_section_miss_never_probes_the_filesystem(self) -> None:
        real_resolve = Path.resolve
        real_is_file = Path.is_file

        def refusing_resolve(self: Path, *args: Any, **kwargs: Any) -> Path:
            if self.name == "ghost.md":
                raise AssertionError("miss path was resolved against the filesystem")
            return real_resolve(self, *args, **kwargs)

        def refusing_is_file(self: Path, *args: Any, **kwargs: Any) -> bool:
            if self.name == "ghost.md":
                raise AssertionError("miss path was probed with is_file")
            return real_is_file(self, *args, **kwargs)

        ghost = str(self.base / "ml" / "week4" / "ghost.md")
        with (
            mock.patch.object(Path, "resolve", refusing_resolve),
            mock.patch.object(Path, "is_file", refusing_is_file),
            self.assertRaises(LookupError) as ctx,
        ):
            read_section(ghost, locator="p.1", cfg=self.cfg)
        message = str(ctx.exception)
        self.assertIn("is not indexed", message)
        self.assertIn("seekr index", message)
        self.assertIn("search", message)

    def test_read_section_miss_never_resolves_named_tilde_accounts(self) -> None:
        try:
            import pwd
        except ImportError:
            self.skipTest("pwd module is POSIX-only")

        def refusing_getpwnam(name: str) -> Any:
            raise AssertionError(f"named account lookup triggered for {name!r}")

        with (
            mock.patch.object(pwd, "getpwnam", refusing_getpwnam),
            self.assertRaises(LookupError) as ctx,
        ):
            read_section("~otheruser/ghost.md", locator="p.1", cfg=self.cfg)
        self.assertIn("is not indexed", str(ctx.exception))

    def test_readers_reuse_the_shared_read_only_connection(self) -> None:
        real_open = cli_search._read_only_connection
        opened: list[Path] = []

        def spy(db_path: Path) -> sqlite3.Connection:
            opened.append(db_path)
            return real_open(db_path)

        with mock.patch.object(cli_search, "_read_only_connection", spy):
            read_section(self.pages_path, locator="p.4", context_chunks=0, cfg=self.cfg)
            read_modules(cfg=self.cfg)
        self.assertEqual(len(opened), 2)

    def test_read_section_by_locator_returns_run_with_context(self) -> None:
        payload = read_section(self.pages_path, locator="p.4", cfg=self.cfg)
        self.assertEqual(payload["path"], self.pages_path)
        self.assertEqual(payload["kind"], "pdf")
        self.assertEqual(payload["module"], "ml")
        self.assertEqual(payload["week"], 4)
        self.assertEqual(payload["total_chunks"], 5)
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [0, 1, 2, 3])
        self.assertEqual(
            [c["locator"] for c in payload["chunks"]],
            ["p.1", "p.4", "p.4", "p.40"],
        )
        self.assertEqual(
            [c["text"] for c in payload["chunks"]],
            [
                "cover page text",
                "page four first half",
                "page four second half",
                "page forty text",
            ],
        )
        for chunk in payload["chunks"]:
            self.assertEqual(
                set(chunk),
                {"path", "locator", "module", "week", "text", "chunk_index", "kind"},
            )
            self.assertEqual(chunk["path"], self.pages_path)
            self.assertEqual(chunk["module"], "ml")
            self.assertEqual(chunk["week"], 4)
            self.assertEqual(chunk["kind"], "pdf")

    def test_read_section_locator_without_context(self) -> None:
        payload = read_section(
            self.pages_path, locator="p.4", context_chunks=0, cfg=self.cfg
        )
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [1, 2])

    def test_read_section_page_prefix_does_not_match_longer_page(self) -> None:
        payload = read_section(
            self.pages_path, locator="p.40", context_chunks=0, cfg=self.cfg
        )
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [3])
        payload = read_section(self.pages_path, locator="p.4", context_chunks=0, cfg=self.cfg)
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [1, 2])

    def test_read_section_heading_prefix_matches_nested_sections(self) -> None:
        payload = read_section(
            self.notes_path, locator="§Intro", context_chunks=0, cfg=self.cfg
        )
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [0, 1])

    def test_read_section_locator_case_fallback(self) -> None:
        payload = read_section(
            self.notes_path, locator="§intro", context_chunks=0, cfg=self.cfg
        )
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [0, 1])
        payload = read_section(self.pages_path, locator="P.4", context_chunks=0, cfg=self.cfg)
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [1, 2])

    def test_read_section_by_chunk_index_with_context(self) -> None:
        payload = read_section(self.pages_path, chunk_index=1, cfg=self.cfg)
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [0, 1, 2])
        payload = read_section(
            self.pages_path, chunk_index=1, context_chunks=0, cfg=self.cfg
        )
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [1])
        payload = read_section(
            self.pages_path, chunk_index=1, context_chunks=99, cfg=self.cfg
        )
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [0, 1, 2, 3, 4])
        payload = read_section(
            self.pages_path, chunk_index=1, context_chunks=-3, cfg=self.cfg
        )
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [1])
        payload = read_section(self.pages_path, chunk_index=4, cfg=self.cfg)
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [3, 4])

    def test_read_section_chunk_index_out_of_range(self) -> None:
        with self.assertRaises(LookupError) as ctx:
            read_section(self.pages_path, chunk_index=5, cfg=self.cfg)
        message = str(ctx.exception)
        self.assertIn("out of range", message)
        self.assertIn("5 chunks", message)
        with self.assertRaises(LookupError):
            read_section(self.pages_path, chunk_index=99, cfg=self.cfg)

    def test_read_section_locator_not_found_lists_available(self) -> None:
        with self.assertRaises(LookupError) as ctx:
            read_section(self.pages_path, locator="p.99", cfg=self.cfg)
        message = str(ctx.exception)
        self.assertIn("p.99", message)
        self.assertIn("available locators", message)
        self.assertIn("p.1", message)
        self.assertIn("p.40", message)
        self.assertNotIn("§Intro", message)

    def test_read_section_locator_error_caps_suggestions(self) -> None:
        specs = [
            ChunkSpec(text=f"page {i} text", locator=f"p.{i}", loc_start=float(i))
            for i in range(1, 36)
        ]
        big_path = str((self.base / "big.pdf").resolve())
        self.add_document(big_path, specs, kind="pdf")
        with self.assertRaises(LookupError) as ctx:
            read_section(big_path, locator="p.99", cfg=self.cfg)
        message = str(ctx.exception)
        self.assertIn("p.30", message)
        self.assertIn("5 more", message)
        self.assertNotIn("p.31", message)

    def test_read_section_unindexed_paths(self) -> None:
        with self.assertRaises(LookupError) as ctx:
            read_section(str(self.base / "missing.md"), locator="p.1", cfg=self.cfg)
        message = str(ctx.exception)
        self.assertIn("path is not indexed", message)
        self.assertIn("search", message)

        unindexed = self.base / "unindexed.md"
        unindexed.write_text("on disk but never indexed\n", encoding="utf-8")
        with self.assertRaises(LookupError) as ctx:
            read_section(str(unindexed.resolve()), locator="p.1", cfg=self.cfg)
        message = str(ctx.exception)
        self.assertIn("is not indexed", message)
        self.assertIn("seekr index", message)

    def test_read_section_resolves_relative_paths(self) -> None:
        cwd = os.getcwd()
        os.chdir(self.base)
        try:
            payload = read_section(
                "ml/week4/book.pdf", locator="p.4", context_chunks=0, cfg=self.cfg
            )
        finally:
            os.chdir(cwd)
        self.assertEqual(payload["path"], self.pages_path)
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [1, 2])

    def test_read_section_resolves_relative_paths_from_short_or_symlinked_cwd(self) -> None:
        alias_cwd = str(self.base.parent / "SHORT~1")
        canonical_cwd = str(self.base.resolve())
        real_realpath = os.path.realpath

        def fake_realpath(value: str | os.PathLike[str], **kwargs: Any) -> str:
            text = os.fspath(value)
            if text == alias_cwd:
                return canonical_cwd
            return real_realpath(text, **kwargs)

        real_resolve = Path.resolve

        def refusing_resolve(self: Path, *args: Any, **kwargs: Any) -> Path:
            if self.name == "book.pdf":
                raise AssertionError("document path was probed on disk")
            return real_resolve(self, *args, **kwargs)

        with (
            mock.patch("os.getcwd", return_value=alias_cwd),
            mock.patch("os.path.realpath", side_effect=fake_realpath),
            mock.patch.object(Path, "resolve", refusing_resolve),
        ):
            payload = read_section(
                "ml/week4/book.pdf", locator="p.4", context_chunks=0, cfg=self.cfg
            )
        self.assertEqual(payload["path"], self.pages_path)
        self.assertEqual([c["chunk_index"] for c in payload["chunks"]], [1, 2])

    def test_read_section_on_empty_index(self) -> None:
        cfg = self.empty_index_cfg()
        with self.assertRaises(LookupError) as ctx:
            read_section(str(self.base / "anything.md"), locator="p.1", cfg=cfg)
        self.assertIn("path is not indexed", str(ctx.exception))

    def test_read_section_without_index_file(self) -> None:
        cfg = Config(
            roots=(self.base,),
            db_path=self.base / "absent.db",
            embed_model="fake",
        )
        with self.assertRaises(LookupError) as ctx:
            read_section(str(self.base / "anything.md"), locator="p.1", cfg=cfg)
        self.assertIn("no index found", str(ctx.exception))

    def test_read_section_rejects_pre_course_schema(self) -> None:
        self.store.set_meta_value("schema_version", "2")
        with self.assertRaises(ValueError) as ctx:
            read_section(self.pages_path, locator="p.4", cfg=self.cfg)
        self.assertIn("schema version", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            read_modules(cfg=self.cfg)
        self.assertIn("schema version", str(ctx.exception))


@unittest.skipUnless(_has_fts5(), "FTS5 is required for the index fixtures")
class McpListModulesReaderTests(_SectionIndexTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.add_document(
            self.base / "ml" / "week2" / "handout.pdf",
            [
                ChunkSpec(text="handout page one", locator="p.1", loc_start=1.0),
                ChunkSpec(text="handout page two", locator="p.2", loc_start=2.0),
            ],
            kind="pdf",
            module="ml",
            week=2,
        )
        self.add_document(
            self.base / "ml" / "extra.md",
            [ChunkSpec(text="extra ml notes", locator="§Notes", loc_start=1.0)],
            module="ml",
        )
        self.add_document(
            self.base / "stats" / "week1" / "basics.md",
            [ChunkSpec(text="basic statistics notes", locator="§Basics", loc_start=1.0)],
            module="stats",
            week=1,
        )
        self.add_document(
            self.base / "Zebra" / "week10" / "stripes.md",
            [ChunkSpec(text="zebra stripes notes", locator="§Stripes", loc_start=1.0)],
            module="Zebra",
            week=10,
        )
        self.add_document(
            self.base / "loose.md",
            [
                ChunkSpec(text="loose one", locator="¶0", loc_start=0.0),
                ChunkSpec(text="loose two", locator="¶0", loc_start=0.0),
                ChunkSpec(text="loose three", locator="¶0", loc_start=0.0),
            ],
        )

    def test_read_modules_counts_and_sorting(self) -> None:
        payload = read_modules(cfg=self.cfg)
        self.assertEqual(
            [m["module"] for m in payload["modules"]], ["ml", "stats", "Zebra"]
        )
        ml = payload["modules"][0]
        self.assertEqual(ml["documents"], 4)
        self.assertEqual(ml["chunks"], 5 + 4 + 2 + 1)
        self.assertEqual(ml["weeks"], [2, 4])
        stats = payload["modules"][1]
        self.assertEqual(stats["documents"], 1)
        self.assertEqual(stats["chunks"], 1)
        self.assertEqual(stats["weeks"], [1])
        zebra = payload["modules"][2]
        self.assertEqual(zebra["documents"], 1)
        self.assertEqual(zebra["chunks"], 1)
        self.assertEqual(zebra["weeks"], [10])
        for module in payload["modules"]:
            self.assertEqual(set(module), {"module", "documents", "chunks", "weeks"})

    def test_read_modules_reads_one_consistent_snapshot(self) -> None:
        def concurrent_write() -> None:
            writer = sqlite3.connect(str(self.db_path))
            try:
                cursor = writer.execute(
                    "INSERT INTO documents(path, mtime_ns, size, sha256, kind, module, week) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        str((self.base / "ml" / "week9" / "late.pdf").resolve()),
                        1,
                        1,
                        "late-sha",
                        "pdf",
                        "ml",
                        9,
                    ),
                )
                writer.execute(
                    "INSERT INTO chunks(doc_id, text, text_sha, locator, loc_start) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (cursor.lastrowid, "late chunk", "late-sha", "p.1", 1.0),
                )
                writer.commit()
            finally:
                writer.close()

        real_open = cli_search._read_only_connection

        def open_proxy(db_path: Path) -> Any:
            return _InterleavingConnection(
                real_open(db_path), "SELECT d.module", concurrent_write
            )

        with (
            mock.patch.object(cli_search, "_read_only_connection", open_proxy),
            mock.patch(
                "seekr.mcp_server._read_only_connection", open_proxy, create=True
            ),
        ):
            payload = read_modules(cfg=self.cfg)
        ml = payload["modules"][0]
        self.assertEqual(ml["module"], "ml")
        self.assertEqual(ml["documents"], 4)
        self.assertEqual(ml["chunks"], 12)
        self.assertEqual(ml["weeks"], [2, 4])

    def test_read_modules_on_empty_index(self) -> None:
        self.assertEqual(read_modules(cfg=self.empty_index_cfg()), {"modules": []})

    def test_read_modules_without_index_file(self) -> None:
        cfg = Config(
            roots=(self.base,),
            db_path=self.base / "absent.db",
            embed_model="fake",
        )
        self.assertEqual(read_modules(cfg=cfg), {"modules": []})


class McpSectionToolDispatchTests(unittest.TestCase):
    @staticmethod
    def _call(server: McpServer, arguments: dict[str, Any], *, name: str = "get_section"):
        return server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )

    def test_get_section_dispatch_returns_reader_payload(self) -> None:
        calls: list[tuple[Any, ...]] = []

        def fake_section(
            path: str,
            locator: str | None = None,
            chunk_index: int | None = None,
            context_chunks: int = 1,
        ) -> dict[str, Any]:
            calls.append((path, locator, chunk_index, context_chunks))
            return {"path": path, "chunks": [{"chunk_index": 0, "text": "alpha"}]}

        server = McpServer(get_section_fn=fake_section)
        resp = self._call(server, {"path": "/course/book.pdf", "locator": "p.4"})
        assert resp is not None
        self.assertFalse(resp["result"]["isError"], resp)
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload["path"], "/course/book.pdf")
        self.assertEqual(
            calls, [("/course/book.pdf", "p.4", None, 1)]
        )

    def test_get_section_context_chunks_clamped(self) -> None:
        calls: list[tuple[Any, ...]] = []

        def fake_section(
            path: str,
            locator: str | None = None,
            chunk_index: int | None = None,
            context_chunks: int = 1,
        ) -> dict[str, Any]:
            calls.append((path, locator, chunk_index, context_chunks))
            return {"path": path, "chunks": []}

        server = McpServer(get_section_fn=fake_section)
        for context, expected in ((None, 1), (0, 0), (2, 2), (99, 5), (-3, 0)):
            arguments: dict[str, Any] = {"path": "/doc", "chunk_index": 0}
            if context is not None:
                arguments["context_chunks"] = context
            resp = self._call(server, arguments)
            assert resp is not None
            self.assertFalse(resp["result"]["isError"], resp)
        self.assertEqual([call[3] for call in calls], [1, 0, 2, 5, 0])

    def test_get_section_argument_validation(self) -> None:
        server = McpServer(
            get_section_fn=lambda path, locator=None, chunk_index=None, context_chunks=1: {
                "chunks": []
            }
        )
        cases: list[tuple[dict[str, Any], str]] = [
            ({}, "path"),
            ({"path": ""}, "path"),
            ({"path": 42, "chunk_index": 0}, "path"),
            ({"path": "/d", "locator": "p.1", "chunk_index": 0}, "either"),
            ({"path": "/d", "chunk_index": "3"}, "chunk_index"),
            ({"path": "/d", "chunk_index": True}, "chunk_index"),
            ({"path": "/d", "chunk_index": -1}, "chunk_index"),
            ({"path": "/d", "chunk_index": 1.5}, "chunk_index"),
            ({"path": "/d", "locator": 7}, "locator"),
            ({"path": "/d", "chunk_index": 0, "context_chunks": "1"}, "context_chunks"),
            ({"path": "/d", "chunk_index": 0, "context_chunks": True}, "context_chunks"),
            ({"path": "/d", "chunk_index": 0, "context_chunks": 1.5}, "context_chunks"),
        ]
        for arguments, fragment in cases:
            resp = self._call(server, arguments)
            assert resp is not None
            self.assertTrue(resp["result"]["isError"], arguments)
            self.assertIn(fragment, resp["result"]["content"][0]["text"], arguments)

    def test_get_section_path_only_and_empty_locator_dispatch(self) -> None:
        calls: list[tuple[Any, ...]] = []

        def fake_section(
            path: str,
            locator: str | None = None,
            chunk_index: int | None = None,
            context_chunks: int = 1,
        ) -> dict[str, Any]:
            calls.append((path, locator, chunk_index, context_chunks))
            return {"path": path, "chunks": [{"chunk_index": 0, "text": "alpha"}]}

        server = McpServer(get_section_fn=fake_section)

        resp = self._call(server, {"path": "/notes/plain.txt"})
        assert resp is not None
        self.assertFalse(resp["result"]["isError"], resp)
        self.assertEqual(calls[-1], ("/notes/plain.txt", None, None, 1))

        resp = self._call(server, {"path": "/notes/plain.txt", "locator": ""})
        assert resp is not None
        self.assertFalse(resp["result"]["isError"], resp)
        self.assertEqual(calls[-1], ("/notes/plain.txt", "", None, 1))

    def test_get_section_description_is_accurate(self) -> None:
        server = McpServer()
        response = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert response is not None
        tools = {tool["name"]: tool for tool in response["result"]["tools"]}
        description = tools["get_section"]["description"]
        for term in ("path", "locator", "chunk_index", "context_chunks"):
            self.assertIn(term, description)
        for term in ("module", "week", "kind", "since", "rerank"):
            self.assertNotIn(term, description)

    def test_list_modules_description_references_real_filters(self) -> None:
        server = McpServer()
        response = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert response is not None
        tools = {tool["name"]: tool for tool in response["result"]["tools"]}
        description = tools["list_modules"]["description"]
        # get_section takes no module or week filters, so it must not be
        # advertised as a consumer of them.
        self.assertNotIn("get_section", description)
        self.assertIn("search", description)
        self.assertIn("similar", description)

    def test_get_section_reader_errors_are_isError(self) -> None:
        def boom(
            path: str,
            locator: str | None = None,
            chunk_index: int | None = None,
            context_chunks: int = 1,
        ) -> dict[str, Any]:
            raise LookupError("path is not indexed: /nope.md")

        server = McpServer(get_section_fn=boom)
        resp = self._call(server, {"path": "/nope.md", "chunk_index": 0})
        assert resp is not None
        self.assertTrue(resp["result"]["isError"])
        self.assertEqual(
            resp["result"]["content"][0]["text"], "path is not indexed: /nope.md"
        )

    def test_list_modules_dispatch(self) -> None:
        calls: list[bool] = []

        def fake_modules() -> dict[str, Any]:
            calls.append(True)
            return {
                "modules": [{"module": "ml", "documents": 1, "chunks": 2, "weeks": [4]}]
            }

        server = McpServer(list_modules_fn=fake_modules)
        resp = self._call(server, {}, name="list_modules")
        assert resp is not None
        self.assertFalse(resp["result"]["isError"], resp)
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(
            payload,
            {"modules": [{"module": "ml", "documents": 1, "chunks": 2, "weeks": [4]}]},
        )
        self.assertEqual(calls, [True])

    def test_unknown_tool_message_names_every_tool(self) -> None:
        server = McpServer()
        resp = self._call(server, {}, name="bogus")
        assert resp is not None
        self.assertTrue(resp["result"]["isError"])
        text = resp["result"]["content"][0]["text"]
        for name in ("search", "similar", "get_section", "list_modules"):
            self.assertIn(name, text)

    def test_tools_list_advertises_get_section_and_list_modules(self) -> None:
        server = McpServer()
        response = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert response is not None
        tools = {tool["name"]: tool for tool in response["result"]["tools"]}
        self.assertEqual(set(tools), {"search", "similar", "get_section", "list_modules"})
        section = tools["get_section"]["inputSchema"]
        self.assertEqual(section["required"], ["path"])
        props = section["properties"]
        self.assertEqual(set(props), {"path", "locator", "chunk_index", "context_chunks"})
        self.assertEqual(props["path"]["type"], "string")
        self.assertEqual(props["locator"]["type"], "string")
        self.assertEqual(props["chunk_index"]["type"], "integer")
        self.assertEqual(props["chunk_index"]["minimum"], 0)
        self.assertEqual(props["context_chunks"]["type"], "integer")
        self.assertEqual(props["context_chunks"]["minimum"], 0)
        self.assertEqual(props["context_chunks"]["maximum"], 5)
        self.assertEqual(props["context_chunks"]["default"], 1)
        modules_tool = tools["list_modules"]["inputSchema"]
        self.assertEqual(modules_tool["type"], "object")
        self.assertEqual(modules_tool["properties"], {})
        self.assertEqual(modules_tool.get("required", []), [])


class McpResourcesTests(unittest.TestCase):
    def test_initialize_advertises_resources_capability(self) -> None:
        server = McpServer()
        resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert resp is not None
        self.assertEqual(
            resp["result"]["capabilities"], {"tools": {}, "resources": {}}
        )

    def test_resources_list_advertises_modules_uri(self) -> None:
        server = McpServer()
        resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "resources/list"})
        assert resp is not None
        resources = resp["result"]["resources"]
        self.assertEqual(len(resources), 1)
        resource = resources[0]
        self.assertEqual(resource["uri"], "seekr://modules")
        self.assertEqual(resource["mimeType"], "application/json")
        self.assertTrue(resource["name"])
        self.assertTrue(resource["description"])

    def test_resources_read_modules_returns_payload(self) -> None:
        payload = {
            "modules": [{"module": "ml", "documents": 1, "chunks": 2, "weeks": [4]}]
        }
        server = McpServer(list_modules_fn=lambda: payload)
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "resources/read",
                "params": {"uri": "seekr://modules"},
            }
        )
        assert resp is not None
        contents = resp["result"]["contents"]
        self.assertEqual(len(contents), 1)
        self.assertEqual(contents[0]["uri"], "seekr://modules")
        self.assertEqual(contents[0]["mimeType"], "application/json")
        self.assertEqual(json.loads(contents[0]["text"]), payload)

    def test_resources_read_unknown_uri_is_error(self) -> None:
        server = McpServer()
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "resources/read",
                "params": {"uri": "seekr://nope"},
            }
        )
        assert resp is not None
        self.assertEqual(resp["error"]["code"], -32602)
        self.assertIn("seekr://nope", resp["error"]["message"])

    def test_resources_read_requires_string_uri(self) -> None:
        server = McpServer()
        for params in ({}, {"uri": 42}):
            resp = server.handle_message(
                {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": params}
            )
            assert resp is not None
            self.assertEqual(resp["error"]["code"], -32602)

    def test_resources_read_reader_error_is_jsonrpc_error(self) -> None:
        def boom() -> dict[str, Any]:
            raise ValueError("no index found at /missing/index.db")

        server = McpServer(list_modules_fn=boom)
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "resources/read",
                "params": {"uri": "seekr://modules"},
            }
        )
        assert resp is not None
        self.assertEqual(resp["error"]["code"], -32603)
        self.assertIn("no index found", resp["error"]["message"])
        # The server keeps serving after a failed resource read.
        ping = server.handle_message({"jsonrpc": "2.0", "id": 7, "method": "ping"})
        assert ping is not None
        self.assertEqual(ping["result"], {})


def _build_course_index(base: Path) -> tuple[Path, Path]:
    """Index a small course-shaped tree: two modules plus an unlabeled file."""
    root = base / "repo"
    (root / "ml" / "week4").mkdir(parents=True)
    (root / "ml" / "week2").mkdir(parents=True)
    (root / "stats" / "week1").mkdir(parents=True)
    trees = root / "ml" / "week4" / "trees.md"
    trees.write_text(
        "# Trees\n\n"
        + " ".join(f"treesword{i:03d}" for i in range(400))
        + "\n\n# Pruning\n\npruning notes about trees.\n",
        encoding="utf-8",
    )
    plain = root / "ml" / "week4" / "plain.txt"
    plain.write_text(
        " ".join(f"plainword{i:03d}" for i in range(700)) + "\n", encoding="utf-8"
    )
    (root / "ml" / "week2" / "intro.md").write_text(
        "# Intro\n\nintroductory zirconium notes.\n", encoding="utf-8"
    )
    (root / "stats" / "week1" / "basics.md").write_text(
        "# Basics\n\nbasic statistics notes.\n", encoding="utf-8"
    )
    (root / "readme.md").write_text(
        "# Readme\n\nunlabeled repository readme.\n", encoding="utf-8"
    )
    db_path = base / "index.db"
    cfg = Config(roots=(root,), db_path=db_path, embed_model="fake")
    store = Store(db_path, "fake", 8, vector_quant="int8")
    try:
        Indexer(store, FakeEmbedder(dim=8), cfg).sync([root])
    finally:
        store.close()
    return root, db_path


def _mcp_subprocess_env(base: Path, db_path: Path, root: Path) -> dict[str, str]:
    src = Path(__file__).resolve().parents[1] / "src"
    cfg_dir = base / "config" / "seekr"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.toml").write_text(
        "\n".join(
            [
                f'db_path = "{db_path.as_posix()}"',
                f'roots = ["{root.as_posix()}"]',
                'embed_model = "fake"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["XDG_CONFIG_HOME"] = str(base / "config")
    env["XDG_DATA_HOME"] = str(base / "data")
    env["XDG_RUNTIME_DIR"] = str(base / "runtime")
    env["SEEKR_CONFIG"] = str(cfg_dir / "config.toml")
    env["PYTHONPATH"] = os.pathsep.join([str(src), env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )
    return env


@unittest.skipUnless(
    _NEEDS_REAL_SUBPROCESS,
    "numpy, sqlite-vec, typer and FTS5 are required",
)
class SubprocessMcpSectionTests(unittest.TestCase):
    def test_seekr_mcp_subprocess_get_section_and_list_modules(self) -> None:
        with short_tempdir("seekr-mcp-sec-") as tmp:
            base = Path(tmp)
            root, db_path = _build_course_index(base)
            trees_path = str((root / "ml" / "week4" / "trees.md").resolve())
            payload = "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {
                                "name": "get_section",
                                "arguments": {"path": trees_path, "locator": "§Trees"},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 4,
                            "method": "tools/call",
                            "params": {
                                "name": "get_section",
                                "arguments": {
                                    "path": trees_path,
                                    "chunk_index": 2,
                                    "context_chunks": 0,
                                },
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 5,
                            "method": "tools/call",
                            "params": {
                                "name": "get_section",
                                "arguments": {
                                    "path": str(root / "not-indexed.md"),
                                    "chunk_index": 0,
                                },
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 6,
                            "method": "tools/call",
                            "params": {"name": "list_modules", "arguments": {}},
                        }
                    ),
                ]
            ) + "\n"
            proc = subprocess.run(
                [sys.executable, "-m", "seekr.cli", "mcp"],
                input=payload,
                env=_mcp_subprocess_env(base, db_path, root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=20.0,
            )

        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr.strip(), "")
        responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in responses], [1, 2, 3, 4, 5, 6])

        tools = responses[1]["result"]["tools"]
        self.assertEqual(
            [t["name"] for t in tools], ["search", "similar", "get_section", "list_modules"]
        )

        section_resp = responses[2]["result"]
        self.assertFalse(section_resp["isError"], section_resp)
        body = json.loads(section_resp["content"][0]["text"])
        self.assertEqual(body["path"], trees_path)
        self.assertEqual(body["kind"], "markdown")
        self.assertEqual(body["module"], "ml")
        self.assertEqual(body["week"], 4)
        self.assertEqual(body["total_chunks"], 3)
        self.assertEqual([c["chunk_index"] for c in body["chunks"]], [0, 1, 2])
        self.assertEqual(
            [c["locator"] for c in body["chunks"]], ["§Trees", "§Trees", "§Pruning"]
        )
        self.assertIn("treesword000", body["chunks"][0]["text"])
        self.assertIn("pruning notes", body["chunks"][2]["text"])

        chunk_resp = responses[3]["result"]
        self.assertFalse(chunk_resp["isError"], chunk_resp)
        body = json.loads(chunk_resp["content"][0]["text"])
        self.assertEqual([c["chunk_index"] for c in body["chunks"]], [2])
        self.assertEqual(body["chunks"][0]["locator"], "§Pruning")

        missing_resp = responses[4]["result"]
        self.assertTrue(missing_resp["isError"])
        self.assertIn("is not indexed", missing_resp["content"][0]["text"])

        modules_resp = responses[5]["result"]
        self.assertFalse(modules_resp["isError"], modules_resp)
        modules = json.loads(modules_resp["content"][0]["text"])["modules"]
        self.assertEqual([m["module"] for m in modules], ["ml", "stats"])
        ml = modules[0]
        self.assertEqual(ml["documents"], 3)
        self.assertEqual(ml["chunks"], 7)
        self.assertEqual(ml["weeks"], [2, 4])
        stats = modules[1]
        self.assertEqual(stats["documents"], 1)
        self.assertEqual(stats["chunks"], 1)
        self.assertEqual(stats["weeks"], [1])

    def test_seekr_mcp_subprocess_resources_and_clean_stdout(self) -> None:
        with short_tempdir("seekr-mcp-res-") as tmp:
            base = Path(tmp)
            root, db_path = _build_course_index(base)
            payload = "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "resources/list"}),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "resources/read",
                            "params": {"uri": "seekr://modules"},
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 4,
                            "method": "resources/read",
                            "params": {"uri": "seekr://bogus"},
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 5,
                            "method": "tools/call",
                            "params": {"name": "list_modules", "arguments": {}},
                        }
                    ),
                ]
            ) + "\n"
            proc = subprocess.run(
                [sys.executable, "-m", "seekr.cli", "mcp"],
                input=payload,
                env=_mcp_subprocess_env(base, db_path, root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=20.0,
            )

        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr.strip(), "")
        responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in responses], [1, 2, 3, 4, 5])

        resources = responses[1]["result"]["resources"]
        self.assertEqual([r["uri"] for r in resources], ["seekr://modules"])

        contents = responses[2]["result"]["contents"]
        self.assertEqual(len(contents), 1)
        self.assertEqual(contents[0]["uri"], "seekr://modules")
        resource_payload = json.loads(contents[0]["text"])

        self.assertEqual(responses[3]["error"]["code"], -32602)

        modules_resp = responses[4]["result"]
        self.assertFalse(modules_resp["isError"], modules_resp)
        tool_payload = json.loads(modules_resp["content"][0]["text"])
        self.assertEqual(resource_payload, tool_payload)
        self.assertEqual(
            [m["module"] for m in tool_payload["modules"]], ["ml", "stats"]
        )

    def test_seekr_mcp_subprocess_search_to_section_handoff(self) -> None:
        with short_tempdir("seekr-mcp-hand-") as tmp:
            base = Path(tmp)
            root, db_path = _build_course_index(base)
            plain_path = str((root / "ml" / "week4" / "plain.txt").resolve())
            trees_path = str((root / "ml" / "week4" / "trees.md").resolve())
            env = _mcp_subprocess_env(base, db_path, root)

            search_payload = "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                    json.dumps(
                        {"jsonrpc": "2.0", "method": "notifications/initialized"}
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {
                                "name": "search",
                                "arguments": {
                                    "query": "plainword100",
                                    "mode": "keyword",
                                    "kind": "text",
                                    "per_file": 1,
                                },
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {
                                "name": "search",
                                "arguments": {
                                    "query": "treesword010",
                                    "mode": "keyword",
                                    "kind": "markdown",
                                    "per_file": 1,
                                },
                            },
                        }
                    ),
                ]
            ) + "\n"
            search_proc = subprocess.run(
                [sys.executable, "-m", "seekr.cli", "mcp"],
                input=search_payload,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=20.0,
            )
            self.assertEqual(search_proc.returncode, 0, search_proc.stderr)
            self.assertEqual(search_proc.stderr.strip(), "")
            search_responses = [
                json.loads(line)
                for line in search_proc.stdout.splitlines()
                if line.strip()
            ]
            self.assertEqual([r["id"] for r in search_responses], [1, 2, 3])
            text_hits = json.loads(search_responses[1]["result"]["content"][0]["text"])
            md_hits = json.loads(search_responses[2]["result"]["content"][0]["text"])
            self.assertEqual(len(text_hits), 1)
            self.assertEqual(len(md_hits), 1)
            text_hit = text_hits[0]
            md_hit = md_hits[0]
            # Plain text hands off an empty locator, markdown a heading locator.
            self.assertEqual(text_hit["path"], plain_path)
            self.assertEqual(text_hit["locator"], "")
            self.assertEqual(md_hit["path"], trees_path)
            self.assertEqual(md_hit["locator"], "§Trees")

            section_payload = "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                    json.dumps(
                        {"jsonrpc": "2.0", "method": "notifications/initialized"}
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {
                                "name": "get_section",
                                "arguments": {
                                    "path": text_hit["path"],
                                    "locator": text_hit["locator"],
                                },
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {
                                "name": "get_section",
                                "arguments": {"path": md_hit["path"]},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 4,
                            "method": "tools/call",
                            "params": {
                                "name": "get_section",
                                "arguments": {
                                    "path": md_hit["path"],
                                    "locator": md_hit["locator"],
                                },
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 5,
                            "method": "tools/call",
                            "params": {
                                "name": "get_section",
                                "arguments": {
                                    "path": text_hit["path"],
                                    "chunk_index": 2,
                                    "context_chunks": 0,
                                },
                            },
                        }
                    ),
                ]
            ) + "\n"
            section_proc = subprocess.run(
                [sys.executable, "-m", "seekr.cli", "mcp"],
                input=section_payload,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=20.0,
            )

        self.assertEqual(section_proc.returncode, 0, section_proc.stderr)
        self.assertEqual(section_proc.stderr.strip(), "")
        responses = [
            json.loads(line) for line in section_proc.stdout.splitlines() if line.strip()
        ]
        self.assertEqual([r["id"] for r in responses], [1, 2, 3, 4, 5])

        plain_resp = responses[1]["result"]
        self.assertFalse(plain_resp["isError"], plain_resp)
        body = json.loads(plain_resp["content"][0]["text"])
        self.assertEqual(body["path"], plain_path)
        self.assertEqual(body["kind"], "text")
        self.assertEqual(body["total_chunks"], 3)
        self.assertEqual([c["chunk_index"] for c in body["chunks"]], [0, 1, 2])
        self.assertIn("plainword000", body["chunks"][0]["text"])

        start_resp = responses[2]["result"]
        self.assertFalse(start_resp["isError"], start_resp)
        body = json.loads(start_resp["content"][0]["text"])
        self.assertEqual([c["chunk_index"] for c in body["chunks"]], [0, 1])

        trees_resp = responses[3]["result"]
        self.assertFalse(trees_resp["isError"], trees_resp)
        body = json.loads(trees_resp["content"][0]["text"])
        self.assertEqual([c["chunk_index"] for c in body["chunks"]], [0, 1, 2])
        self.assertEqual([c["locator"] for c in body["chunks"]][:2], ["§Trees", "§Trees"])

        tail_resp = responses[4]["result"]
        self.assertFalse(tail_resp["isError"], tail_resp)
        body = json.loads(tail_resp["content"][0]["text"])
        self.assertEqual([c["chunk_index"] for c in body["chunks"]], [2])
        self.assertIn("plainword600", body["chunks"][0]["text"])

    def test_seekr_mcp_subprocess_list_modules_on_empty_index(self) -> None:
        with short_tempdir("seekr-mcp-empty-") as tmp:
            base = Path(tmp)
            db_path = base / "index.db"
            store = Store(db_path, "fake", 8, vector_quant="int8")
            store.close()
            root = base / "repo"
            root.mkdir()
            payload = "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                    json.dumps(
                        {"jsonrpc": "2.0", "method": "notifications/initialized"}
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {"name": "list_modules", "arguments": {}},
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {
                                "name": "get_section",
                                "arguments": {"path": str(root / "nothing.md")},
                            },
                        }
                    ),
                ]
            ) + "\n"
            proc = subprocess.run(
                [sys.executable, "-m", "seekr.cli", "mcp"],
                input=payload,
                env=_mcp_subprocess_env(base, db_path, root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=20.0,
            )

        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr.strip(), "")
        responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in responses], [1, 2, 3])

        modules_resp = responses[1]["result"]
        self.assertFalse(modules_resp["isError"], modules_resp)
        self.assertEqual(
            json.loads(modules_resp["content"][0]["text"]), {"modules": []}
        )

        section_resp = responses[2]["result"]
        self.assertTrue(section_resp["isError"])
        self.assertIn("is not indexed", section_resp["content"][0]["text"])

    def test_seekr_mcp_subprocess_verbose_logging_stays_off_stdout(self) -> None:
        with short_tempdir("seekr-mcp-verbose-") as tmp:
            base = Path(tmp)
            root, db_path = _build_course_index(base)
            payload = "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                    json.dumps(
                        {"jsonrpc": "2.0", "method": "notifications/initialized"}
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {"name": "list_modules", "arguments": {}},
                        }
                    ),
                    json.dumps({"jsonrpc": "2.0", "id": 3, "method": "resources/list"}),
                ]
            ) + "\n"
            proc = subprocess.run(
                [sys.executable, "-m", "seekr.cli", "-v", "mcp"],
                input=payload,
                env=_mcp_subprocess_env(base, db_path, root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=20.0,
            )

        self.assertEqual(proc.returncode, 0, proc.stderr)
        # Verbose diagnostics are real, but they live only on stderr.
        self.assertIn("mcp.initialize", proc.stderr)
        self.assertIn("mcp.tool_ok", proc.stderr)
        responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in responses], [1, 2, 3])
        modules_resp = responses[1]["result"]
        self.assertFalse(modules_resp["isError"], modules_resp)
        modules = json.loads(modules_resp["content"][0]["text"])["modules"]
        self.assertEqual([m["module"] for m in modules], ["ml", "stats"])
        resources = responses[2]["result"]["resources"]
        self.assertEqual([r["uri"] for r in resources], ["seekr://modules"])
