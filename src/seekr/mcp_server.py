"""Stdio Model Context Protocol (MCP) JSON-RPC 2.0 server for seekr."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import sqlite3
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, TextIO

from . import __version__, pathnorm
from .course import MATERIAL_TYPES
from .filters import VALID_KINDS, normalize_material_type
from .logging_config import log_event
from .spread import SPREAD_CANDIDATES, compute_spread, spread_to_dict

if TYPE_CHECKING:
    from .config import Config
    from .models import Hit

__all__ = ["McpServer", "read_modules", "read_section"]

_LOGGER = logging.getLogger(__name__)
_DEFAULT_PROTOCOL_VERSION = "2024-11-05"
_KIND_ENUM = sorted(VALID_KINDS)
_MATERIAL_ENUM = list(MATERIAL_TYPES)
_MODULES_URI = "seekr://modules"
_SECTION_CONTEXT_DEFAULT = 1
_SECTION_CONTEXT_MAX = 5
# Course module/week columns exist in the documents table from schema version 3.
_MIN_SCHEMA_VERSION = 3
_LOCATOR_HINT_LIMIT = 30

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "search",
        "description": (
            "Search locally indexed files (code, Markdown notes, PDFs, Word "
            "documents, PowerPoint slides, Jupyter notebooks, text and "
            "transcripts) using hybrid keyword and vector retrieval."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text."},
                "k": {"type": "integer", "minimum": 1, "default": 10},
                "mode": {
                    "type": "string",
                    "enum": ["keyword", "vector", "hybrid"],
                    "default": "hybrid",
                },
                "per_file": {"type": "integer", "minimum": 1, "default": 2},
                "rerank": {"type": "boolean", "default": False},
                "path": {"type": "string", "description": "Optional path prefix filter."},
                "kind": {
                    "type": "string",
                    "enum": _KIND_ENUM,
                    "description": "Optional document kind filter.",
                },
                "since": {
                    "type": "string",
                    "description": "Optional recency filter (e.g. '7d', '12h', '2026-01-15').",
                },
                "module": {
                    "type": "string",
                    "description": "Optional module name or unique prefix filter.",
                },
                "week": {
                    "type": "string",
                    "description": "Optional week number ('4') or inclusive range ('3-5').",
                },
                "material": {
                    "type": "string",
                    "enum": _MATERIAL_ENUM,
                    "description": (
                        "Optional material type filter: lecture, notes, past "
                        "paper, coursework or lab."
                    ),
                },
                "explain": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include per-retriever rank and score breakdown.",
                },
                "spread": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include module/week course spread summary.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "similar",
        "description": (
            "Find indexed files semantically related to an indexed or on-disk file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to file to match against."},
                "k": {"type": "integer", "minimum": 1, "default": 10},
                "per_file": {"type": "integer", "minimum": 1, "default": 1},
                "path_prefix": {
                    "type": "string",
                    "description": "Optional path prefix filter.",
                },
                "kind": {
                    "type": "string",
                    "enum": _KIND_ENUM,
                },
                "since": {
                    "type": "string",
                    "description": "Optional recency filter (e.g. '7d', '12h', '2026-01-15').",
                },
                "module": {
                    "type": "string",
                    "description": "Optional module name or unique prefix filter.",
                },
                "week": {
                    "type": "string",
                    "description": "Optional week number ('4') or inclusive range ('3-5').",
                },
                "material": {
                    "type": "string",
                    "enum": _MATERIAL_ENUM,
                    "description": (
                        "Optional material type filter: lecture, notes, past "
                        "paper, coursework or lab."
                    ),
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "get_section",
        "description": (
            "Fetch the full stored text of a chunk or section of an indexed "
            "document without re-reading or re-embedding the file. Pass the "
            "document path and either a locator as reported by search (e.g. "
            "'p.4', 'slide 3', '§Intro', or '' for plain text), a 0-based "
            "chunk_index, or neither to read from the start of the document. "
            "context_chunks adds neighbouring chunks around the match."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path of the indexed document, as reported by search.",
                },
                "locator": {
                    "type": "string",
                    "description": (
                        "Exact chunk locator or a prefix ending at a section "
                        "boundary, e.g. 'p.4' (matches 'p.4', not 'p.40'), "
                        "'slide 3', or '§Intro' (also matches '§Intro > §Sub'); "
                        "'' matches plain-text chunks without headings."
                    ),
                },
                "chunk_index": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "0-based position of the chunk within the document.",
                },
                "context_chunks": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 5,
                    "default": 1,
                    "description": (
                        "Neighbouring chunks to include before and after the "
                        "matched section (clamped to 0-5)."
                    ),
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "list_modules",
        "description": (
            "List the course modules present in the index with their document "
            "counts, chunk counts and sorted weeks. Use the module and week "
            "values to filter search and similar calls."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
]

_RESOURCES: list[dict[str, Any]] = [
    {
        "uri": _MODULES_URI,
        "name": "Indexed course modules",
        "mimeType": "application/json",
        "description": (
            "Modules present in the index with document counts, chunk counts "
            "and sorted weeks; the same payload as the list_modules tool."
        ),
    }
]


def _default_search(*args: Any, **kwargs: Any) -> list[Hit]:
    from .cli_search import get_hits

    return get_hits(*args, **kwargs)


def _default_similar(*args: Any, **kwargs: Any) -> list[Hit]:
    from .cli_search import get_similar_hits

    return get_similar_hits(*args, **kwargs)


def _hits_with_roots(query: Callable[[], list[Hit]]) -> tuple[list[Hit], Sequence[Path]]:
    """Run one query; return its hits with the resolved roots it ran under.

    Material labels are inferred relative to those roots.  They come from the
    query itself, never from a second look at the config, so a hit is always
    labelled under the roots that selected it.
    """
    from .cli_search import reset_query_roots, take_query_roots

    reset_query_roots()
    hits = query()
    return hits, take_query_roots()


def _optional_index(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _optional_context(value: object) -> int:
    if value is None:
        return _SECTION_CONTEXT_DEFAULT
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("context_chunks must be an integer")
    return max(0, min(_SECTION_CONTEXT_MAX, value))


@contextmanager
def _read_transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """Pin every SELECT on *conn* to one consistent SQLite snapshot."""
    conn.execute("BEGIN")
    try:
        yield
    finally:
        conn.execute("ROLLBACK")


def _index_schema_version(conn: sqlite3.Connection) -> int:
    """Validate the index metadata and return its schema version."""
    from .store import validate_schema_version

    try:
        rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    except sqlite3.OperationalError as exc:
        raise ValueError(
            f"index database is missing its metadata table: {exc}; "
            "run `seekr reindex` to rebuild it"
        ) from exc
    version = validate_schema_version(rows)
    if version < _MIN_SCHEMA_VERSION:
        raise ValueError(
            f"index database uses schema version {version}, which predates course "
            "module and week labels; run `seekr index` to upgrade it"
        )
    return version


_DOCUMENT_SQL = "SELECT id, path, kind, module, week FROM documents"


def _document_row(
    conn: sqlite3.Connection, candidates: list[str]
) -> tuple[Any, ...] | None:
    if not candidates:
        return None
    placeholders = ", ".join("?" for _ in candidates)
    return conn.execute(
        f"{_DOCUMENT_SQL} WHERE path IN ({placeholders})", candidates
    ).fetchone()


def _document_tuple(row: tuple[Any, ...]) -> tuple[int, str, str, str | None, int | None]:
    return (
        int(row[0]),
        str(row[1]),
        str(row[2]),
        str(row[3]) if row[3] is not None else None,
        int(row[4]) if row[4] is not None else None,
    )


def _expand_current_home(raw: str) -> str:
    """Expand a leading ``~`` for the current user from env vars without account lookups."""
    if raw == "~" or raw.startswith(("~/", "~\\")):
        home = os.environ.get("HOME") or os.environ.get("USERPROFILE")
        if home:
            return home.rstrip("/\\") + raw[1:]
    return raw


def _find_document(
    conn: sqlite3.Connection, path: str
) -> tuple[int, str, str, str | None, int | None] | None:
    """Return ``(doc_id, path, kind, module, week)`` for an indexed *path*.

    The database is checked first with the caller's exact string, so a path
    taken from a search hit resolves without touching the filesystem.  Misses
    fall back to purely lexical variants (env-only home expansion, cwd-anchored
    normpath, NFC normalisation); neither the filesystem nor account directories
    are probed, so an untrusted path cannot trigger disk, directory, or SMB
    access.  Letter case is folded only on platforms whose filesystem ignores
    it, mirroring the store's path rules.
    """
    raw = str(path)
    row = _document_row(conn, [raw])
    if row is not None:
        return _document_tuple(row)

    expanded = _expand_current_home(raw)
    absolute = os.path.abspath(expanded)
    raw_candidates = [expanded, absolute]
    if (
        not os.path.isabs(expanded)
        and not os.path.splitdrive(expanded)[0]
        and not expanded.startswith(("/", "\\"))
    ):
        try:
            real_cwd = os.path.realpath(os.getcwd())
        except OSError:
            real_cwd = None
        if real_cwd:
            raw_candidates.append(os.path.normpath(os.path.join(real_cwd, expanded)))
    variants: list[str] = []
    for value in raw_candidates:
        for candidate in (value, pathnorm.normalize_unicode(value)):
            if candidate != raw and candidate not in variants:
                variants.append(candidate)
    row = _document_row(conn, variants)
    if row is not None:
        return _document_tuple(row)

    if pathnorm.case_insensitive():
        folded_candidates: list[str] = []
        for value in raw_candidates[1:]:
            normalised = pathnorm.normalize_unicode(value)
            if normalised not in folded_candidates:
                folded_candidates.append(normalised)
        placeholders = ", ".join("lower(?)" for _ in folded_candidates)
        row = conn.execute(
            f"{_DOCUMENT_SQL} WHERE lower(path) IN ({placeholders})",
            folded_candidates,
        ).fetchone()
        if row is not None:
            return _document_tuple(row)
    return None


def _raise_not_indexed(path: str) -> NoReturn:
    raise LookupError(
        f"path is not indexed: {path}; run `seekr index` or pass an "
        "indexed path from the `search` tool"
    )


def _locator_prefix_match(locator: str, value: str) -> bool:
    """Match *value* against *locator* as an exact or boundary-bounded prefix.

    'p.4' matches 'p.4' but not 'p.40'; '§Intro' matches '§Intro' and the
    nested '§Intro > §Basics' but not '§Introduction'.
    """
    if not locator.startswith(value):
        return False
    if len(locator) == len(value):
        return True
    return not (value[-1].isalnum() and locator[len(value)].isalnum())


def _match_indices(locators: list[str], value: str) -> list[int]:
    if not value:
        # Plain text without headings stores an empty locator; an empty query
        # matches exactly those chunks rather than every chunk.
        return [index for index, locator in enumerate(locators) if not locator]
    matched = [
        index
        for index, locator in enumerate(locators)
        if _locator_prefix_match(locator, value)
    ]
    if matched:
        return matched
    folded = value.casefold()
    return [
        index
        for index, locator in enumerate(locators)
        if _locator_prefix_match(locator.casefold(), folded)
    ]


def _available_locators(locators: list[str]) -> str:
    unique: list[str] = []
    for locator in locators:
        if locator not in unique:
            unique.append(locator)
    if not unique:
        return "none"
    shown = ", ".join(unique[:_LOCATOR_HINT_LIMIT])
    hidden = len(unique) - _LOCATOR_HINT_LIMIT
    if hidden > 0:
        shown += f", ... and {hidden} more"
    return shown


def read_section(
    path: str,
    locator: str | None = None,
    chunk_index: int | None = None,
    context_chunks: int = _SECTION_CONTEXT_DEFAULT,
    *,
    cfg: Config | None = None,
) -> dict[str, Any]:
    """Return the stored chunks of one section of an indexed document.

    The section's rows are read straight from the index database: no embedding
    model is loaded and no network call is made.  ``locator`` matches chunks
    whose locator equals it or extends it at a section boundary (an empty
    locator matches the empty locators of plain text); a ``chunk_index``
    selects one chunk by its 0-based position in the document.  With neither
    given the read anchors at the first chunk.  Matched chunks are returned
    together with up to ``context_chunks`` neighbours on each side.
    """
    from .cli_search import _read_only_connection
    from .config import load_config
    from .lifecycle import lifecycle_lock

    if locator is not None and chunk_index is not None:
        raise ValueError("pass either 'locator' or 'chunk_index', not both")
    if isinstance(chunk_index, bool) or (
        chunk_index is not None and chunk_index < 0
    ):
        raise ValueError("chunk_index must be a non-negative integer")
    if locator is not None:
        locator = locator.strip()
    context = max(0, min(_SECTION_CONTEXT_MAX, int(context_chunks)))

    selected_cfg = cfg if cfg is not None else load_config()
    db_path = Path(selected_cfg.db_path)
    if not db_path.exists():
        raise LookupError(f"no index found at {db_path}; run `seekr index` to build one")
    with lifecycle_lock(db_path, shared=True):
        conn = _read_only_connection(db_path)
        try:
            with _read_transaction(conn):
                _index_schema_version(conn)
                document = _find_document(conn, str(path))
                if document is None:
                    _raise_not_indexed(str(path))
                doc_id, doc_path, kind, module, week = document
                rows = conn.execute(
                    "SELECT locator, text FROM chunks WHERE doc_id = ? ORDER BY id",
                    (doc_id,),
                ).fetchall()
        finally:
            conn.close()

    chunks = [(str(row[0]), str(row[1])) for row in rows]
    total = len(chunks)
    if locator is not None:
        matched = _match_indices([item[0] for item in chunks], locator)
        if not matched:
            raise LookupError(
                f"no chunk with locator {locator!r} in {doc_path}; "
                f"available locators: {_available_locators([item[0] for item in chunks])}"
            )
    else:
        index = chunk_index if chunk_index is not None else 0
        if index >= total:
            valid = f"valid range 0-{total - 1}" if total else "no chunks"
            raise LookupError(
                f"chunk_index {index} is out of range: {doc_path} "
                f"has {total} chunks ({valid})"
            )
        matched = [index]

    selected = sorted(
        {
            index
            for anchor in matched
            for index in range(
                max(0, anchor - context), min(total, anchor + context + 1)
            )
        }
    )
    return {
        "path": doc_path,
        "kind": kind,
        "module": module,
        "week": week,
        "total_chunks": total,
        "chunks": [
            {
                "path": doc_path,
                "locator": chunks[index][0],
                "module": module,
                "week": week,
                "kind": kind,
                "text": chunks[index][1],
                "chunk_index": index,
            }
            for index in selected
        ],
    }


def read_modules(*, cfg: Config | None = None) -> dict[str, Any]:
    """Return sorted modules with document counts, chunk counts and weeks.

    Reads the index database directly (no embedding model, no network).  An
    empty or missing index yields an empty module list, not an error.
    """
    from .cli_search import _read_only_connection
    from .config import load_config
    from .lifecycle import lifecycle_lock

    selected_cfg = cfg if cfg is not None else load_config()
    db_path = Path(selected_cfg.db_path)
    if not db_path.exists():
        return {"modules": []}
    with lifecycle_lock(db_path, shared=True):
        conn = _read_only_connection(db_path)
        try:
            with _read_transaction(conn):
                _index_schema_version(conn)
                doc_rows = conn.execute(
                    "SELECT module, week, COUNT(*) FROM documents "
                    "WHERE module IS NOT NULL GROUP BY module, week"
                ).fetchall()
                chunk_rows = conn.execute(
                    "SELECT d.module, COUNT(c.id) FROM documents AS d "
                    "LEFT JOIN chunks AS c ON c.doc_id = d.id "
                    "WHERE d.module IS NOT NULL GROUP BY d.module"
                ).fetchall()
        finally:
            conn.close()

    weeks: dict[str, set[int]] = {}
    documents: dict[str, int] = {}
    for module, week, count in doc_rows:
        name = str(module)
        documents[name] = documents.get(name, 0) + int(count)
        if week is not None:
            weeks.setdefault(name, set()).add(int(week))
    chunks: dict[str, int] = {str(module): int(count) for module, count in chunk_rows}
    modules = [
        {
            "module": name,
            "documents": count,
            "chunks": chunks.get(name, 0),
            "weeks": sorted(weeks.get(name, ())),
        }
        for name, count in documents.items()
    ]
    modules.sort(key=lambda item: (item["module"].casefold(), item["module"]))
    return {"modules": modules}


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _optional_str(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or null")
    return value


def _optional_bool(value: object, name: str, *, default: bool = False) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value


def _optional_positive_int(value: object, name: str, *, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _hit_to_dict(hit: Any, roots: Sequence[Path] = ()) -> dict[str, Any]:
    """Serialise ``hit``; its material is read under the resolved ``roots``."""
    if dataclasses.is_dataclass(hit):
        data = dataclasses.asdict(hit)
    elif isinstance(hit, Mapping):
        data = dict(hit)
    else:
        raise TypeError(f"unsupported hit type {type(hit).__name__}")
    if data.get("explain") is None:
        data.pop("explain", None)
    raw_highlights = data.get("highlights") or ()
    data["highlights"] = [[int(a), int(b)] for a, b in raw_highlights]
    raw_path = data.get("path")
    if isinstance(raw_path, str) and raw_path:
        from .cli_search import infer_hit_material_type

        material = infer_hit_material_type(raw_path, roots)
        if material is not None:
            data["material_type"] = material
    return data


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


class McpServer:
    """Newline-delimited JSON-RPC 2.0 MCP server reading stdin and writing stdout."""

    def __init__(
        self,
        *,
        search_fn: Callable[..., list[Hit]] | None = None,
        similar_fn: Callable[..., list[Hit]] | None = None,
        get_section_fn: Callable[..., dict[str, Any]] | None = None,
        list_modules_fn: Callable[[], dict[str, Any]] | None = None,
        version: str = __version__,
    ) -> None:
        self._search_fn = search_fn if search_fn is not None else _default_search
        self._similar_fn = similar_fn if similar_fn is not None else _default_similar
        self._get_section_fn = (
            get_section_fn if get_section_fn is not None else read_section
        )
        self._list_modules_fn = (
            list_modules_fn if list_modules_fn is not None else read_modules
        )
        self._version = version

    def handle_message(self, request: Mapping[str, Any]) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC message and return the response object or None."""
        has_id = "id" in request
        req_id = request.get("id")
        method = request.get("method")
        if not isinstance(method, str) or not method:
            if has_id:
                return _jsonrpc_error(req_id, -32600, "invalid request: missing method")
            return None

        params_raw = request.get("params")
        if params_raw is None:
            params: Mapping[str, Any] = {}
        elif isinstance(params_raw, Mapping):
            params = params_raw
        else:
            if has_id:
                return _jsonrpc_error(req_id, -32602, "params must be a JSON object")
            return None

        if not has_id:
            log_event(_LOGGER, logging.DEBUG, "mcp.notification", method=method)
            return None

        if method == "initialize":
            protocol_version = str(
                params.get("protocolVersion") or _DEFAULT_PROTOCOL_VERSION
            )
            log_event(
                _LOGGER,
                logging.INFO,
                "mcp.initialize",
                protocol_version=protocol_version,
            )
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": protocol_version,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": "seekr", "version": self._version},
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": _TOOLS})

        if method == "resources/list":
            return _jsonrpc_result(req_id, {"resources": _RESOURCES})

        if method == "resources/read":
            return self._handle_resource_read(req_id, params)

        if method == "tools/call":
            return _jsonrpc_result(req_id, self._handle_tool_call(params))

        return _jsonrpc_error(req_id, -32601, f"method not found: {method!r}")

    def _handle_resource_read(
        self, req_id: Any, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            return _jsonrpc_error(
                req_id, -32602, "resources/read requires a 'uri' string"
            )
        if uri != _MODULES_URI:
            return _jsonrpc_error(
                req_id,
                -32602,
                f"unknown resource uri: {uri!r}; expected {_MODULES_URI!r}",
            )
        try:
            payload = self._list_modules_fn()
        except (
            ValueError,
            TypeError,
            LookupError,
            OSError,
            RuntimeError,
            sqlite3.Error,
        ) as exc:
            log_event(
                _LOGGER,
                logging.INFO,
                "mcp.resource_error",
                uri=uri,
                error=str(exc),
            )
            return _jsonrpc_error(req_id, -32603, str(exc))
        log_event(_LOGGER, logging.DEBUG, "mcp.resource_read", uri=uri)
        return _jsonrpc_result(
            req_id,
            {
                "contents": [
                    {
                        "uri": _MODULES_URI,
                        "mimeType": "application/json",
                        "text": json.dumps(payload, ensure_ascii=False, indent=2),
                    }
                ]
            },
        )

    def _handle_tool_call(self, params: Mapping[str, Any]) -> dict[str, Any]:
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return {
                "content": [{"type": "text", "text": "tool name must be a non-empty string"}],
                "isError": True,
            }
        raw_args = params.get("arguments")
        if raw_args is None:
            arguments: Mapping[str, Any] = {}
        elif isinstance(raw_args, Mapping):
            arguments = raw_args
        else:
            return {
                "content": [{"type": "text", "text": "tool arguments must be a JSON object"}],
                "isError": True,
            }

        try:
            payload, hit_count = self._dispatch_tool_payload(tool_name, arguments)
            text = json.dumps(payload, ensure_ascii=False, indent=2)
        except (
            ValueError,
            TypeError,
            LookupError,
            OSError,
            RuntimeError,
            ImportError,
            sqlite3.Error,
        ) as exc:
            log_event(
                _LOGGER,
                logging.INFO,
                "mcp.tool_error",
                tool=tool_name,
                error=str(exc),
            )
            return {
                "content": [{"type": "text", "text": str(exc)}],
                "isError": True,
            }

        log_event(
            _LOGGER,
            logging.DEBUG,
            "mcp.tool_ok",
            tool=tool_name,
            hits=hit_count,
        )
        return {
            "content": [{"type": "text", "text": text}],
            "isError": False,
        }

    def _dispatch_tool_payload(
        self, tool_name: str, arguments: Mapping[str, Any]
    ) -> tuple[Any, int]:
        if tool_name == "search":
            return self._dispatch_search(arguments)
        if tool_name == "similar":
            hits, roots = _hits_with_roots(lambda: self._dispatch_similar(arguments))
            return [_hit_to_dict(hit, roots) for hit in hits], len(hits)
        if tool_name == "get_section":
            return self._dispatch_get_section(arguments)
        if tool_name == "list_modules":
            return self._dispatch_list_modules(arguments)
        raise LookupError(
            f"unknown tool: {tool_name!r}; expected 'search', 'similar', "
            "'get_section' or 'list_modules'"
        )

    def _dispatch_get_section(
        self, arguments: Mapping[str, Any]
    ) -> tuple[dict[str, Any], int]:
        if "path" not in arguments:
            raise ValueError("get_section requires a 'path' string")
        path = _require_str(arguments.get("path"), "path")
        if not path.strip():
            raise ValueError("path must be a non-empty string")
        locator = _optional_str(arguments.get("locator"), "locator")
        chunk_index = _optional_index(arguments.get("chunk_index"), "chunk_index")
        context = _optional_context(arguments.get("context_chunks"))
        if locator is not None and chunk_index is not None:
            raise ValueError("pass either 'locator' or 'chunk_index', not both")
        payload = self._get_section_fn(path, locator, chunk_index, context)
        return payload, len(payload.get("chunks", ()))

    def _dispatch_list_modules(
        self, arguments: Mapping[str, Any]
    ) -> tuple[dict[str, Any], int]:
        del arguments  # the tool takes no arguments
        payload = self._list_modules_fn()
        return payload, len(payload.get("modules", ()))

    def _dispatch_search(self, arguments: Mapping[str, Any]) -> tuple[Any, int]:
        if "query" not in arguments:
            raise ValueError("search requires a 'query' string")
        query = _require_str(arguments.get("query"), "query")
        k = _optional_positive_int(arguments.get("k"), "k", default=10)
        mode = _optional_str(arguments.get("mode"), "mode") or "hybrid"
        per_file = _optional_positive_int(
            arguments.get("per_file"), "per_file", default=2
        )
        rerank = _optional_bool(arguments.get("rerank"), "rerank", default=False)
        path_prefix = _optional_str(arguments.get("path"), "path")
        kind = _optional_str(arguments.get("kind"), "kind")
        since = _optional_str(arguments.get("since"), "since")
        module = _optional_str(arguments.get("module"), "module")
        week = _optional_str(arguments.get("week"), "week")
        material = normalize_material_type(
            _optional_str(arguments.get("material"), "material")
        )
        explain = _optional_bool(arguments.get("explain"), "explain", default=False)
        spread = _optional_bool(arguments.get("spread"), "spread", default=False)

        filter_kwargs: dict[str, Any] = {}
        if kind is not None:
            filter_kwargs["kind"] = kind
        if since is not None:
            filter_kwargs["since"] = since
        if module is not None:
            filter_kwargs["module"] = module
        if week is not None:
            filter_kwargs["week"] = week
        if material is not None:
            filter_kwargs["material"] = material

        extra = dict(filter_kwargs)
        if explain:
            extra["explain"] = True

        hits, roots = _hits_with_roots(
            lambda: self._search_fn(
                query,
                k=k,
                mode=mode,
                per_file=per_file,
                rerank=rerank,
                path_prefix=path_prefix,
                **extra,
            )
        )
        hit_dicts = [_hit_to_dict(hit, roots) for hit in hits]
        if not spread:
            return hit_dicts, len(hits)

        if query.strip() and hits:
            spread_hits = self._search_fn(
                query,
                k=SPREAD_CANDIDATES,
                mode=mode,
                per_file=2,
                rerank=False,
                path_prefix=path_prefix,
                **filter_kwargs,
            )
            groups = compute_spread(spread_hits)
        else:
            groups = []
        return (
            {
                "hits": hit_dicts,
                "spread": [spread_to_dict(group) for group in groups],
            },
            len(hits),
        )

    def _dispatch_similar(self, arguments: Mapping[str, Any]) -> list[Hit]:
        if "path" not in arguments:
            raise ValueError("similar requires a 'path' string")
        target = Path(_require_str(arguments.get("path"), "path"))
        k = _optional_positive_int(arguments.get("k"), "k", default=10)
        per_file = _optional_positive_int(
            arguments.get("per_file"), "per_file", default=1
        )
        path_prefix = _optional_str(arguments.get("path_prefix"), "path_prefix")
        kind = _optional_str(arguments.get("kind"), "kind")
        since = _optional_str(arguments.get("since"), "since")
        module = _optional_str(arguments.get("module"), "module")
        week = _optional_str(arguments.get("week"), "week")
        material = normalize_material_type(
            _optional_str(arguments.get("material"), "material")
        )
        extra_similar: dict[str, Any] = {}
        if module is not None:
            extra_similar["module"] = module
        if week is not None:
            extra_similar["week"] = week
        if material is not None:
            extra_similar["material"] = material
        return self._similar_fn(
            target,
            k=k,
            per_file=per_file,
            path_prefix=path_prefix,
            kind=kind,
            since=since,
            **extra_similar,
        )

    def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Read newline-delimited JSON-RPC messages from *stdin* and reply on *stdout*."""
        reader = stdin if stdin is not None else sys.stdin
        writer = stdout if stdout is not None else sys.stdout

        log_event(_LOGGER, logging.INFO, "mcp.serve.start")
        try:
            for raw_line in reader:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    decoded = json.loads(line)
                except json.JSONDecodeError as exc:
                    response: dict[str, Any] | None = _jsonrpc_error(
                        None, -32700, f"parse error: {exc}"
                    )
                else:
                    if not isinstance(decoded, Mapping):
                        response = _jsonrpc_error(
                            None, -32600, "invalid request: message must be a JSON object"
                        )
                    else:
                        response = self.handle_message(decoded)
                if response is not None:
                    encoded = json.dumps(
                        response, ensure_ascii=False, separators=(",", ":")
                    )
                    writer.write(encoded + "\n")
                    writer.flush()
        finally:
            log_event(_LOGGER, logging.INFO, "mcp.serve.stop")
