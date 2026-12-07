"""The ``seekr search`` command and its shared standalone query entry point.

The main CLI module only needs to call ``cli_search.register(app)``; the
``get_hits`` function is deliberately pure (no printing, no Typer) so later
commands such as ``pick`` can reuse exactly the same parameter set, and the
daemon fast path lives inside ``get_hits`` without touching
:class:`seekr.search.Searcher`.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import sqlite3
import sys
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from . import pathnorm
from .client import DaemonError, DaemonMismatchError, try_daemon_search
from .config import Config, default_config_path, load_config
from .course import display_module, infer_material_type
from .embed import build_embedder
from .filters import normalise_kind, normalize_material_type, parse_since, parse_week
from .lifecycle import LifecycleError, lifecycle_lock
from .logging_config import log_event
from .models import Hit, HitExplain
from .search import SEARCH_MODES, Searcher, SearchMode
from .service_client import ServiceClient, ServiceError, ServiceUnavailable
from .spread import (
    SPREAD_CANDIDATES,
    SpreadGroup,
    compute_spread,
    format_spread,
    spread_to_dict,
)
from .store import (
    VECTOR_QUANTS,
    ModelMismatchError,
    SchemaVersionError,
    Store,
    validate_schema_version,
)
from .web_contract import LIMITS

_LOGGER = logging.getLogger(__name__)

# Material types live in file and folder names, not in the index schema.  A
# Searcher filters its own candidates by them; an object that only returns
# ranked hits has them filtered afterwards, starting from a window of this
# size that widens by the growth factor until the top-k fills or the window
# spans the whole index, so a match is never lost to its rank.
_MATERIAL_POOL_FACTOR = 4
_MATERIAL_POOL_MIN = 16
_MATERIAL_POOL_GROWTH = 4

# Typo suggestions of the most recent in-process search.  ``get_hits`` returns
# only hits (its signature is shared and pinned), so the local search stores
# its ``did_you_mean`` here and the ``search`` command reads it back.  A
# context variable keeps concurrent callers from swapping suggestions.
_DID_YOU_MEAN: ContextVar[tuple[str, ...]] = ContextVar(
    "seekr_did_you_mean", default=()
)


def _reset_did_you_mean() -> None:
    """Drop stored typo suggestions so a later search cannot leak them."""
    _DID_YOU_MEAN.set(())


def _take_did_you_mean() -> tuple[str, ...]:
    """Return and clear the typo suggestions of the most recent local search."""
    suggestions = tuple(_DID_YOU_MEAN.get())
    _DID_YOU_MEAN.set(())
    return suggestions


# Resolved roots of the config the most recent query read.  Material labels
# are inferred relative to them, so whoever renders the hits takes this
# snapshot instead of reading the config a second time: a config replaced
# after retrieval can then never relabel a hit the query selected.
_QUERY_ROOTS: ContextVar[tuple[Path, ...]] = ContextVar("seekr_query_roots", default=())


def reset_query_roots() -> None:
    """Drop the stored roots so an earlier query cannot label the next hits."""
    _QUERY_ROOTS.set(())


def take_query_roots() -> tuple[Path, ...]:
    """Return and clear the resolved roots the most recent query ran under.

    They are empty when the query read no config, and labels then fall back to
    file names.
    """
    roots = _QUERY_ROOTS.get()
    _QUERY_ROOTS.set(())
    return roots


def _record_query_roots(roots: Sequence[Path]) -> tuple[Path, ...]:
    """Resolve the roots a query runs under and keep them for its renderer."""
    resolved = resolve_material_roots(roots)
    _QUERY_ROOTS.set(resolved)
    return resolved


def _material_fetch_k(k: int) -> int:
    """Return the first window of hits that a top-``k`` material filter reads."""
    return max(k * _MATERIAL_POOL_FACTOR, _MATERIAL_POOL_MIN)


def _material_wire_k(k: int, material: str | None) -> int:
    """Return the window a service or daemon is asked for.

    A wire query is answered once and cannot be widened, so a material-filtered
    one asks for the widest window the wire allows straight away.
    """
    if material is None:
        return k
    return max(k, LIMITS["k_max"])


def _material_display(material: str) -> str:
    """Format a canonical material label for human output."""
    return material.replace("_", " ")


def resolve_material_roots(roots: Sequence[Path]) -> tuple[Path, ...]:
    """Resolve ``roots`` the way indexed paths are stored, once per result list."""
    resolved: list[Path] = []
    for root in roots:
        try:
            resolved.append(Path(pathnorm.canonical_path(Path(root).expanduser())))
        except (OSError, RuntimeError):
            resolved.append(Path(root))
    return tuple(resolved)


def infer_hit_material_type(hit_path: Path | str, roots: Sequence[Path] = ()) -> str | None:
    """Infer the material type of a hit from its path below its configured root.

    Folder names carry the signal only inside a root (``past papers/``), so the
    path is read relative to the longest root in ``roots`` that contains it; a
    path outside every root falls back to its file name alone.  The material
    filter and every output label share this function, so they always agree.
    ``roots`` must already be resolved by :func:`resolve_material_roots`.
    """
    path = Path(hit_path)
    containing = [root for root in roots if path.is_relative_to(root)]
    root = max(containing, key=lambda item: len(item.parts), default=None)
    return infer_material_type(path, root)


def _path_filter_kwargs(path_filter: Callable[[str], bool] | None) -> dict[str, Any]:
    """Return the keyword for a searcher call; an unfiltered call is left unchanged."""
    return {} if path_filter is None else {"path_filter": path_filter}


def _material_path_filter(material: str, roots: Sequence[Path]) -> Callable[[str], bool]:
    """Return a predicate accepting the paths inferred to be of ``material``.

    ``roots`` are the resolved configured roots.  The answer is remembered per
    path, because a search asks about every chunk of the same files.
    """
    known: dict[str, bool] = {}

    def accepts(path: str) -> bool:
        if path not in known:
            known[path] = infer_hit_material_type(path, roots) == material
        return known[path]

    return accepts


def _accepted_hits(hits: list[Hit], accepts: Callable[[str], bool], k: int) -> list[Hit]:
    """Keep the first ``k`` hits whose path ``accepts`` allows."""
    kept: list[Hit] = []
    for hit in hits:
        if accepts(hit.path):
            kept.append(hit)
            if len(kept) >= k:
                break
    return kept


def _settled_wire_hits(
    hits: list[Hit], accepts: Callable[[str], bool] | None, k: int
) -> list[Hit] | None:
    """Filter one service or daemon answer by the material filter ``accepts``.

    Returns ``None`` when the answer has hits but not ``k`` accepted ones.  A
    wire query gets a single bounded window, so only a local search can tell
    whether more matching hits rank below it.
    """
    if accepts is None:
        return hits
    kept = _accepted_hits(hits, accepts, k)
    return kept if len(kept) >= k or not hits else None


def _indexed_chunk_count(searcher: object) -> int | None:
    """Return how many chunks ``searcher`` ranks, or ``None`` when it cannot say."""
    stats = getattr(getattr(searcher, "store", None), "stats", None)
    if not callable(stats):
        return None
    counts = stats()
    chunks = counts.get("chunks") if isinstance(counts, Mapping) else None
    return chunks if isinstance(chunks, int) else None


def _search_by_material(
    searcher: object,
    fetch: Callable[[int, Callable[[str], bool] | None], list[Hit]],
    accepts: Callable[[str], bool] | None,
    k: int,
) -> list[Hit]:
    """Return the best ``k`` hits of ``searcher`` that the material filter allows.

    ``fetch(n, path_filter)`` asks ``searcher`` for its best ``n`` hits.  A
    :class:`Searcher` takes the filter itself: it applies it to its
    candidates, before reranking and the per-file cap, and looks as deep as
    the answer needs.

    Any other object only promises ranked hits, so they are filtered here.  A
    matching hit can rank arbitrarily far below hits of other materials, so
    the window widens until ``k`` matching hits are found, there are no hits
    at all, or the window spans every indexed chunk and nothing is left
    unranked.  A narrower window that comes back short proves nothing: a
    bounded set of candidates is picked before hits are capped per file, so a
    few large files can use them all up.  Only an object that cannot say how
    many chunks it ranks is taken at its word when it returns fewer hits than
    asked.
    """
    if accepts is None:
        return fetch(k, None)
    if isinstance(searcher, Searcher):
        return fetch(k, accepts)
    ceiling = _indexed_chunk_count(searcher)
    window = _material_fetch_k(k)
    while True:
        hits = fetch(window, None)
        kept = _accepted_hits(hits, accepts, k)
        ranked_all = len(hits) < window if ceiling is None else window >= ceiling
        if len(kept) >= k or not hits or ranked_all:
            return kept
        window *= _MATERIAL_POOL_GROWTH


if TYPE_CHECKING:
    import typer

    from .embed import Embedder
    from .rerank import Reranker


class SearchError(RuntimeError):
    """A user-facing search setup error."""


def _read_only_connection(db_path: Path) -> sqlite3.Connection:
    try:
        return sqlite3.connect(
            f"{db_path.resolve().as_uri()}?mode=ro",
            uri=True,
            timeout=5.0,
        )
    except sqlite3.Error as exc:
        raise SearchError(
            f"cannot open index database {db_path}: {exc}; verify the file is readable "
            "or run `seekr reindex` to rebuild it"
        ) from exc


def _inspect_db(db_path: Path) -> tuple[dict[str, str] | None, bool]:
    """Read metadata and data-presence on a single read-only SQLite connection."""
    if not db_path.exists():
        return None, False

    conn = _read_only_connection(db_path)
    try:
        try:
            rows = conn.execute("SELECT key, value FROM meta").fetchall()
            meta: dict[str, str] | None = {str(key): str(value) for key, value in rows}
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                meta = None
            else:
                raise SearchError(
                    f"cannot read index metadata from {db_path}: {exc}; verify the file "
                    "is readable or run `seekr reindex` to rebuild it"
                ) from exc
        except sqlite3.DatabaseError as exc:
            raise SearchError(
                f"cannot read index metadata from {db_path}: {exc}; verify the file "
                "is readable or run `seekr reindex` to rebuild it"
            ) from exc

        try:
            row = conn.execute(
                "SELECT EXISTS(SELECT 1 FROM documents) OR EXISTS(SELECT 1 FROM chunks)"
            ).fetchone()
            has_data = bool(row[0]) if row else False
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                has_data = False
            else:
                raise SearchError(
                    f"cannot read index database {db_path}: {exc}; verify the file "
                    "is readable or run `seekr reindex` to rebuild it"
                ) from exc
        except sqlite3.DatabaseError as exc:
            raise SearchError(
                f"cannot read index database {db_path}: {exc}; verify the file "
                "is readable or run `seekr reindex` to rebuild it"
            ) from exc
    finally:
        conn.close()
    return meta, has_data


def _read_meta(db_path: Path) -> dict[str, str] | None:
    """Read embedding metadata without opening the Store or loading a model."""
    meta, _ = _inspect_db(db_path)
    return meta


def _has_indexed_data(db_path: Path) -> bool:
    _, has_data = _inspect_db(db_path)
    return has_data


def _embedder_dim(embedder: Embedder) -> int:
    dim = int(embedder.dim)
    if dim <= 0:
        raise SearchError("embedding model reported a non-positive dimension")
    return dim


def _build_reranker(cfg: Config) -> Reranker:
    try:
        from .rerank import build_reranker
    except ImportError as exc:
        raise SearchError(
            "reranking is not available in this build; omit --rerank or install "
            "sentence-transformers"
        ) from exc
    return build_reranker(cfg)


def _validated_store_info(cfg: Config) -> tuple[Path, int, str] | None:
    """Validate index metadata and return ``(db_path, dim, vector_quant)`` if non-empty."""
    db_path = Path(cfg.db_path)
    meta, has_data = _inspect_db(db_path)

    if not meta:
        if has_data:
            raise ModelMismatchError(
                "index database has no recorded embedding model; "
                "run `seekr reindex` to rebuild it"
            )
        return None

    validate_schema_version(meta)

    stored_model_raw = meta.get("embed_model")
    stored_dim_raw = meta.get("dim")
    if stored_model_raw is None and stored_dim_raw is None:
        if has_data:
            raise ModelMismatchError(
                "index database has no recorded embedding model; "
                "run `seekr reindex` to rebuild it"
            )
        return None
    if stored_model_raw is None or stored_dim_raw is None:
        raise ModelMismatchError(
            "index database has incomplete embedding metadata; "
            "run `seekr reindex` to rebuild it"
        )

    stored_model = stored_model_raw.strip()
    if not stored_model:
        raise ModelMismatchError(
            "index database has invalid embedding metadata; "
            "run `seekr reindex` to rebuild it"
        )
    try:
        stored_dim = int(stored_dim_raw)
    except (TypeError, ValueError) as exc:
        raise ModelMismatchError(
            "index database has an invalid embedding dimension; "
            "run `seekr reindex` to rebuild it"
        ) from exc
    if stored_dim <= 0:
        raise ModelMismatchError(
            "index database has an invalid embedding dimension; "
            "run `seekr reindex` to rebuild it"
        )
    if stored_model != cfg.embed_model:
        raise ModelMismatchError(
            "index database was built with embedding model "
            f"{stored_model!r} (dim {stored_dim}), but this configuration uses "
            f"{cfg.embed_model!r}; run `seekr reindex` to rebuild it"
        )
    stored_quant = meta.get("vector_quant", "float32")
    if stored_quant not in VECTOR_QUANTS:
        raise ModelMismatchError(
            f"index database has unsupported vector quantization {stored_quant!r}; "
            "run `seekr reindex` to rebuild it"
        )

    # An empty index cannot produce hits in any mode.  Returning before
    # ``build_embedder`` keeps vector/hybrid queries from loading a model (or
    # creating a Store) just to answer "No results.".
    if not has_data:
        return None
    return db_path, stored_dim, stored_quant


def _build_searcher(
    cfg: Config,
    mode: str,
    rerank: bool,
    *,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> Searcher | None:
    """Open exactly the backends this query needs.

    ``embedder`` is an optional injection point for a caller that already owns
    a warm model.  It must belong to the active ``cfg.embed_model``; the
    keyword path never reads ``.dim`` from it.  ``reranker`` likewise reuses a
    warm cross-encoder for ``cfg.rerank_model`` instead of building one.
    """
    if embedder is not None and embedder.model_name != cfg.embed_model:
        raise SearchError(
            f"injected embedding model {embedder.model_name!r} does not match the "
            f"configured model {cfg.embed_model!r}"
        )

    info = _validated_store_info(cfg)
    if info is None:
        return None
    db_path, stored_dim, stored_quant = info

    active_embedder = embedder if embedder is not None else build_embedder(cfg)
    if mode in ("vector", "hybrid"):
        actual_dim = _embedder_dim(active_embedder)
        if actual_dim != stored_dim:
            raise ModelMismatchError(
                f"embedding model {cfg.embed_model!r} produces {actual_dim}-dimensional "
                f"vectors, but the index stores dim {stored_dim}; "
                "run `seekr reindex` to rebuild it"
            )

    if not rerank:
        reranker = None
    elif reranker is None:
        reranker = _build_reranker(cfg)
    store = Store(db_path, cfg.embed_model, stored_dim, vector_quant=stored_quant)
    return Searcher(store, active_embedder, reranker)


def _daemon_search(
    cfg: Config,
    query: str,
    k: int,
    mode: SearchMode,
    per_file: int,
    rerank: bool,
    path_prefix: str | None,
    *,
    explain: bool = False,
    kind: str | None = None,
    since_mtime_ns: int | None = None,
    module: str | None = None,
    week_range: tuple[int, int] | None = None,
) -> list[Hit] | None:
    """Try the warm daemon without opening a Store or loading any model.

    A daemon whose database or embedding model differs from the current config
    raises :class:`DaemonMismatchError`.  That is a deliberate invalidation and
    falls back to the local configured index; timeouts and other server errors
    propagate so a broken daemon is never silently ignored.
    """
    from .daemon import legacy_daemon_supported

    if not legacy_daemon_supported():
        return None
    expected = {
        "db_path": str(
            Path(cfg.db_path).expanduser().resolve(strict=False)
        ),
        "embed_model": cfg.embed_model,
    }
    if rerank:
        expected["rerank_model"] = cfg.rerank_model
    params: dict[str, Any] = {
        "op": "search",
        "query": query,
        "k": k,
        "mode": mode,
        "per_file": per_file,
        "rerank": rerank,
        "path_prefix": path_prefix,
    }
    if explain:
        params["explain"] = True
    if kind is not None:
        params["kind"] = kind
    if since_mtime_ns is not None:
        params["since_mtime_ns"] = since_mtime_ns
    if module is not None:
        params["module"] = module
    if week_range is not None:
        params["week_range"] = [week_range[0], week_range[1]]
    try:
        hits = try_daemon_search(params, expected=expected)
    except DaemonMismatchError:
        log_event(
            _LOGGER,
            logging.INFO,
            "cli_search.daemon_mismatch",
            db_path=cfg.db_path,
            embed_model=cfg.embed_model,
        )
        return None
    if hits is not None:
        log_event(
            _LOGGER,
            logging.DEBUG,
            "cli_search.daemon_hit",
            mode=mode,
            k=k,
            hits=len(hits),
        )
    return hits


def _normalise_module(module: str | None) -> str | None:
    if module is None:
        return None
    if not isinstance(module, str):
        raise TypeError("module filter must be a string")
    stripped = module.strip()
    return stripped or None


def _validate_query(
    query: str,
    k: int,
    mode: SearchMode,
    per_file: int,
    kind: str | None,
    since: str | None,
    module: str | None = None,
    week: str | None = None,
) -> tuple[str | None, int | None, str | None, tuple[int, int] | None]:
    """Apply the shared query/filter validation used by both entry points."""
    if mode not in SEARCH_MODES:
        raise SearchError(
            f"unknown search mode {mode!r}; expected 'keyword', 'vector' or 'hybrid'"
        )
    if k <= 0:
        raise SearchError("k must be a positive integer")
    if per_file <= 0:
        raise SearchError("per-file must be a positive integer")
    return (
        normalise_kind(kind),
        parse_since(since),
        _normalise_module(module),
        parse_week(week),
    )


def _service_hits(
    call: str, request: dict[str, Any], cfg: Config
) -> list[Hit] | None:
    """Send ``request`` to a running service, or return ``None`` to go local.

    An unreachable service (or none at all), or one serving another config
    file or index than ``cfg``, returns ``None``; any error the service
    reports surfaces as :class:`SearchError` with its message.
    """
    client = ServiceClient.from_discovery(
        config_path=default_config_path(), db_path=Path(cfg.db_path)
    )
    if client is None:
        return None
    try:
        return client.search(request) if call == "search" else client.similar(request)
    except ServiceUnavailable as exc:
        log_event(_LOGGER, logging.DEBUG, "cli_search.service_unavailable", error=exc)
        return None
    except ServiceError as exc:
        raise SearchError(str(exc)) from exc


def _wire_search_request(
    query: str,
    k: int,
    mode: SearchMode,
    per_file: int,
    rerank: bool,
    path_prefix: str | None,
    *,
    explain: bool,
    kind: str | None,
    since: str | None,
    module: str | None,
    week: str | None,
) -> dict[str, Any] | None:
    """Build a ``POST /api/search`` body, or ``None`` if the wire can't express it."""
    if (
        k > LIMITS["k_max"]
        or per_file > LIMITS["per_file_max"]
        or len(query) > LIMITS["query_chars"]
        or (rerank and mode == "keyword")
    ):
        return None
    request: dict[str, Any] = {
        "query": query,
        "k": k,
        "mode": mode,
        "per_file": per_file,
        "rerank": rerank,
        "explain": explain,
    }
    for name, value in (
        ("path", path_prefix),
        ("kind", kind),
        ("since", since),
        ("module", module),
        ("week", week),
    ):
        if value is not None:
            request[name] = value
    return request


_daemon_deprecation_logged = False


def _log_daemon_deprecation() -> None:
    global _daemon_deprecation_logged
    if _daemon_deprecation_logged:
        return
    _daemon_deprecation_logged = True
    log_event(
        _LOGGER,
        logging.INFO,
        "cli_search.daemon_deprecated",
        hint="`seekr daemon` is deprecated; use `seekr service start`",
    )


def get_hits(
    query: str,
    k: int = 10,
    mode: SearchMode = "hybrid",
    per_file: int = 2,
    rerank: bool = False,
    path_prefix: str | None = None,
    *,
    explain: bool = False,
    kind: str | None = None,
    since: str | None = None,
    module: str | None = None,
    week: str | None = None,
    material: str | None = None,
    cfg: Config | None = None,
    searcher: Searcher | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    use_daemon: bool = True,
    use_service: bool = True,
) -> list[Hit]:
    """Return hits for a standalone query, preferring a running service.

    This is the pure shared point for ``seekr search``, ``seekr pick`` and MCP.
    The order is: the local service, then the legacy daemon, then a local
    search.  ``cfg``, ``searcher`` and ``embedder`` are injection hooks for
    tests and for a caller that already owns a live search stack (the service
    itself); any of them, ``use_service=False`` or ``use_daemon=False`` skips
    the service.  ``reranker`` is a warm cross-encoder for a local
    ``rerank=True`` search.  ``searcher`` wins over ``embedder``; ordinary CLI calls leave
    all of them unset.  ``use_daemon=False`` forces the local configured index
    even when a service or daemon is listening.

    ``material`` filters hits by their inferred material type (lecture, notes,
    past_paper, coursework or lab).  A local search applies it to the
    candidates, before reranking and the per-file cap, and looks as deep as
    the top-k needs; a service or daemon answer is filtered afterwards and,
    when that does not fill the top-k, completed by a local search.  A local
    in-process search also records its typo suggestions where
    :func:`_take_did_you_mean` can pick them up, and every query that reads a
    config records its resolved roots for :func:`take_query_roots`.
    """
    kind_val, since_mtime_ns, module_val, week_range = _validate_query(
        query, k, mode, per_file, kind, since, module, week
    )
    material_val = normalize_material_type(material)
    wire_k = _material_wire_k(k, material_val)
    if not query.strip():
        # An empty or whitespace-only query can never match.  Short-circuit
        # before the daemon, config load or any embedder/store construction so
        # `seekr search ""` prints "No results." even on a model-less host.
        return []

    searcher_kwargs: dict[str, Any] = {}
    if explain:
        searcher_kwargs["explain"] = True
    if kind_val is not None:
        searcher_kwargs["kind"] = kind_val
    if since_mtime_ns is not None:
        searcher_kwargs["since_mtime_ns"] = since_mtime_ns
    if module_val is not None:
        searcher_kwargs["module"] = module_val
    if week_range is not None:
        searcher_kwargs["week_range"] = week_range
    if searcher is not None:

        def fetch_injected(
            window: int, path_filter: Callable[[str], bool] | None
        ) -> list[Hit]:
            return searcher.get_hits(
                query,
                k=window,
                mode=mode,
                per_file=per_file,
                rerank=rerank,
                path_prefix=path_prefix,
                **searcher_kwargs,
                **_path_filter_kwargs(path_filter),
            )

        if material_val is None:
            return fetch_injected(k, None)
        roots = _record_query_roots((cfg if cfg is not None else load_config()).roots)
        return _search_by_material(
            searcher, fetch_injected, _material_path_filter(material_val, roots), k
        )

    selected_cfg = cfg if cfg is not None else load_config()
    roots = _record_query_roots(selected_cfg.roots)
    accepts = None if material_val is None else _material_path_filter(material_val, roots)
    if (
        use_service
        and use_daemon
        and cfg is None
        and embedder is None
        and reranker is None
        and not (accepts is not None and rerank)
    ):
        wire = _wire_search_request(
            query,
            wire_k,
            mode,
            per_file,
            rerank,
            path_prefix,
            explain=explain,
            kind=kind,
            since=since,
            module=module,
            week=week,
        )
        if wire is not None:
            service_hits = _service_hits("search", wire, selected_cfg)
            if service_hits is not None:
                settled = _settled_wire_hits(service_hits, accepts, k)
                if settled is not None:
                    return settled

    if use_daemon and not (accepts is not None and rerank):
        daemon_hits = _daemon_search(
            selected_cfg,
            query,
            wire_k,
            mode,
            per_file,
            rerank,
            path_prefix,
            explain=explain,
            kind=kind_val,
            since_mtime_ns=since_mtime_ns,
            module=module_val,
            week_range=week_range,
        )
        if daemon_hits is not None:
            _log_daemon_deprecation()
            settled = _settled_wire_hits(daemon_hits, accepts, k)
            if settled is not None:
                return settled

    # The lock covers the whole Store lifetime, so a concurrent reindex cannot
    # swap the database out from under an in-process search.
    log_event(
        _LOGGER,
        logging.DEBUG,
        "cli_search.local_open",
        db_path=selected_cfg.db_path,
        mode=mode,
    )
    with lifecycle_lock(selected_cfg.db_path, shared=True):
        injected: dict[str, Any] = {}
        if embedder is not None:
            injected["embedder"] = embedder
        if reranker is not None:
            injected["reranker"] = reranker
        selected = _build_searcher(selected_cfg, mode, rerank, **injected)
        if selected is None:
            return []

        def fetch_local(
            window: int, path_filter: Callable[[str], bool] | None
        ) -> list[Hit]:
            if isinstance(selected, Searcher):
                # A real Searcher reports typo suggestions through
                # search_with_metadata; any other object only promises the
                # get_hits interface.
                outcome = selected.search_with_metadata(
                    query,
                    k=window,
                    mode=mode,
                    per_file=per_file,
                    rerank=rerank,
                    path_prefix=path_prefix,
                    **searcher_kwargs,
                    **_path_filter_kwargs(path_filter),
                )
                _DID_YOU_MEAN.set(tuple(outcome.did_you_mean))
                return outcome.hits
            return selected.get_hits(
                query,
                k=window,
                mode=mode,
                per_file=per_file,
                rerank=rerank,
                path_prefix=path_prefix,
                **searcher_kwargs,
                **_path_filter_kwargs(path_filter),
            )

        try:
            return _search_by_material(selected, fetch_local, accepts, k)
        finally:
            selected.store.close()


def try_daemon_hits(
    query: str,
    k: int = 10,
    mode: SearchMode = "hybrid",
    per_file: int = 2,
    rerank: bool = False,
    path_prefix: str | None = None,
    *,
    explain: bool = False,
    kind: str | None = None,
    since: str | None = None,
    module: str | None = None,
    week: str | None = None,
    cfg: Config | None = None,
) -> list[Hit] | None:
    """Ask the daemon for hits, or return ``None`` when it cannot be used.

    This shares the query/filter validation with :func:`get_hits` and never
    opens a Store or embedder.  A missing listener and a
    :class:`DaemonMismatchError` both return ``None``; every other
    :class:`DaemonError` propagates so a reachable broken daemon is never
    silently replaced by a local search.
    """
    kind_val, since_mtime_ns, module_val, week_range = _validate_query(
        query, k, mode, per_file, kind, since, module, week
    )
    if not query.strip():
        return []
    selected_cfg = cfg if cfg is not None else load_config()
    return _daemon_search(
        selected_cfg,
        query,
        k,
        mode,
        per_file,
        rerank,
        path_prefix,
        explain=explain,
        kind=kind_val,
        since_mtime_ns=since_mtime_ns,
        module=module_val,
        week_range=week_range,
    )


def _vectors_for_target(
    target_path: Path,
    store: Store,
    embedder: Embedder | None,
    cfg: Config,
    stored_dim: int | None = None,
) -> list[Any]:
    vectors = store.get_document_vectors(str(target_path))
    if vectors:
        return vectors
    if not target_path.is_file():
        raise SearchError(
            f"file not found and not in index: {target_path}; "
            "check the path or run `seekr index`"
        )
    from .chunking import chunk
    from .extract import ExtractionError, extract, kind_for, language_for

    file_kind = kind_for(target_path) or "text"
    try:
        extracted = extract(target_path, file_kind)
    except ExtractionError as exc:
        raise SearchError(str(exc)) from exc
    language = language_for(target_path) if file_kind == "code" else None
    specs = chunk(file_kind, extracted.units, cfg, language=language)
    if not specs:
        raise SearchError(
            f"no extractable text found in {target_path}; the file may be empty "
            "or use an unsupported format"
        )

    active_embedder = embedder if embedder is not None else build_embedder(cfg)
    actual_dim = _embedder_dim(active_embedder)
    if stored_dim is not None and actual_dim != stored_dim:
        raise ModelMismatchError(
            f"embedding model {cfg.embed_model!r} produces {actual_dim}-dimensional "
            f"vectors, but the index stores dim {stored_dim}; "
            "run `seekr reindex` to rebuild it"
        )
    embedded = active_embedder.embed_documents([spec.text for spec in specs])
    return list(embedded)


def get_similar_hits(
    target: Path | str,
    k: int = 10,
    per_file: int = 1,
    path_prefix: str | None = None,
    kind: str | None = None,
    since: str | None = None,
    *,
    module: str | None = None,
    week: str | None = None,
    material: str | None = None,
    cfg: Config | None = None,
    searcher: Searcher | None = None,
    use_service: bool = True,
) -> list[Hit]:
    """Return indexed hits semantically similar to ``target``.

    A running service answers first unless ``cfg`` or ``searcher`` is injected
    or ``use_service`` is false; otherwise the configured index is read here.
    ``material`` filters hits by their inferred material type: the local index
    applies it to the candidates, before the per-file cap, and looks as deep
    as the top-k needs; a service answer is filtered afterwards and, when that
    does not fill the top-k, completed from the local index.  The resolved
    roots of the config are recorded for :func:`take_query_roots`.
    """
    if k <= 0:
        raise SearchError("k must be a positive integer")
    if per_file <= 0:
        raise SearchError("per-file must be a positive integer")
    raw_target = str(target)
    if not raw_target.strip():
        raise SearchError("target path must not be empty; pass a file to compare")
    expanded_target = Path(raw_target).expanduser()
    if expanded_target.is_dir():
        raise SearchError(f"target {expanded_target} is a directory; pass a file")
    kind_val = normalise_kind(kind)
    since_mtime_ns = parse_since(since)
    module_val = _normalise_module(module)
    week_range = parse_week(week)
    material_val = normalize_material_type(material)
    wire_k = _material_wire_k(k, material_val)
    similar_kwargs: dict[str, Any] = {}
    if module_val is not None:
        similar_kwargs["module"] = module_val
    if week_range is not None:
        similar_kwargs["week_range"] = week_range
    target_path = expanded_target.resolve(strict=False)
    selected_cfg = cfg if cfg is not None else load_config()
    roots = _record_query_roots(selected_cfg.roots)
    accepts = None if material_val is None else _material_path_filter(material_val, roots)
    if (
        use_service
        and cfg is None
        and searcher is None
        and wire_k <= LIMITS["k_max"]
        and per_file <= LIMITS["per_file_max"]
    ):
        wire: dict[str, Any] = {"path": str(target_path), "k": wire_k, "per_file": per_file}
        for name, value in (
            ("path_prefix", path_prefix),
            ("kind", kind),
            ("since", since),
            ("module", module),
            ("week", week),
        ):
            if value is not None:
                wire[name] = value
        service_hits = _service_hits("similar", wire, selected_cfg)
        if service_hits is not None:
            settled = _settled_wire_hits(service_hits, accepts, k)
            if settled is not None:
                return settled

    def similar_hits(active: Searcher, vectors: list[Any]) -> list[Hit]:
        def fetch(window: int, path_filter: Callable[[str], bool] | None) -> list[Hit]:
            return active.similar(
                vectors,
                k=window,
                per_file=per_file,
                path_prefix=path_prefix,
                kind=kind_val,
                since_mtime_ns=since_mtime_ns,
                exclude_path=str(target_path),
                **similar_kwargs,
                **_path_filter_kwargs(path_filter),
            )

        return _search_by_material(active, fetch, accepts, k)

    if searcher is not None:
        vectors = _vectors_for_target(
            target_path, searcher.store, searcher.embedder, selected_cfg
        )
        return similar_hits(searcher, vectors)

    log_event(
        _LOGGER,
        logging.DEBUG,
        "cli_search.similar_open",
        db_path=selected_cfg.db_path,
        target=target_path,
    )
    with lifecycle_lock(selected_cfg.db_path, shared=True):
        info = _validated_store_info(selected_cfg)
        if info is None:
            if not target_path.is_file():
                raise SearchError(
                    f"file not found and not in index: {target_path}; "
                    "check the path or run `seekr index`"
                )
            return []
        db_path, stored_dim, stored_quant = info
        store = Store(db_path, selected_cfg.embed_model, stored_dim, vector_quant=stored_quant)
        try:
            vectors = _vectors_for_target(
                target_path, store, None, selected_cfg, stored_dim=stored_dim
            )
            if not vectors:
                return []
            local_searcher = Searcher(store, None)  # type: ignore[arg-type]
            return similar_hits(local_searcher, vectors)
        finally:
            store.close()


def _hit_to_json_dict(hit: Hit, roots: Sequence[Path] = ()) -> dict[str, Any]:
    data = dataclasses.asdict(hit)
    if data.get("explain") is None:
        data.pop("explain", None)
    data["highlights"] = [[int(a), int(b)] for a, b in hit.highlights]
    material = infer_hit_material_type(hit.path, roots)
    if material is not None:
        data["material_type"] = material
    return data


def _format_explain_line(info: HitExplain) -> str:
    parts: list[str] = []
    if info.keyword_rank is not None:
        bm25 = f" (bm25={info.keyword_bm25:.4f})" if info.keyword_bm25 is not None else ""
        parts.append(f"keyword=#{info.keyword_rank}{bm25}")
    if info.vector_rank is not None:
        dist = f" (dist={info.vector_distance:.4f})" if info.vector_distance is not None else ""
        parts.append(f"vector=#{info.vector_rank}{dist}")
    if info.rrf_score is not None:
        parts.append(f"rrf={info.rrf_score:.4f}")
    if info.rerank_rank is not None:
        rscore = f" (score={info.rerank_score:.4f})" if info.rerank_score is not None else ""
        parts.append(f"rerank=#{info.rerank_rank}{rscore}")
    return "  explain: " + ("  ".join(parts) if parts else "none")


def _hit_label_prefix(hit: Hit) -> str:
    parts: list[str] = []
    if hit.module:
        display = display_module(hit.module)
        if display:
            parts.append(display)
    if hit.week is not None:
        parts.append(f"Week {hit.week}")
    return f"{' · '.join(parts)} · " if parts else ""


def _format_snippet(typer_module: Any, hit: Hit) -> str:
    snippet = hit.snippet
    if not hit.highlights or not getattr(sys.stdout, "isatty", lambda: False)():
        return snippet
    parts: list[str] = []
    cursor = 0
    length = len(snippet)
    for start, end in sorted(hit.highlights):
        if start < cursor or start >= end or end > length:
            continue
        if start > cursor:
            parts.append(snippet[cursor:start])
        parts.append(typer_module.style(snippet[start:end], bold=True))
        cursor = end
    if cursor < length:
        parts.append(snippet[cursor:])
    return "".join(parts)


def _echo_hits(
    typer_module: Any,
    hits: list[Hit],
    *,
    as_json: bool = False,
    explain: bool = False,
    spread_groups: Sequence[SpreadGroup] | None = None,
    roots: Sequence[Path] = (),
) -> None:
    """Print ``hits``; ``roots`` are the resolved roots their material is read under."""
    if as_json:
        hit_dicts = [_hit_to_json_dict(hit, roots) for hit in hits]
        payload: Any = (
            hit_dicts
            if spread_groups is None
            else {
                "hits": hit_dicts,
                "spread": [spread_to_dict(group) for group in spread_groups],
            }
        )
        typer_module.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if not hits:
        typer_module.echo("No results.")
        return

    for hit in hits:
        label = _hit_label_prefix(hit)
        typer_module.echo(f"{label}{hit.path}  ({hit.locator})  {hit.score:.4f}")
        material = infer_hit_material_type(hit.path, roots)
        if material is not None:
            typer_module.echo(f"  material: {_material_display(material)}")
        if explain and hit.explain is not None:
            typer_module.echo(_format_explain_line(hit.explain))
        typer_module.echo(_format_snippet(typer_module, hit))
        typer_module.echo()

    if spread_groups:
        typer_module.echo(format_spread(spread_groups))


def _exit_error(message: str, *, command: str = "search") -> NoReturn:
    import typer

    typer.echo(f"seekr {command}: {message}", err=True)
    raise typer.Exit(code=1)


_CLI_SEARCH_ERRORS = (
    SearchError,
    ModelMismatchError,
    SchemaVersionError,
    LifecycleError,
    DaemonError,
    ValueError,
)


def _build_search_command(typer_module: Any) -> Any:
    def search(
        query: str = typer_module.Argument(
            ..., metavar="QUERY", help="Words to search for."
        ),
        k: int = typer_module.Option(
            10, "-k", "--k", min=1, help="Maximum number of results."
        ),
        mode: str = typer_module.Option(
            "hybrid", "--mode", help="Search mode: keyword, vector or hybrid."
        ),
        per_file: int = typer_module.Option(
            2, "--per-file", min=1, help="Maximum number of hits per file."
        ),
        rerank: bool = typer_module.Option(
            False, "--rerank", help="Rerank the top candidates."
        ),
        path_prefix: str | None = typer_module.Option(
            None, "--path", help="Only search under this path prefix."
        ),
        kind: str | None = typer_module.Option(
            None,
            "--kind",
            help="Filter by kind: pdf, code, markdown, word, slides, notebook, transcript or text.",
        ),
        since: str | None = typer_module.Option(
            None,
            "--since",
            help="Only include files modified since duration (e.g. 7d, 12h) or ISO date.",
        ),
        module: str | None = typer_module.Option(
            None, "--module", help="Filter by module name or unique prefix."
        ),
        week: str | None = typer_module.Option(
            None, "--week", help="Filter by week N or inclusive range N-M."
        ),
        material: str | None = typer_module.Option(
            None,
            "--material",
            help="Filter by inferred material type (lecture, notes, past paper, coursework or lab).",
        ),
        as_json: bool = typer_module.Option(
            False, "--json", help="Emit results as JSON."
        ),
        explain: bool = typer_module.Option(
            False, "--explain", help="Include retriever rank and score attribution."
        ),
        spread: bool = typer_module.Option(
            False,
            "--spread",
            help="Show where the topic appears across modules and weeks.",
        ),
    ) -> None:
        """Search the locally indexed files."""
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
        _reset_did_you_mean()
        reset_query_roots()
        try:
            hits = get_hits(
                query,
                k=k,
                mode=mode,
                per_file=per_file,
                rerank=rerank,
                path_prefix=path_prefix,
                **extra,
            )
            # The roots these hits were found under; the spread query below
            # reads the config again and must not relabel them.
            roots = take_query_roots()
            spread_groups: list[SpreadGroup] | None = None
            if spread:
                if query.strip() and hits:
                    spread_hits = get_hits(
                        query,
                        k=SPREAD_CANDIDATES,
                        mode=mode,
                        per_file=2,
                        rerank=False,
                        path_prefix=path_prefix,
                        **filter_kwargs,
                    )
                    spread_groups = compute_spread(spread_hits)
                else:
                    spread_groups = []
        except _CLI_SEARCH_ERRORS as exc:
            _exit_error(str(exc), command="search")
        except ImportError as exc:
            _exit_error(
                f"search backend is unavailable: {exc}; run `seekr doctor`",
                command="search",
            )
        except (OSError, sqlite3.Error) as exc:
            _exit_error(
                f"cannot read the index: {exc}; run `seekr doctor` or `seekr reindex`",
                command="search",
            )

        did_you_mean = _take_did_you_mean()
        if not as_json and did_you_mean:
            typer_module.echo(f"Did you mean: {', '.join(did_you_mean)}?")
        _echo_hits(
            typer_module,
            hits,
            as_json=as_json,
            explain=explain,
            spread_groups=spread_groups,
            roots=roots,
        )

    search.__doc__ = "Search the locally indexed files."
    return search


def _build_similar_command(typer_module: Any) -> Any:
    def similar(
        target: str = typer_module.Argument(
            ..., metavar="PATH", help="Indexed file or document on disk to match against."
        ),
        k: int = typer_module.Option(
            10, "-k", "--k", min=1, help="Maximum number of results."
        ),
        per_file: int = typer_module.Option(
            1, "--per-file", min=1, help="Maximum number of hits per file."
        ),
        path_prefix: str | None = typer_module.Option(
            None, "--path", help="Only search under this path prefix."
        ),
        kind: str | None = typer_module.Option(
            None,
            "--kind",
            help="Filter by kind: pdf, code, markdown, word, slides, notebook, transcript or text.",
        ),
        since: str | None = typer_module.Option(
            None,
            "--since",
            help="Only include files modified since duration (e.g. 7d, 12h) or ISO date.",
        ),
        module: str | None = typer_module.Option(
            None, "--module", help="Filter by module name or unique prefix."
        ),
        week: str | None = typer_module.Option(
            None, "--week", help="Filter by week N or inclusive range N-M."
        ),
        as_json: bool = typer_module.Option(
            False, "--json", help="Emit results as JSON."
        ),
    ) -> None:
        """Find indexed files semantically related to PATH."""
        extra: dict[str, Any] = {}
        if module is not None:
            extra["module"] = module
        if week is not None:
            extra["week"] = week
        reset_query_roots()
        try:
            hits = get_similar_hits(
                target,
                k=k,
                per_file=per_file,
                path_prefix=path_prefix,
                kind=kind,
                since=since,
                **extra,
            )
        except _CLI_SEARCH_ERRORS as exc:
            _exit_error(str(exc), command="similar")
        except ImportError as exc:
            _exit_error(
                f"search backend is unavailable: {exc}; run `seekr doctor`",
                command="similar",
            )
        except (OSError, sqlite3.Error) as exc:
            _exit_error(
                f"cannot read the index: {exc}; run `seekr doctor` or `seekr reindex`",
                command="similar",
            )

        _echo_hits(typer_module, hits, as_json=as_json, roots=take_query_roots())

    similar.__doc__ = "Find indexed files semantically related to PATH."
    return similar


def register(app: typer.Typer) -> None:
    """Register the ``search`` and ``similar`` commands on the main Typer app."""
    import typer

    app.command("search")(_build_search_command(typer))
    app.command("similar")(_build_similar_command(typer))


__all__ = [
    "SearchError",
    "get_hits",
    "get_similar_hits",
    "infer_hit_material_type",
    "register",
    "reset_query_roots",
    "resolve_material_roots",
    "take_query_roots",
    "try_daemon_hits",
]
