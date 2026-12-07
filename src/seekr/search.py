"""Hybrid keyword/vector retrieval with reciprocal rank fusion.

The public surface is small on purpose: :func:`fts_query` turns user text into
a safe FTS5 MATCH expression, :func:`rrf` fuses ranked id lists, and
:class:`Searcher` owns the read snapshot used for retrieval and row fetching.
Embedding happens before the snapshot is opened and reranking happens after it
is released, so neither model can block a concurrent writer.

When keyword retrieval matches nothing, the searcher looks the unknown words up
in the index vocabulary and reports close spellings through
:class:`SearchOutcome`; an unambiguous one-edit correction is searched instead.
"""

from __future__ import annotations

import itertools
import logging
import re
import time
import unicodedata
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from .filters import normalise_kind, resolve_module
from .logging_config import log_event
from .models import Hit, HitExplain
from .snippets import make_snippet

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    import numpy as np

    from .embed import Embedder
    from .rerank import Reranker
    from .store import ChunkRow, Store

SearchMode = Literal["keyword", "vector", "hybrid"]
SEARCH_MODES = frozenset({"keyword", "vector", "hybrid"})

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_MIN_CANDIDATES = 50
_CANDIDATES_PER_K = 5
# One candidate request per retriever.  Path scoping happens inside the
# retrievers before this limit is applied, so no global-depth growth is needed.
_RERANK_CANDIDATES = 30
# A ``path_filter`` is the one filter the retrievers cannot apply themselves.
# Candidates it rejects use up the request, so the request grows by this
# factor until the accepted ones decide the hits or the index is exhausted.
_FILTER_CANDIDATE_GROWTH = 4

# Spelling suggestions.  Short words have too many one-edit neighbours to be
# worth guessing at, and only long words are allowed a second edit.  A token
# longer than any word (an identifier, a hash, pasted data) is not a typo.
_TYPO_MIN_LENGTH = 4
_TYPO_MAX_LENGTH = 48
_TYPO_AUTO_MIN_LENGTH = 5
_TYPO_TWO_EDIT_LENGTH = 8
_TYPO_MIN_SHARED_PREFIX = 2
_TYPO_MIN_STEM_LENGTH = 3
# Hard bounds on the work one query may cause.  Only its first words are
# looked up, and only so many unknown ones are respelt.
_TYPO_MAX_QUERY_WORDS = 8
_TYPO_MAX_WORDS = 3
# The words being respelt share these out evenly: index terms read, stems
# whose chunks are read, places looked at in the text of those chunks, written
# words compared with the typed one, and spellings verified against the index.
_TYPO_SCAN_LIMIT = 48
_TYPO_SAMPLED_STEMS = 3
_TYPO_MAX_OCCURRENCES = 1536
_TYPO_MAX_COMPARISONS = 48
_TYPO_MAX_CANDIDATES = 12
# Chunks read for each of those stems, and how much of each chunk's text.
_TYPO_STEM_SAMPLES = 4
_TYPO_CHUNK_CHARS = 4096
# The chunks matching a spelling are listed up to this many.  Two spellings
# are forms of one word only when both lists are complete and equal.
_TYPO_FREQUENCY_PROBE = 64
_MAX_SUGGESTIONS = 3
_COMBINING_MARKS = "\u0300-\u036f"
_INSIDE_WORD_RE = re.compile(rf"[\w{_COMBINING_MARKS}]")


@dataclass(frozen=True)
class SearchOutcome:
    """Hits plus the query-level details that belong to no single hit.

    ``did_you_mean`` lists alternative spellings of the query, best first; it
    is only filled when keyword retrieval matched nothing.  ``corrected_query``
    is the spelling whose keyword matches were used instead, if any.
    """

    hits: list[Hit]
    did_you_mean: tuple[str, ...] = ()
    corrected_query: str | None = None


def fts_query(raw: str) -> str:
    """Quote each word of ``raw`` and join the words with ``OR``.

    Only ``\\w`` runs survive, so FTS5 syntax characters cannot reach SQLite as
    operators.  An input without any token becomes ``""``.
    """
    if not isinstance(raw, str):
        return ""
    tokens = _TOKEN_RE.findall(raw)
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


def rrf(rank_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Fuse 1-based ranked id lists with ``score = sum(1 / (k + rank))``.

    Results are ordered by descending score.  Equal scores are broken by the
    best rank seen for the id and then by chunk id, so the output is stable
    regardless of dict/set iteration order.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")

    scores: dict[int, float] = {}
    best_ranks: dict[int, int] = {}
    for ranked in rank_lists:
        seen: set[int] = set()
        for rank, raw_id in enumerate(ranked, start=1):
            chunk_id = int(raw_id)
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            previous = best_ranks.get(chunk_id)
            if previous is None or rank < previous:
                best_ranks[chunk_id] = rank

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], best_ranks[item[0]], item[0]),
    )


def _normalise_path_prefix(prefix: str | None) -> str | None:
    if prefix is None:
        return None
    value = str(prefix).rstrip("/")
    return value or None


def _store_has_chunks(store: Store) -> bool:
    has_chunks_fn = getattr(store, "has_chunks", None)
    if callable(has_chunks_fn):
        return bool(has_chunks_fn())
    stats_fn = getattr(store, "stats", None)
    if stats_fn is None:
        return True
    stats = stats_fn()
    try:
        return int(stats.get("chunks", 0)) > 0
    except (AttributeError, TypeError, ValueError):
        return True


def _snapshot(store: Store):
    """Use the store's read transaction when it has one (the real Store does)."""
    transaction = getattr(store, "transaction", None)
    if callable(transaction):
        return transaction()
    return nullcontext()


def _normalise_week_range(
    week_range: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if week_range is None:
        return None
    if not isinstance(week_range, (tuple, list)) or len(week_range) != 2:
        raise ValueError("week_range must be a (low, high) pair with 1 <= low <= high <= 99")
    low, high = week_range
    if (
        isinstance(low, bool)
        or isinstance(high, bool)
        or not isinstance(low, int)
        or not isinstance(high, int)
        or not (1 <= low <= high <= 99)
    ):
        raise ValueError("week_range must be a (low, high) pair with 1 <= low <= high <= 99")
    return (low, high)


def _resolve_module_filter(store: Store, module: str | None) -> str | None:
    if module is None:
        return None
    if not isinstance(module, str):
        raise TypeError("module filter must be a string")
    if not module.strip():
        return None
    return resolve_module(module, store.list_modules())


def _validate_filters(
    store: Store,
    *,
    kind: str | None,
    since_mtime_ns: int | None,
    module: str | None,
    week_range: tuple[int, int] | None,
) -> tuple[str | None, str | None, tuple[int, int] | None]:
    kind_val = normalise_kind(kind)
    if since_mtime_ns is not None and (
        isinstance(since_mtime_ns, bool) or not isinstance(since_mtime_ns, int)
    ):
        raise ValueError("since_mtime_ns must be an integer or None")
    week_range_val = _normalise_week_range(week_range)
    module_val = _resolve_module_filter(store, module)
    return kind_val, module_val, week_range_val


def _filter_kwargs(
    *,
    path_prefix: str | None = None,
    kind: str | None = None,
    since_mtime_ns: int | None = None,
    exclude_path: str | None = None,
    module: str | None = None,
    week_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    entries = {
        "path_prefix": path_prefix,
        "kind": kind,
        "since_mtime_ns": since_mtime_ns,
        "exclude_path": exclude_path,
        "module": module,
        "week_range": week_range,
    }
    return {key: val for key, val in entries.items() if val is not None}


def _keyword_search(
    store: Store,
    match_query: str,
    limit: int,
    path_prefix: str | None,
    kind: str | None = None,
    since_mtime_ns: int | None = None,
    module: str | None = None,
    week_range: tuple[int, int] | None = None,
) -> list[tuple[int, float]]:
    kwargs = _filter_kwargs(
        path_prefix=path_prefix,
        kind=kind,
        since_mtime_ns=since_mtime_ns,
        module=module,
        week_range=week_range,
    )
    return list(store.keyword_search(match_query, limit, **kwargs))


def _vector_search(
    store: Store,
    query_vector: np.ndarray,
    limit: int,
    path_prefix: str | None,
    kind: str | None = None,
    since_mtime_ns: int | None = None,
    module: str | None = None,
    week_range: tuple[int, int] | None = None,
) -> list[tuple[int, float]]:
    kwargs = _filter_kwargs(
        path_prefix=path_prefix,
        kind=kind,
        since_mtime_ns=since_mtime_ns,
        module=module,
        week_range=week_range,
    )
    return list(store.vector_search(query_vector, limit, **kwargs))


def _fold(word: str) -> str:
    """Lower-case *word* and drop diacritics, as the index tokenizer does."""
    decomposed = unicodedata.normalize("NFD", word.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _prefix_distances(left: str, right: str, limit: int) -> dict[int, int]:
    """Map ``cut`` to the edit distance between *left* and ``right[:cut]``.

    Only distances up to ``limit`` are reported, for the cuts that keep the
    characters both words start with.  An edit is an insertion, a deletion, a
    substitution or a swap of two neighbouring characters.

    The work grows with the length of the words, not with its square: a cell
    of the comparison table more than ``limit`` columns away from its row
    number is always beyond ``limit``, so only that band is filled in.
    """
    shared = 0
    for left_char, right_char in zip(left, right):
        if left_char != right_char:
            break
        shared += 1
    left = left[shared:]
    right = right[shared : shared + len(left) + limit]
    if len(left) > len(right) + limit:
        return {}

    # A row keeps the columns ``row - limit`` to ``row + limit``; ``slot`` is
    # the place of a column in that band.  Anything outside it is ``beyond``.
    width = 2 * limit + 1
    beyond = limit + 1
    before_previous = [beyond] * width
    previous = [beyond] * limit + list(range(limit + 1))
    for row, left_char in enumerate(left, start=1):
        current = [beyond] * width
        first = row - limit
        if first <= 0:
            current[-first] = row
            first = 1
        for column in range(first, min(len(right), row + limit) + 1):
            slot = column - row + limit
            right_char = right[column - 1]
            cost = previous[slot] + (left_char != right_char)
            if slot + 1 < width and previous[slot + 1] < cost:
                cost = previous[slot + 1] + 1
            if slot and current[slot - 1] < cost:
                cost = current[slot - 1] + 1
            if (
                row > 1
                and column > 1
                and before_previous[slot] < cost
                and left_char == right[column - 2]
                and left[row - 2] == right_char
            ):
                cost = before_previous[slot] + 1
            current[slot] = cost
        if min(current) > limit:
            return {}
        before_previous, previous = previous, current
    return {
        shared + column: edits
        for column, edits in enumerate(previous, start=len(left) - limit)
        if 0 <= column <= len(right) and edits <= limit
    }


def _edit_distance(left: str, right: str, limit: int) -> int:
    """Return the edit distance between two words, or ``limit + 1`` beyond it."""
    if abs(len(left) - len(right)) > limit:
        return limit + 1
    # What both words end with costs no edit, like what they start with.
    ending = 0
    for left_char, right_char in zip(reversed(left), reversed(right)):
        if left_char != right_char:
            break
        ending += 1
    if ending:
        left, right = left[:-ending], right[:-ending]
    return _prefix_distances(left, right, limit).get(len(right), limit + 1)


def _similar_stems(
    store: Store, word: str, max_edits: int, scan_limit: int
) -> list[tuple[str, int, int, list[int]]]:
    """Find index terms that *word* may be a misspelling of.

    Index terms are stems, so each one is compared with the leading part of
    *word* it would replace; one extra edit is tolerated there because
    stemming can rewrite the end of a word.  The scan walks outwards from the
    terms sharing the longest prefix with *word* and stops after
    ``scan_limit`` terms.  Returns ``(stem, chunk_id, edits, cuts)`` entries,
    longest and closest first, where ``cuts`` are the lengths of the leading
    parts of *word* that are ``edits`` away from the stem.
    """
    found: list[tuple[int, int, str, int, list[int]]] = []
    used = 0
    for shared in range(len(word), _TYPO_MIN_SHARED_PREFIX - 1, -1):
        if used >= scan_limit:
            break
        narrower = word[: shared + 1] if shared < len(word) else None
        terms = store.index_terms(word[:shared], scan_limit - used, skip_prefix=narrower)
        used += len(terms) + 1
        for stem, chunk_id in terms:
            if len(stem) < _TYPO_MIN_STEM_LENGTH:
                continue
            distances = _prefix_distances(stem, word, max_edits + 1)
            if distances:
                edits = min(distances.values())
                cuts = [cut for cut, distance in distances.items() if distance == edits]
                found.append((edits - len(stem), edits, stem, chunk_id, cuts))
    found.sort()
    return [(stem, chunk_id, edits, cuts) for _, edits, stem, chunk_id, cuts in found]


def _written_words(texts: Iterable[str], lead: str, limit: int) -> tuple[list[str], bool]:
    """Return the distinct words starting with *lead* near the start of *texts*.

    Words come back lower-cased and in reading order; ``lead`` is matched
    without regard to diacritics.  Only the first characters of each text are
    read and at most ``limit`` places are looked at.  The flag tells whether
    that limit ended the search early.
    """
    marks = f"[{_COMBINING_MARKS}]*"
    pattern = re.compile(
        marks.join(re.escape(char) for char in lead) + rf"[\w{_COMBINING_MARKS}]*"
    )
    words: dict[str, None] = {}
    for text in texts:
        decomposed = unicodedata.normalize("NFD", text[:_TYPO_CHUNK_CHARS].lower())
        clipped = len(text) > _TYPO_CHUNK_CHARS
        for match in pattern.finditer(decomposed):
            if limit <= 0:
                return list(words), True
            limit -= 1
            start = match.start()
            if start and _INSIDE_WORD_RE.match(decomposed, start - 1):
                continue
            if clipped and match.end() == len(decomposed):
                continue
            words[unicodedata.normalize("NFC", match.group())] = None
    return list(words), False


def _word_suggestions(
    store: Store, word: str, share: int
) -> tuple[list[tuple[str, int, bool]], bool]:
    """Return ``(spelling, edits, attested)`` corrections of *word*, best first.

    Every spelling returned matches at least one indexed chunk.  ``attested``
    tells whether it was seen written that way; the others only share a stem
    with indexed words.  Among equally close spellings, attested ones and
    those matching more chunks come first.  Spellings proven to match exactly
    the same chunks (inflections of one word) are reported once.

    ``share`` is the number of words the query's work budget is split
    between.  The flag tells whether the search for spellings as close as the
    best one was complete; when the budget ended it early, a rival may be
    missing.
    """
    max_edits = 2 if len(word) >= _TYPO_TWO_EDIT_LENGTH else 1
    stems = _similar_stems(store, word, max_edits, _TYPO_SCAN_LIMIT // share)

    # spelling -> (edits, -evidence): longer stems and words explain more.
    candidates: dict[str, tuple[int, int]] = {}

    def offer(spelling: str, edits: int, evidence: int) -> None:
        rank = (edits, -evidence)
        if rank < candidates.get(spelling, (max_edits + 1, 0)):
            candidates[spelling] = rank

    # A misspelt stem with the typed ending put back is the intended word.
    for stem, _, edits, cuts in stems:
        if 0 < edits <= max_edits:
            for cut in cuts:
                offer(stem + word[cut:], edits, len(stem))
    # That cannot repair a typo in the ending, and stems are not always
    # prefixes of the written word ("theori" for "theory"), so the words of a
    # few chunks holding the likeliest stems are compared as well.
    intact = [entry for entry in stems if entry[2] == 0][:1]
    altered = [entry for entry in stems if entry[2] > 0]
    sample_ids: dict[int, None] = {}
    for stem, chunk_id, _, _ in (intact + altered)[: max(1, _TYPO_SAMPLED_STEMS // share)]:
        sample_ids[chunk_id] = None
        sample_ids.update(dict.fromkeys(store.first_matches(f'"{stem}"', _TYPO_STEM_SAMPLES)))
    chunks = store.fetch_chunks(list(sample_ids))
    written, cut_short = _written_words(
        (chunks[chunk_id].text for chunk_id in sample_ids if chunk_id in chunks),
        word[:_TYPO_MIN_SHARED_PREFIX],
        _TYPO_MAX_OCCURRENCES // share,
    )
    comparisons = _TYPO_MAX_COMPARISONS // share
    for token in written:
        folded = token if token.isascii() else _fold(token)
        if not folded.isalpha() or abs(len(folded) - len(word)) > max_edits:
            continue
        if comparisons <= 0:
            cut_short = True
            break
        comparisons -= 1
        edits = _edit_distance(folded, word, max_edits)
        if 0 < edits <= max_edits:
            offer(token, edits, len(folded))

    ordered = sorted(candidates, key=lambda spelling: (candidates[spelling], spelling))
    probes = _TYPO_MAX_CANDIDATES // share
    seen = set(written)
    verified: list[tuple[int, bool, int, str, tuple[int, ...]]] = []
    for spelling in ordered[:probes]:
        matches = tuple(store.first_matches(f'"{spelling}"', _TYPO_FREQUENCY_PROBE + 1))
        if matches:
            verified.append(
                (candidates[spelling][0], spelling not in seen, -len(matches), spelling, matches)
            )
    verified.sort()

    options: list[tuple[str, int, bool]] = []
    families: set[tuple[int, ...]] = set()
    for edits, unseen, _, spelling, matches in verified:
        if len(matches) <= _TYPO_FREQUENCY_PROBE:
            if matches in families:
                continue
            families.add(matches)
        options.append((spelling, edits, not unseen))
    if options and len(ordered) > probes and candidates[ordered[probes]][0] <= options[0][1]:
        cut_short = True
    return options, not cut_short


def _spelling_suggestions(store: Store, query: str) -> tuple[tuple[str, ...], str | None]:
    """Suggest respellings of a query whose keyword search matched nothing.

    Returns ``(did_you_mean, correction)``.  ``correction`` is the first
    suggestion when it is safe to search without asking: every replaced word
    has exactly one spelling a single edit away, and that spelling was read
    from indexed text rather than inferred from a stem.
    """
    if not callable(getattr(store, "index_terms", None)) or not callable(
        getattr(store, "first_matches", None)
    ):
        return (), None

    unknown: list[re.Match[str]] = []
    for match in itertools.islice(_TOKEN_RE.finditer(query), _TYPO_MAX_QUERY_WORDS):
        if len(unknown) >= _TYPO_MAX_WORDS:
            break
        token = match.group()
        if len(token) > _TYPO_MAX_LENGTH:
            continue
        word = _fold(token)
        if not _TYPO_MIN_LENGTH <= len(word) <= _TYPO_MAX_LENGTH or not word.isalpha():
            continue
        if not store.first_matches(f'"{token}"', 1):
            unknown.append(match)

    replaced: list[tuple[re.Match[str], list[tuple[str, int, bool]], bool]] = []
    for match in unknown:
        options, complete = _word_suggestions(store, _fold(match.group()), len(unknown))
        if options:
            replaced.append((match, options, complete))
    if not replaced:
        return (), None

    def respell(choices: list[str]) -> str:
        parts: list[str] = []
        position = 0
        for (match, _, _), choice in zip(replaced, choices):
            parts.append(query[position : match.start()])
            parts.append(choice)
            position = match.end()
        parts.append(query[position:])
        return "".join(parts)

    def unambiguous(word: str, options: list[tuple[str, int, bool]], complete: bool) -> bool:
        _, edits, attested = options[0]
        rivals = [option for option in options[1:] if option[1] == edits]
        return (
            complete
            and attested
            and edits == 1
            and not rivals
            and len(word) >= _TYPO_AUTO_MIN_LENGTH
        )

    best = respell([options[0][0] for _, options, _ in replaced])
    suggestions = [best]
    if len(replaced) == 1:
        suggestions = [respell([spelling]) for spelling, _, _ in replaced[0][1]]
    safe = all(
        unambiguous(match.group(), options, complete) for match, options, complete in replaced
    )
    return tuple(suggestions[:_MAX_SUGGESTIONS]), best if safe else None


def _ranked_candidates(
    store: Store,
    mode: SearchMode,
    keyword_pairs: list[tuple[int, float]],
    query_vector: np.ndarray | None,
    limit: int,
    path_prefix: str | None,
    kind: str | None = None,
    since_mtime_ns: int | None = None,
    module: str | None = None,
    week_range: tuple[int, int] | None = None,
) -> tuple[
    list[tuple[int, float]],
    dict[int, tuple[int, float]],
    dict[int, tuple[int, float]],
    dict[int, float],
]:
    """Return candidates plus per-retriever rank/score metadata.

    ``keyword_pairs`` is the keyword retriever's answer (empty in vector
    mode).  Document filters (``path_prefix``, ``kind``, ``since_mtime_ns``,
    ``module``, ``week_range``) are forwarded to the store retrievers, which
    apply them before their limit, so they never need a deeper request.  Only
    a ``path_filter``, which the retrievers cannot apply, makes the Searcher
    ask again with a larger ``limit``.
    """
    vector_pairs: list[tuple[int, float]] = []

    if mode in ("vector", "hybrid"):
        assert query_vector is not None
        vector_pairs = _vector_search(
            store, query_vector, limit, path_prefix, kind, since_mtime_ns, module, week_range
        )

    keyword_info: dict[int, tuple[int, float]] = {}
    for rank, (raw_id, raw_score) in enumerate(keyword_pairs, start=1):
        chunk_id = int(raw_id)
        if chunk_id not in keyword_info:
            keyword_info[chunk_id] = (rank, float(raw_score))

    vector_info: dict[int, tuple[int, float]] = {}
    for rank, (raw_id, raw_score) in enumerate(vector_pairs, start=1):
        chunk_id = int(raw_id)
        if chunk_id not in vector_info:
            vector_info[chunk_id] = (rank, float(raw_score))

    if mode == "keyword":
        return (
            [(int(chunk_id), float(score)) for chunk_id, score in keyword_pairs],
            keyword_info,
            vector_info,
            {},
        )
    if mode == "vector":
        return (
            [(int(chunk_id), float(score)) for chunk_id, score in vector_pairs],
            keyword_info,
            vector_info,
            {},
        )

    keyword_rank = [int(chunk_id) for chunk_id, _ in keyword_pairs]
    vector_rank = [int(chunk_id) for chunk_id, _ in vector_pairs]
    fused = rrf([keyword_rank, vector_rank])
    rrf_scores = {chunk_id: float(score) for chunk_id, score in fused}
    return fused, keyword_info, vector_info, rrf_scores


def _cap_per_file(
    candidates: list[tuple[int, float]],
    chunks: dict[int, ChunkRow],
    per_file: int,
    k: int | None = None,
) -> list[tuple[int, float]]:
    counts: dict[str, int] = {}
    capped: list[tuple[int, float]] = []
    for chunk_id, score in candidates:
        chunk = chunks.get(chunk_id)
        if chunk is None:
            continue
        count = counts.get(chunk.path, 0)
        if count >= per_file:
            continue
        counts[chunk.path] = count + 1
        capped.append((chunk_id, score))
        if k is not None and len(capped) >= k:
            break
    return capped


def _decides_hits(
    candidates: list[tuple[int, float]],
    chunks: dict[int, ChunkRow],
    k: int,
    per_file: int,
    rerank: bool,
) -> bool:
    """Return whether these candidates settle the hits, whatever ranks below them.

    They do once the per-file cap already yields ``k`` hits.  Reranking
    reorders its whole pool, so there the pool has to be full instead.
    """
    if rerank:
        return len(candidates) >= _RERANK_CANDIDATES
    return len(_cap_per_file(candidates, chunks, per_file, k)) >= k


def _rerank_candidates(
    reranker: Reranker,
    query: str,
    candidates: list[tuple[int, float]],
    chunks: dict[int, ChunkRow],
) -> tuple[list[tuple[int, float]], dict[int, tuple[int, float]]]:
    selected = [
        (chunk_id, score)
        for chunk_id, score in candidates[:_RERANK_CANDIDATES]
        if chunk_id in chunks
    ]
    if not selected:
        return [], {}

    passages = [chunks[chunk_id].text for chunk_id, _ in selected]
    raw_scores = list(reranker.score(query, passages))
    if len(raw_scores) != len(selected):
        raise ValueError(
            f"reranker returned {len(raw_scores)} scores for {len(selected)} passages"
        )

    ranked = [
        (chunk_id, float(score), rank)
        for rank, ((chunk_id, _), score) in enumerate(zip(selected, raw_scores))
    ]
    ranked.sort(key=lambda item: (-item[1], item[2]))
    candidates_out = [(chunk_id, score) for chunk_id, score, _ in ranked]
    rerank_info = {
        chunk_id: (final_rank, score)
        for final_rank, (chunk_id, score, _) in enumerate(ranked, start=1)
    }
    return candidates_out, rerank_info


def _build_hits(
    candidates: list[tuple[int, float]],
    chunks: dict[int, ChunkRow],
    query: str,
    per_file: int,
    k: int,
    *,
    explain: bool = False,
    keyword_info: dict[int, tuple[int, float]] | None = None,
    vector_info: dict[int, tuple[int, float]] | None = None,
    rrf_scores: dict[int, float] | None = None,
    rerank_info: dict[int, tuple[int, float]] | None = None,
) -> list[Hit]:
    hits: list[Hit] = []
    for chunk_id, score in _cap_per_file(candidates, chunks, per_file, k):
        chunk = chunks[chunk_id]
        hit_explain: HitExplain | None = None
        if explain:
            kw = keyword_info.get(chunk_id) if keyword_info is not None else None
            vec = vector_info.get(chunk_id) if vector_info is not None else None
            rr = rerank_info.get(chunk_id) if rerank_info is not None else None
            hit_explain = HitExplain(
                keyword_rank=kw[0] if kw is not None else None,
                keyword_bm25=kw[1] if kw is not None else None,
                vector_rank=vec[0] if vec is not None else None,
                vector_distance=vec[1] if vec is not None else None,
                rrf_score=rrf_scores.get(chunk_id) if rrf_scores is not None else None,
                rerank_rank=rr[0] if rr is not None else None,
                rerank_score=rr[1] if rr is not None else None,
            )
        snip = make_snippet(chunk.text, query)
        hits.append(
            Hit(
                chunk_id=chunk.id,
                path=chunk.path,
                locator=chunk.locator,
                loc_start=chunk.loc_start,
                snippet=snip.text,
                score=float(score),
                kind=chunk.kind,
                explain=hit_explain,
                module=chunk.module,
                week=chunk.week,
                highlights=snip.highlights,
            )
        )
    return hits


class Searcher:
    """Run keyword, vector or hybrid retrieval against one store."""

    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        reranker: Reranker | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

    def search(
        self,
        query: str,
        k: int = 10,
        mode: SearchMode = "hybrid",
        per_file: int = 2,
        rerank: bool = False,
        path_prefix: str | None = None,
        *,
        explain: bool = False,
        kind: str | None = None,
        since_mtime_ns: int | None = None,
        module: str | None = None,
        week_range: tuple[int, int] | None = None,
        path_filter: Callable[[str], bool] | None = None,
    ) -> list[Hit]:
        """Return up to ``k`` hits, capped per file and optionally filtered."""
        extra: dict[str, Any] = {}
        if path_filter is not None:
            extra["path_filter"] = path_filter
        return self.get_hits(
            query,
            k=k,
            mode=mode,
            per_file=per_file,
            rerank=rerank,
            path_prefix=path_prefix,
            explain=explain,
            kind=kind,
            since_mtime_ns=since_mtime_ns,
            module=module,
            week_range=week_range,
            **extra,
        )

    def get_hits(
        self,
        query: str,
        k: int = 10,
        mode: SearchMode = "hybrid",
        per_file: int = 2,
        rerank: bool = False,
        path_prefix: str | None = None,
        *,
        explain: bool = False,
        kind: str | None = None,
        since_mtime_ns: int | None = None,
        module: str | None = None,
        week_range: tuple[int, int] | None = None,
        path_filter: Callable[[str], bool] | None = None,
    ) -> list[Hit]:
        """Pure retrieval entry point shared by the CLI and future ``pick``."""
        extra: dict[str, Any] = {}
        if path_filter is not None:
            extra["path_filter"] = path_filter
        return self.search_with_metadata(
            query,
            k=k,
            mode=mode,
            per_file=per_file,
            rerank=rerank,
            path_prefix=path_prefix,
            explain=explain,
            kind=kind,
            since_mtime_ns=since_mtime_ns,
            module=module,
            week_range=week_range,
            **extra,
        ).hits

    def search_with_metadata(
        self,
        query: str,
        k: int = 10,
        mode: SearchMode = "hybrid",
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
        path_filter: Callable[[str], bool] | None = None,
    ) -> SearchOutcome:
        """Run :meth:`get_hits` and also report spelling suggestions.

        Suggestions are looked up only when keyword retrieval matched nothing
        on a non-empty index.  With ``correct_typos`` (the default) a
        correction is searched in place of the typed words when it is the
        only spelling one edit away and it occurs in indexed text; the query
        vector is never recomputed for it.

        ``path_filter`` keeps only the chunks of files whose path it accepts.
        It applies to the candidates, before reranking and the per-file cap,
        and more candidates are requested until the accepted ones decide the
        hits or the index has no more: a file is never lost to how many
        rejected chunks rank above it.
        """
        if mode not in SEARCH_MODES:
            raise ValueError(
                f"unknown search mode {mode!r}; "
                "expected 'keyword', 'vector' or 'hybrid'"
            )
        if rerank and self.reranker is None:
            raise ValueError("rerank=True requires a reranker")
        kind_val, module_val, week_range_val = _validate_filters(
            self.store,
            kind=kind,
            since_mtime_ns=since_mtime_ns,
            module=module,
            week_range=week_range,
        )
        started = time.monotonic()
        if k <= 0 or per_file <= 0:
            log_event(
                _LOGGER,
                logging.DEBUG,
                "search.query",
                mode=mode,
                k=k,
                per_file=per_file,
                rerank=rerank,
                hits=0,
                elapsed_ms=0.0,
            )
            return SearchOutcome(hits=[])
        if not isinstance(query, str) or not query.strip():
            log_event(
                _LOGGER,
                logging.DEBUG,
                "search.query",
                mode=mode,
                k=k,
                per_file=per_file,
                rerank=rerank,
                hits=0,
                elapsed_ms=round((time.monotonic() - started) * 1000.0, 2),
            )
            return SearchOutcome(hits=[])
        if not _store_has_chunks(self.store):
            log_event(
                _LOGGER,
                logging.DEBUG,
                "search.query",
                mode=mode,
                k=k,
                per_file=per_file,
                rerank=rerank,
                hits=0,
                elapsed_ms=round((time.monotonic() - started) * 1000.0, 2),
            )
            return SearchOutcome(hits=[])

        prefix = _normalise_path_prefix(path_prefix)

        # Model work happens before the store snapshot: a slow query embedding
        # must not hold the read lock that writers need.
        query_vector = None
        if mode in ("vector", "hybrid"):
            query_vector = self.embedder.embed_query(query)

        match_query = fts_query(query) if mode in ("keyword", "hybrid") else ""
        if mode == "keyword" and not match_query:
            log_event(
                _LOGGER,
                logging.DEBUG,
                "search.query",
                mode=mode,
                k=k,
                per_file=per_file,
                rerank=rerank,
                hits=0,
                elapsed_ms=round((time.monotonic() - started) * 1000.0, 2),
            )
            return SearchOutcome(hits=[])

        limit = max(_MIN_CANDIDATES, _CANDIDATES_PER_K * k)
        filters = (prefix, kind_val, since_mtime_ns, module_val, week_range_val)
        did_you_mean: tuple[str, ...] = ()
        corrected_query: str | None = None

        with _snapshot(self.store):
            keyword_pairs: list[tuple[int, float]] = []
            if match_query:
                keyword_pairs = _keyword_search(self.store, match_query, limit, *filters)
                if not keyword_pairs:
                    did_you_mean, correction = _spelling_suggestions(self.store, query)
                    if correct_typos and correction is not None:
                        keyword_pairs = _keyword_search(
                            self.store, fts_query(correction), limit, *filters
                        )
                        if keyword_pairs:
                            corrected_query = correction
                            match_query = fts_query(correction)
            chunks: dict[int, ChunkRow] = {}
            while True:
                candidates, keyword_info, vector_info, rrf_scores = _ranked_candidates(
                    self.store,
                    mode,
                    keyword_pairs,
                    query_vector,
                    limit,
                    prefix,
                    kind_val,
                    since_mtime_ns,
                    module_val,
                    week_range_val,
                )
                chunks.update(
                    self.store.fetch_chunks(
                        [chunk_id for chunk_id, _ in candidates if chunk_id not in chunks]
                    )
                )
                selected = [
                    (chunk_id, score)
                    for chunk_id, score in candidates
                    if chunk_id in chunks
                    and (path_filter is None or path_filter(chunks[chunk_id].path))
                ]
                if path_filter is None or _decides_hits(selected, chunks, k, per_file, rerank):
                    break
                # A retriever that returned fewer than asked has no more.
                more_keyword = len(keyword_pairs) >= limit
                if not more_keyword and len(vector_info) < limit:
                    break
                limit *= _FILTER_CANDIDATE_GROWTH
                if more_keyword:
                    keyword_pairs = _keyword_search(
                        self.store, match_query, limit, *filters
                    )

        # Snippets and reranking follow the words that were actually matched.
        shown_query = corrected_query or query
        rerank_info: dict[int, tuple[int, float]] | None = None
        if rerank:
            assert self.reranker is not None
            selected, rerank_info = _rerank_candidates(
                self.reranker, shown_query, selected, chunks
            )

        hits = _build_hits(
            selected,
            chunks,
            shown_query,
            per_file,
            k,
            explain=explain,
            keyword_info=keyword_info,
            vector_info=vector_info,
            rrf_scores=rrf_scores,
            rerank_info=rerank_info,
        )
        log_event(
            _LOGGER,
            logging.DEBUG,
            "search.query",
            mode=mode,
            k=k,
            per_file=per_file,
            rerank=rerank,
            hits=len(hits),
            elapsed_ms=round((time.monotonic() - started) * 1000.0, 2),
        )
        return SearchOutcome(
            hits=hits, did_you_mean=did_you_mean, corrected_query=corrected_query
        )

    def similar(
        self,
        query_vectors: list[np.ndarray],
        *,
        k: int = 10,
        per_file: int = 1,
        path_prefix: str | None = None,
        kind: str | None = None,
        since_mtime_ns: int | None = None,
        exclude_path: str | None = None,
        module: str | None = None,
        week_range: tuple[int, int] | None = None,
        path_filter: Callable[[str], bool] | None = None,
    ) -> list[Hit]:
        """Return up to ``k`` chunks semantically similar to ``query_vectors``.

        ``path_filter`` keeps only the chunks of files whose path it accepts,
        before the per-file cap; more candidates are requested until the
        accepted ones fill the hits or the index has no more.
        """
        kind_val, module_val, week_range_val = _validate_filters(
            self.store,
            kind=kind,
            since_mtime_ns=since_mtime_ns,
            module=module,
            week_range=week_range,
        )
        started = time.monotonic()
        if k <= 0 or per_file <= 0 or not query_vectors or not _store_has_chunks(self.store):
            log_event(
                _LOGGER,
                logging.DEBUG,
                "search.similar",
                k=k,
                per_file=per_file,
                hits=0,
                elapsed_ms=0.0,
            )
            return []

        import numpy as np

        stacked = np.stack([np.asarray(vec, dtype=np.float32) for vec in query_vectors])
        centroid = np.mean(stacked, axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 0.0:
            centroid = centroid / norm

        prefix = _normalise_path_prefix(path_prefix)
        limit = max(_MIN_CANDIDATES, _CANDIDATES_PER_K * k)
        vec_kwargs = _filter_kwargs(
            path_prefix=prefix,
            kind=kind_val,
            since_mtime_ns=since_mtime_ns,
            exclude_path=exclude_path,
            module=module_val,
            week_range=week_range_val,
        )

        chunks: dict[int, ChunkRow] = {}
        with _snapshot(self.store):
            while True:
                vector_pairs = list(self.store.vector_search(centroid, limit, **vec_kwargs))
                chunks.update(
                    self.store.fetch_chunks(
                        [
                            int(chunk_id)
                            for chunk_id, _ in vector_pairs
                            if int(chunk_id) not in chunks
                        ]
                    )
                )
                scored = [
                    (int(chunk_id), 1.0 / (1.0 + max(0.0, float(dist))))
                    for chunk_id, dist in vector_pairs
                    if int(chunk_id) in chunks
                    and (path_filter is None or path_filter(chunks[int(chunk_id)].path))
                ]
                if (
                    path_filter is None
                    or _decides_hits(scored, chunks, k, per_file, rerank=False)
                    or len(vector_pairs) < limit
                ):
                    break
                limit *= _FILTER_CANDIDATE_GROWTH
        hits: list[Hit] = []
        for chunk_id, sim_score in _cap_per_file(scored, chunks, per_file, k):
            chunk = chunks[chunk_id]
            snip = make_snippet(chunk.text, "")
            hits.append(
                Hit(
                    chunk_id=chunk.id,
                    path=chunk.path,
                    locator=chunk.locator,
                    loc_start=chunk.loc_start,
                    snippet=snip.text,
                    score=float(sim_score),
                    kind=chunk.kind,
                    module=chunk.module,
                    week=chunk.week,
                    highlights=snip.highlights,
                )
            )
        log_event(
            _LOGGER,
            logging.DEBUG,
            "search.similar",
            k=k,
            per_file=per_file,
            hits=len(hits),
            elapsed_ms=round((time.monotonic() - started) * 1000.0, 2),
        )
        return hits


__all__ = [
    "SEARCH_MODES",
    "SearchMode",
    "SearchOutcome",
    "Searcher",
    "fts_query",
    "rrf",
]
