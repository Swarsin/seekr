"""Cross-course 'Appears in' spread grouping and formatting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .course import display_module
from .models import Hit
from .snippets import stem_terms

__all__ = [
    "SPREAD_CANDIDATES",
    "SPREAD_RELATIVE_MARGIN",
    "SpreadGroup",
    "compute_spread",
    "filter_spread_hits",
    "format_spread",
    "spread_to_dict",
]

SPREAD_CANDIDATES = 30

# Spread candidates must score within this fraction of the best candidate
# score (in the search mode's ranking direction) to count as relevant without
# a strong lexical match of the query.
SPREAD_RELATIVE_MARGIN = 0.05


@dataclass(frozen=True)
class SpreadGroup:
    """One ``(module, week)`` bucket of search hits for a topic."""

    module: str | None
    week: int | None
    first: bool
    chunk_ids: tuple[int, ...]


def _highlighted_terms(hit: Hit) -> set[str]:
    """Return the distinct stemmed query terms highlighted in ``hit``."""
    terms: set[str] = set()
    snippet = str(hit.snippet)
    for start, end in hit.highlights:
        terms.update(stem_terms(snippet[start:end]))
    return terms


def filter_spread_hits(spread_hits: Sequence[Hit], mode: str) -> list[Hit]:
    """Keep the spread candidates that are genuinely relevant to the query.

    A candidate survives when it matches enough of the query lexically or
    scores within ``SPREAD_RELATIVE_MARGIN`` of the best candidate score for
    *mode* (``keyword`` and ``vector`` rank lower scores first, ``hybrid``
    ranks higher scores first).  When any candidate matches several distinct
    query terms, a single incidental term mention is no longer enough on its
    own: such candidates must also score within the margin.  Appearing among
    the displayed top-``k`` hits never bypasses this check, so unrelated
    vector-tail hits never become spread chips.

    Root-level files without a module or a week are dropped first: they never
    form a spread group, so they must not set the best score or the lexical
    bar that categorised course hits are measured against.
    """
    spread_hits = [
        hit for hit in spread_hits if hit.module is not None or hit.week is not None
    ]
    if not spread_hits:
        return []

    lower_is_better = mode in ("keyword", "vector")
    scores = [float(hit.score) for hit in spread_hits]
    best = min(scores) if lower_is_better else max(scores)
    tolerance = SPREAD_RELATIVE_MARGIN * abs(best)
    matched_terms = [_highlighted_terms(hit) for hit in spread_hits]
    required_terms = 2 if any(len(terms) > 1 for terms in matched_terms) else 1

    kept: list[Hit] = []
    for hit, terms in zip(spread_hits, matched_terms):
        score = float(hit.score)
        within = score <= best + tolerance if lower_is_better else score >= best - tolerance
        if len(terms) >= required_terms or within:
            kept.append(hit)
    return kept


def compute_spread(hits: Sequence[Hit]) -> list[SpreadGroup]:
    """Group *hits* by ``(module, week)`` and mark the earliest week per module.

    Root-level files without a module or a week never form a group: next to
    categorised course hits they would only add a meaningless ``other: other``
    row, and when no categorised hit exists there is no course spread to
    summarise.
    """
    if not hits:
        return []

    grouped: dict[tuple[str | None, int | None], list[int]] = {}
    seen_ids: dict[tuple[str | None, int | None], set[int]] = {}
    min_week: dict[str, int] = {}

    for hit in hits:
        if hit.module is None and hit.week is None:
            continue
        key = (hit.module, hit.week)
        chunk_id = int(hit.chunk_id)
        if key not in grouped:
            grouped[key] = [chunk_id]
            seen_ids[key] = {chunk_id}
        elif chunk_id not in seen_ids[key]:
            seen_ids[key].add(chunk_id)
            grouped[key].append(chunk_id)
        if hit.module is not None and hit.week is not None:
            previous = min_week.get(hit.module)
            if previous is None or hit.week < previous:
                min_week[hit.module] = hit.week

    ordered_keys = sorted(
        grouped,
        key=lambda key: (
            key[0] is None,
            (key[0] or "").casefold(),
            key[0] or "",
            key[1] is None,
            key[1] if key[1] is not None else 0,
        ),
    )

    return [
        SpreadGroup(
            module=module,
            week=week,
            first=(
                module is not None
                and week is not None
                and week == min_week.get(module)
            ),
            chunk_ids=tuple(grouped[(module, week)]),
        )
        for module, week in ordered_keys
    ]


def spread_to_dict(group: SpreadGroup) -> dict[str, object]:
    """Serialise one :class:`SpreadGroup` to a JSON-friendly dictionary."""
    return {
        "module": group.module,
        "week": group.week,
        "first": group.first,
        "chunk_ids": list(group.chunk_ids),
    }


def format_spread(groups: Sequence[SpreadGroup]) -> str:
    """Format *groups* into one ``Appears in: ...`` line per module."""
    if not groups:
        return ""

    by_module: dict[str | None, list[SpreadGroup]] = {}
    for group in groups:
        by_module.setdefault(group.module, []).append(group)

    lines: list[str] = []
    for module, mod_groups in by_module.items():
        display = (display_module(module) or "other") if module is not None else "other"
        parts: list[str] = []
        for group in mod_groups:
            if group.week is None:
                parts.append("other")
            elif group.first:
                parts.append(f"Week {group.week} (first)")
            else:
                parts.append(f"Week {group.week}")
        lines.append(f"Appears in: {display}: {' · '.join(parts)}")
    return "\n".join(lines)
