"""Cross-course 'Appears in' spread grouping and formatting."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .course import display_module
from .models import Hit
from .snippets import stem_terms

__all__ = [
    "SPREAD_CANDIDATES",
    "SPREAD_RELATIVE_MARGIN",
    "SpreadGroup",
    "compute_spread",
    "extract_week_topics",
    "filter_spread_hits",
    "format_spread",
    "spread_to_dict",
]

SPREAD_CANDIDATES = 30

# Spread candidates must score within this fraction of the best candidate
# score to count as relevant without a lexical match of the query's topic.
SPREAD_RELATIVE_MARGIN = 0.05

# Function words and numerals carry no topic, so a passage matching only these
# is not about the query.  The last row is what the tokeniser leaves of
# contractions such as "what's" or "don't".  Highlights are matched on stems,
# so stopwords are recognised the same way.
_STOPWORD_STEMS = frozenset(
    stem_terms(
        "a about all also am an and any are as at be because been being between "
        "but by can could did do does doing for from had has have having he her "
        "here hers him his how i if in into is it its may me might must my no nor "
        "not of on or our ours shall she should so some such than that the their "
        "theirs them then there these they this those to too us was we were what "
        "when where which while who whom whose why will with would you your yours "
        "one two three four five six seven eight nine ten "
        "d ll m re s t ve"
    )
)


@dataclass(frozen=True)
class SpreadGroup:
    """One ``(module, week)`` bucket of search hits for a topic."""

    module: str | None
    week: int | None
    first: bool
    chunk_ids: tuple[int, ...]


def _matched_terms(hit: Hit) -> set[str]:
    """Return the distinct topic-bearing query terms highlighted in ``hit``."""
    terms: set[str] = set()
    snippet = str(hit.snippet)
    for start, end in hit.highlights:
        terms.update(stem_terms(snippet[start:end]))
    return terms - _STOPWORD_STEMS


def _closeness_scores(hits: Sequence[Hit], mode: str) -> list[float | None]:
    """Return one lower-is-better relevance score per hit, ``None`` without one.

    ``keyword`` (BM25) and ``vector`` (distance) scores already rank lower
    first.  A ``hybrid`` score is a reciprocal-rank fusion: it only encodes
    rank positions, and keyword matches on stopwords inflate it.  Hybrid hits
    are therefore compared on the vector distance in their explain data, and a
    hit found by keyword alone has no score.  When no hit carries a vector
    distance the fused score is used, negated to rank lower first.
    """
    if mode != "hybrid":
        return [float(hit.score) for hit in hits]
    distances = [
        None if hit.explain is None else hit.explain.vector_distance for hit in hits
    ]
    if any(distance is not None for distance in distances):
        return distances
    return [-float(hit.score) for hit in hits]


def filter_spread_hits(spread_hits: Sequence[Hit], mode: str) -> list[Hit]:
    """Keep the course candidates that are genuinely relevant to the query.

    A candidate is relevant on either kind of evidence:

    * lexical -- its snippet highlights topic-bearing query terms; stopwords
      such as ``what`` or ``is`` never count.  When any course candidate
      matches several distinct terms, a single incidental mention is no longer
      enough on its own.
    * score -- it scores within ``SPREAD_RELATIVE_MARGIN`` of the best
      candidate for *mode* (see :func:`_closeness_scores`).

    Appearing among the displayed top-``k`` hits is not evidence, so unrelated
    vector-tail hits never become spread chips.

    Root-level files without a module or a week never form a spread group and
    are not returned, but they still take part in the best score: when the
    query only matches such a file, the unrelated course candidates ranked far
    below it must not pass as the top cluster.  They do not raise the lexical
    bar, so course candidates that mention the topic survive next to a
    root-level file that matches every query term.
    """
    if not spread_hits:
        return []

    scores = _closeness_scores(spread_hits, mode)
    best = min(score for score in scores if score is not None)
    limit = best + SPREAD_RELATIVE_MARGIN * abs(best)

    course = [
        (hit, score)
        for hit, score in zip(spread_hits, scores)
        if hit.module is not None or hit.week is not None
    ]
    matched_terms = [_matched_terms(hit) for hit, _ in course]
    required_terms = 2 if any(len(terms) > 1 for terms in matched_terms) else 1

    return [
        hit
        for (hit, score), terms in zip(course, matched_terms)
        if len(terms) >= required_terms or (score is not None and score <= limit)
    ]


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


_TOPIC_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_MIN_TOPIC_TOKEN_LEN = 3

# Common English function words excluded from TF-IDF weekly topic extraction.
_TOPIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "above", "across", "after", "again", "against", "all",
        "almost", "alone", "along", "already", "also", "although", "always",
        "among", "and", "another", "any", "anybody", "anyone", "anything",
        "anywhere", "are", "aren", "around", "because", "been", "before",
        "behind", "being", "below", "beneath", "beside", "between", "beyond",
        "both", "but", "can", "cannot", "could", "couldn", "did", "didn",
        "does", "doesn", "doing", "don", "done", "down", "during", "each",
        "either", "else", "enough", "etc", "even", "ever", "every",
        "everybody", "everyone", "everything", "few", "for", "from",
        "further", "get", "gets", "getting", "got", "had", "hadn", "has",
        "hasn", "have", "haven", "having", "her", "here", "hers", "herself",
        "him", "himself", "his", "how", "however", "into", "isn", "its",
        "itself", "just", "least", "less", "let", "like", "likely", "made",
        "make", "makes", "making", "many", "may", "might", "more", "most",
        "mostly", "much", "must", "myself", "near", "neither", "never",
        "next", "none", "nor", "not", "nothing", "now", "off", "often",
        "once", "one", "only", "onto", "other", "others", "otherwise",
        "our", "ours", "ourselves", "out", "over", "own", "per", "perhaps",
        "please", "quite", "rather", "really", "said", "same", "say",
        "says", "see", "seem", "seemed", "seeming", "seems", "seen",
        "several", "shall", "she", "should", "shouldn", "show", "shown",
        "since", "some", "somebody", "someone", "something", "sometimes",
        "somewhere", "still", "such", "take", "taken", "than", "that",
        "the", "their", "theirs", "them", "themselves", "then", "thence",
        "there", "thereafter", "thereby", "therefore", "therein", "thereof",
        "these", "they", "this", "those", "though", "through", "throughout",
        "thru", "thus", "too", "toward", "towards", "under", "unless",
        "until", "unto", "upon", "use", "used", "using", "various", "very",
        "via", "was", "wasn", "way", "well", "were", "weren", "what",
        "whatever", "when", "whence", "whenever", "where", "whereafter",
        "whereas", "whereby", "wherein", "whereupon", "wherever", "whether",
        "which", "while", "whither", "who", "whoever", "whole", "whom",
        "whose", "why", "will", "with", "within", "without", "won",
        "would", "wouldn", "yes", "yet", "you", "your", "yours", "yourself",
        "yourselves", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten",
    }
)


def _topic_tokens(text: str) -> list[str]:
    """Return casefolded alphabetic tokens of length >= 3 excluding stopwords."""
    tokens: list[str] = []
    for match in _TOPIC_TOKEN_RE.finditer(text):
        token = match.group(0).casefold()
        if (
            len(token) < _MIN_TOPIC_TOKEN_LEN
            or token in _TOPIC_STOPWORDS
            or not any(ch.isalpha() for ch in token)
        ):
            continue
        tokens.append(token)
    return tokens


def _resolve_topic_module(conn: Any, module: str) -> str | None:
    """Match *module* against indexed module names (exact raw first, then display)."""
    if not module:
        return None
    rows = conn.execute(
        "SELECT DISTINCT module FROM documents WHERE module IS NOT NULL"
    ).fetchall()
    known = [str(row[0]) for row in rows]
    if not known:
        return None
    for candidate in known:
        if candidate == module:
            return candidate
    if module != module.strip():
        return None
    needle = display_module(module).casefold()
    if not needle:
        return None
    matches = [
        candidate
        for candidate in known
        if display_module(candidate).casefold() == needle
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def extract_week_topics(
    store: Any,
    *,
    module: str | None = None,
    top_k: int = 8,
) -> list[dict[str, object]]:
    """Compute top distinctive TF-IDF key terms per ``(module, week)`` bucket.

    Reads indexed chunks directly from *store* without mutating the database or
    loading any model.  Documents without a ``module`` label are omitted.
    """
    with store._lock:
        conn = store._connection()
        resolved_module: str | None = None
        if module is not None and module != "":
            resolved_module = _resolve_topic_module(conn, module)
            if resolved_module is None:
                return []
        if resolved_module is not None:
            rows = conn.execute(
                """
                SELECT d.module, d.week, d.id, c.text
                FROM documents AS d
                LEFT JOIN chunks AS c ON c.doc_id = d.id
                WHERE d.module = ?
                """,
                (resolved_module,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT d.module, d.week, d.id, c.text
                FROM documents AS d
                LEFT JOIN chunks AS c ON c.doc_id = d.id
                WHERE d.module IS NOT NULL
                """
            ).fetchall()

    if not rows:
        return []

    doc_ids_by_bucket: dict[tuple[str, int | None], set[int]] = {}
    counts_by_bucket: dict[tuple[str, int | None], Counter[str]] = {}
    for raw_module, raw_week, doc_id, chunk_text in rows:
        key = (str(raw_module), int(raw_week) if raw_week is not None else None)
        doc_ids_by_bucket.setdefault(key, set()).add(int(doc_id))
        bucket_counts = counts_by_bucket.setdefault(key, Counter())
        if isinstance(chunk_text, str) and chunk_text:
            bucket_counts.update(_topic_tokens(chunk_text))

    df: Counter[str] = Counter()
    non_empty_buckets = 0
    for bucket_counts in counts_by_bucket.values():
        if bucket_counts:
            non_empty_buckets += 1
            df.update(bucket_counts.keys())

    ordered_keys = sorted(
        doc_ids_by_bucket,
        key=lambda key: (
            key[0].casefold(),
            key[0],
            key[1] is None,
            key[1] if key[1] is not None else 0,
        ),
    )

    limit = max(0, int(top_k))
    results: list[dict[str, object]] = []
    for key in ordered_keys:
        mod_name, week_num = key
        bucket_counts = counts_by_bucket[key]
        if limit == 0 or not bucket_counts:
            terms: list[str] = []
        else:
            distinctive: list[tuple[float, int, str]] = []
            universal: list[tuple[float, int, str]] = []
            for term, count in bucket_counts.items():
                tf = 1.0 + math.log(count)
                if non_empty_buckets > 1:
                    idf = math.log(non_empty_buckets / df[term])
                else:
                    idf = 1.0
                entry = (-(tf * idf), -count, term)
                if idf > 0.0:
                    distinctive.append(entry)
                else:
                    universal.append(entry)
            ranked = distinctive if distinctive else universal
            ranked.sort()
            terms = [term for _, _, term in ranked[:limit]]
        results.append(
            {
                "module": mod_name,
                "week": week_num,
                "doc_count": len(doc_ids_by_bucket[key]),
                "terms": terms,
            }
        )
    return results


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
