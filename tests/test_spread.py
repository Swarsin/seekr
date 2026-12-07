"""Tests for cross-course 'Appears in' spread grouping and formatting."""

from __future__ import annotations

import unittest

from seekr.models import Hit
from seekr.spread import (
    SPREAD_CANDIDATES,
    SPREAD_RELATIVE_MARGIN,
    SpreadGroup,
    compute_spread,
    filter_spread_hits,
    format_spread,
    spread_to_dict,
)


def _hit(
    chunk_id: int,
    module: str | None,
    week: int | None,
    *,
    score: float | None = None,
    snippet: str = "topic match",
    highlights: tuple[tuple[int, int], ...] = (),
) -> Hit:
    return Hit(
        chunk_id=chunk_id,
        path=f"/course/{module or 'root'}/{week or 'other'}/{chunk_id}.md",
        locator="L1",
        loc_start=1.0,
        snippet=snippet,
        score=1.0 / max(1, chunk_id) if score is None else score,
        kind="markdown",
        module=module,
        week=week,
        highlights=highlights,
    )


class SpreadTests(unittest.TestCase):
    def test_spread_candidates_constant(self) -> None:
        self.assertEqual(SPREAD_CANDIDATES, 30)

    def test_relative_margin_constant(self) -> None:
        self.assertEqual(SPREAD_RELATIVE_MARGIN, 0.05)

    def test_groups_ordered_with_first_marked(self) -> None:
        hits = [
            _hit(1, "ml", 4),
            _hit(2, "ml", 2),
            _hit(3, "ds", 1),
            _hit(4, None, None),
            _hit(5, "ml", None),
        ]
        groups = compute_spread(hits)
        self.assertEqual(
            [(g.module, g.week, g.first) for g in groups],
            [
                ("ds", 1, True),
                ("ml", 2, True),
                ("ml", 4, False),
                ("ml", None, False),
            ],
        )
        self.assertEqual(groups[0].chunk_ids, (3,))
        self.assertEqual(groups[1].chunk_ids, (2,))
        self.assertEqual(groups[2].chunk_ids, (1,))
        self.assertEqual(groups[3].chunk_ids, (5,))

    def test_deduplicates_chunk_ids_and_orders_modules_case_insensitively(self) -> None:
        hits = [
            _hit(10, "Beta", 3),
            _hit(11, "alpha", 5),
            _hit(12, "alpha", 5),
            _hit(11, "alpha", 5),
            _hit(13, None, 2),
            _hit(14, None, 4),
        ]
        groups = compute_spread(hits)
        self.assertEqual(
            groups,
            [
                SpreadGroup(module="alpha", week=5, first=True, chunk_ids=(11, 12)),
                SpreadGroup(module="Beta", week=3, first=True, chunk_ids=(10,)),
                SpreadGroup(module=None, week=2, first=False, chunk_ids=(13,)),
                SpreadGroup(module=None, week=4, first=False, chunk_ids=(14,)),
            ],
        )

    def test_empty_hits_returns_empty(self) -> None:
        self.assertEqual(compute_spread([]), [])
        self.assertEqual(format_spread([]), "")

    def test_spread_to_dict_shape(self) -> None:
        group = SpreadGroup(module="ml", week=2, first=True, chunk_ids=(2, 9))
        self.assertEqual(
            spread_to_dict(group),
            {"module": "ml", "week": 2, "first": True, "chunk_ids": [2, 9]},
        )

    def test_format(self) -> None:
        groups = compute_spread(
            [
                _hit(1, "machine-learning", 4),
                _hit(2, "machine-learning", 2),
                _hit(3, "machine-learning", None),
                _hit(4, "4CCS1ML", 1),
                _hit(5, None, None),
            ]
        )
        formatted = format_spread(groups)
        expected = (
            "Appears in: 4CCS1ML: Week 1 (first)\n"
            "Appears in: machine learning: Week 2 (first) · Week 4 · other"
        )
        self.assertEqual(formatted, expected)
        self.assertIn("machine learning: Week 2 (first) · Week 4", formatted)
        self.assertNotIn("other: other", formatted)


class UncategorisedSpreadTests(unittest.TestCase):
    def test_root_hits_are_omitted_when_categorised_hits_exist(self) -> None:
        hits = [
            _hit(1, "ml", 4),
            _hit(2, "ds", 1),
            _hit(3, None, None),
            _hit(4, None, None),
        ]
        groups = compute_spread(hits)
        self.assertEqual(
            [(g.module, g.week, g.first) for g in groups],
            [("ds", 1, True), ("ml", 4, True)],
        )
        self.assertEqual(groups[0].chunk_ids, (2,))
        self.assertEqual(groups[1].chunk_ids, (1,))

    def test_only_root_hits_return_no_spread(self) -> None:
        groups = compute_spread([_hit(1, None, None), _hit(2, None, None)])
        self.assertEqual(groups, [])
        self.assertEqual(format_spread(groups), "")

    def test_format_never_emits_other_other(self) -> None:
        groups = compute_spread([_hit(1, "machine-learning", 2), _hit(2, None, None)])
        formatted = format_spread(groups)
        self.assertEqual(formatted, "Appears in: machine learning: Week 2 (first)")
        self.assertNotIn("other: other", formatted)

    def test_week_only_and_module_only_groups_survive(self) -> None:
        groups = compute_spread([_hit(1, None, 2), _hit(2, "ml", None), _hit(3, None, None)])
        self.assertEqual(
            [(g.module, g.week, g.first) for g in groups],
            [("ml", None, False), (None, 2, False)],
        )


class FilterSpreadHitsTests(unittest.TestCase):
    def test_unrelated_shown_hits_are_rejected(self) -> None:
        # A candidate that merely appears among the displayed top-k hits has
        # no lexical match and scores far below the top cluster.
        candidates = [
            _hit(1, "ml", 2, score=0.20),
            _hit(9, "ds", 1, score=0.95),
            _hit(7, "logic", 1, score=0.95),
        ]
        self.assertEqual(filter_spread_hits(candidates, "vector"), [candidates[0]])

    def test_keeps_lexical_matches_beyond_the_score_threshold(self) -> None:
        candidates = [
            _hit(1, "ml", 2, score=0.20),
            _hit(7, "ml", 4, score=0.90, highlights=((0, 5),)),
        ]
        self.assertEqual(filter_spread_hits(candidates, "vector"), candidates)

    def test_vector_tail_beyond_relative_margin_is_dropped(self) -> None:
        candidates = [
            _hit(1, "ml", 2, score=0.20),
            _hit(2, "ml", 3, score=0.208),
            _hit(3, "ds", 1, score=0.50),
        ]
        self.assertEqual(filter_spread_hits(candidates, "vector"), candidates[:2])

    def test_keyword_bm25_ranks_lower_is_better(self) -> None:
        candidates = [
            _hit(1, "ml", 2, score=-4.0),
            _hit(2, "ml", 3, score=-3.9),
            _hit(3, "ds", 1, score=-1.0),
        ]
        self.assertEqual(filter_spread_hits(candidates, "keyword"), candidates[:2])

    def test_hybrid_rrf_ranks_higher_is_better(self) -> None:
        candidates = [
            _hit(1, "ml", 2, score=0.032),
            _hit(2, "ml", 3, score=0.031),
            _hit(3, "ds", 1, score=0.010),
        ]
        self.assertEqual(filter_spread_hits(candidates, "hybrid"), candidates[:2])

    def test_multi_term_queries_drop_incidental_single_term_mentions(self) -> None:
        strong = _hit(
            1,
            "ml",
            2,
            score=0.032,
            snippet="bias variance",
            highlights=((0, 4), (5, 13)),
        )
        incidental = _hit(
            2,
            "ml",
            1,
            score=0.027,
            snippet="bias padding",
            highlights=((0, 4),),
        )
        close_to_top = _hit(
            3,
            "ml",
            3,
            score=0.031,
            snippet="bias padding",
            highlights=((0, 4),),
        )
        candidates = [strong, incidental, close_to_top]
        self.assertEqual(filter_spread_hits(candidates, "hybrid"), [strong, close_to_top])

    def test_single_term_queries_keep_single_term_appearances(self) -> None:
        top = _hit(1, "ml", 2, score=0.032)
        week1 = _hit(2, "ml", 1, score=0.010, highlights=((0, 5),))
        week3 = _hit(3, "ml", 3, score=0.010, highlights=((0, 5),))
        noise = _hit(4, "logic", 1, score=0.010)
        candidates = [top, week1, week3, noise]
        self.assertEqual(filter_spread_hits(candidates, "hybrid"), [top, week1, week3])

    def test_empty_candidates_return_no_spread(self) -> None:
        self.assertEqual(filter_spread_hits([], "vector"), [])

    def test_uncategorised_best_score_does_not_anchor_the_margin(self) -> None:
        # A root-level file (like SOURCES.md) scoring best must not set the
        # relative threshold that categorised course hits are measured against.
        root = _hit(1, None, None, score=0.10)
        week2 = _hit(2, "ml", 2, score=0.20)
        week3 = _hit(3, "ml", 3, score=0.205)
        tail = _hit(4, "ds", 1, score=0.60)
        candidates = [root, week2, week3, tail]
        self.assertEqual(filter_spread_hits(candidates, "vector"), [week2, week3])
        self.assertEqual(
            [(g.module, g.week) for g in compute_spread(filter_spread_hits(candidates, "vector"))],
            [("ml", 2), ("ml", 3)],
        )

    def test_uncategorised_terms_do_not_raise_the_lexical_bar(self) -> None:
        # A root-level file matching every query term must not force course
        # hits to match several terms when none of them do.
        root = _hit(
            1,
            None,
            None,
            score=0.032,
            snippet="bias variance",
            highlights=((0, 4), (5, 13)),
        )
        week1 = _hit(2, "ml", 1, score=0.016, snippet="variance", highlights=((0, 8),))
        week3 = _hit(3, "ml", 3, score=0.010, snippet="variance", highlights=((0, 8),))
        noise = _hit(4, "logic", 1, score=0.009)
        candidates = [root, week1, week3, noise]
        self.assertEqual(filter_spread_hits(candidates, "hybrid"), [week1, week3])

    def test_only_uncategorised_candidates_return_no_spread(self) -> None:
        candidates = [_hit(1, None, None, score=0.1), _hit(2, None, None, score=0.2)]
        self.assertEqual(filter_spread_hits(candidates, "vector"), [])


if __name__ == "__main__":
    unittest.main()
