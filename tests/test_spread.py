"""Tests for cross-course 'Appears in' spread grouping and formatting."""

from __future__ import annotations

import unittest

from seekr.models import Hit, HitExplain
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
    vector_distance: float | None = None,
) -> Hit:
    return Hit(
        chunk_id=chunk_id,
        path=f"/course/{module or 'root'}/{week or 'other'}/{chunk_id}.md",
        locator="L1",
        loc_start=1.0,
        snippet=snippet,
        score=1.0 / max(1, chunk_id) if score is None else score,
        kind="markdown",
        explain=(
            None if vector_distance is None else HitExplain(vector_distance=vector_distance)
        ),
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

    def test_hybrid_without_vector_distances_ranks_fused_scores(self) -> None:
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

    def test_root_best_score_anchors_the_margin(self) -> None:
        # A query matching only a root-level file (like SOURCES.md) must not
        # re-anchor the margin onto the unrelated course hits ranked below it.
        cases = (
            ("vector", 0.10, (0.50, 0.505, 0.51)),
            ("keyword", -4.0, (-1.0, -0.99, -0.98)),
            ("hybrid", 0.0328, (0.0161, 0.0159, 0.0156)),
        )
        for mode, root_score, tail_scores in cases:
            with self.subTest(mode=mode):
                root = _hit(
                    1,
                    None,
                    None,
                    score=root_score,
                    snippet="zettelkasten",
                    highlights=((0, 12),),
                )
                tail = [
                    _hit(2, "cooking", 1, score=tail_scores[0]),
                    _hit(3, "painting", 2, score=tail_scores[1]),
                    _hit(4, "fitness", 1, score=tail_scores[2]),
                ]
                self.assertEqual(filter_spread_hits([root, *tail], mode), [])

    def test_course_hits_near_a_root_best_score_survive(self) -> None:
        root = _hit(1, None, None, score=0.20)
        close = _hit(2, "ml", 2, score=0.205)
        tail = _hit(3, "ds", 1, score=0.60)
        self.assertEqual(filter_spread_hits([root, close, tail], "vector"), [close])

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


class StopwordSpreadTests(unittest.TestCase):
    def test_stopword_matches_are_not_lexical_evidence(self) -> None:
        # For "what is dijkstra" only the topic-bearing term is evidence.
        topic = _hit(
            1,
            "ds",
            3,
            score=0.0328,
            snippet="what is dijkstra",
            highlights=((0, 4), (5, 7), (8, 16)),
        )
        filler = [
            _hit(
                2,
                "ml",
                1,
                score=0.0290,
                snippet="what is a gradient",
                highlights=((0, 4), (5, 7)),
            ),
            _hit(
                3,
                "logic",
                1,
                score=0.0271,
                snippet="it is what it is",
                highlights=((3, 5), (6, 10), (14, 16)),
            ),
        ]
        self.assertEqual(filter_spread_hits([topic, *filler], "hybrid"), [topic])

    def test_stopwords_do_not_raise_the_lexical_bar(self) -> None:
        # Stopwords matched next to the topic term must not turn a
        # single-topic query into a multi-term one.
        top = _hit(
            1,
            "ds",
            3,
            score=0.0328,
            snippet="what is dijkstra",
            highlights=((0, 4), (5, 7), (8, 16)),
        )
        later = _hit(
            2,
            "ds",
            5,
            score=0.0150,
            snippet="dijkstra revisited",
            highlights=((0, 8),),
        )
        self.assertEqual(filter_spread_hits([top, later], "hybrid"), [top, later])

    def test_common_english_stopwords_are_ignored(self) -> None:
        stopwords = (
            "what", "is", "are", "the", "a", "an", "of", "in", "on", "to", "for",
            "and", "or", "how", "why", "when", "where", "who", "be", "was", "were",
            "with", "by", "from", "at", "this", "that", "it", "as", "do", "does",
            "can",
        )
        top = _hit(1, "ml", 2, score=0.20)
        for word in stopwords:
            with self.subTest(word=word):
                mention = _hit(
                    2,
                    "ds",
                    1,
                    score=0.90,
                    snippet=word,
                    highlights=((0, len(word)),),
                )
                self.assertEqual(filter_spread_hits([top, mention], "vector"), [top])

    def test_topic_terms_beside_stopwords_still_count(self) -> None:
        top = _hit(1, "ml", 2, score=0.20)
        mention = _hit(
            2,
            "ds",
            1,
            score=0.90,
            snippet="what is entropy",
            highlights=((0, 4), (5, 7), (8, 15)),
        )
        self.assertEqual(filter_spread_hits([top, mention], "vector"), [top, mention])


class HybridVectorDistanceTests(unittest.TestCase):
    def test_hybrid_compares_vector_distances_not_fused_ranks(self) -> None:
        # Stopword keyword matches lift an unrelated chunk to a fused score
        # just below the best one; only its vector distance tells it apart.
        top = _hit(1, "ml", 2, score=0.0328, vector_distance=0.40)
        close = _hit(2, "ml", 3, score=0.0161, vector_distance=0.41)
        inflated = _hit(
            3,
            "ds",
            1,
            score=0.0323,
            vector_distance=0.60,
            snippet="what is this",
            highlights=((0, 4), (5, 7), (8, 12)),
        )
        self.assertEqual(
            filter_spread_hits([top, close, inflated], "hybrid"), [top, close]
        )

    def test_hybrid_keyword_only_candidates_need_a_topic_match(self) -> None:
        top = _hit(1, "ml", 2, score=0.0328, vector_distance=0.40)
        matched = _hit(2, "ml", 4, score=0.0164, highlights=((0, 5),))
        unmatched = _hit(3, "ds", 1, score=0.0325)
        self.assertEqual(
            filter_spread_hits([top, matched, unmatched], "hybrid"), [top, matched]
        )

    def test_hybrid_root_vector_distance_anchors_the_margin(self) -> None:
        root = _hit(
            1,
            None,
            None,
            score=0.0328,
            vector_distance=0.30,
            snippet="zettelkasten",
            highlights=((0, 12),),
        )
        tail = [
            _hit(2, "cooking", 1, score=0.0161, vector_distance=0.50),
            _hit(3, "painting", 2, score=0.0159, vector_distance=0.505),
        ]
        self.assertEqual(filter_spread_hits([root, *tail], "hybrid"), [])


if __name__ == "__main__":
    unittest.main()
