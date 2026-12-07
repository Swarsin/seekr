"""Tests for keyword query backoff and typo-tolerant query handling.

Keyword retrieval answers in tiers, each in BM25 order: chunks containing
every content term, then chunks containing any content term that is not too
frequent to rank by.  Chunks that match only function words or frequent terms
(found in at least half of the chunks of a small index, or a third of a large
one) fill leftover slots from a bounded read, so the largest posting lists are
never ranked.  All tiers of one search read the same snapshot of the index.
When a keyword query matches nothing, the searcher looks for a close spelling
in the index vocabulary; tokens too long to be words are left alone.

Everything here runs on the stdlib SQLite FTS5 build with a stand-in vector
table, except the hybrid test, which needs numpy and sqlite-vec.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import itertools
import math
import random
import sqlite3
import tempfile
import time
import unittest
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import seekr.search as search_module
from _platform import use_posix_stored_paths
from seekr.models import ChunkSpec, Hit, HitExplain, text_sha
from seekr.search import Searcher, SearchOutcome, fts_query
from seekr.store import ChunkRow, Store, StoredChunk


def _has_fts5() -> bool:
    conn = sqlite3.connect(":memory:")
    try:
        options = [row[0] for row in conn.execute("PRAGMA compile_options")]
    finally:
        conn.close()
    return "ENABLE_FTS5" in options


_HAS_FTS5 = _has_fts5()
_HAS_NUMPY = importlib.util.find_spec("numpy") is not None
_HAS_SQLITE_VEC = importlib.util.find_spec("sqlite_vec") is not None

_PLAIN_RANKED_SQL = (
    "SELECT rowid, bm25(chunks_fts) AS score FROM chunks_fts "
    "WHERE chunks_fts MATCH ? ORDER BY score ASC, rowid ASC LIMIT ?"
)

ADVERSARIAL_QUERIES = (
    "NOT",
    "NEAR",
    "AND",
    "OR",
    "NOT NEAR",
    "AND OR NOT",
    "alpha NOT beta",
    "alpha AND",
    "OR OR OR",
    'NEAR("alpha" "beta", 5)',
    "NEAR(alpha beta)",
    "alpha NEAR/3 beta",
    '"',
    '""',
    '"unterminated alpha',
    'say "hello" there',
    "it's",
    "alpha/beta",
    "/usr/local/alpha",
    "C:\\notes\\alpha.md",
    "text:alpha",
    "nosuchcolumn:alpha",
    "alpha: beta",
    "::",
    "alpha*",
    "^alpha",
    "-alpha",
    "+alpha +beta",
    "(alpha",
    "alpha)",
    "{alpha beta}",
    "alpha AND (beta OR",
    "_",
    "__ _",
    "alpha_beta",
    "a.b,c;d",
    "\x00alpha",
    "alpha\nbeta\tgamma",
    "naïve café",
    "日本語 alpha",
    "alpha \U0001f600",
    "alpha " * 200,
)


class _BytesVector:
    """Minimal stand-in for a float32 vector when only keyword paths are used."""

    def __init__(self, payload: bytes = b"\x00" * 8) -> None:
        self.payload = payload

    def tobytes(self) -> bytes:
        return self.payload


@contextlib.contextmanager
def _fake_vector_backend():
    """Give the Store a plain vec table so stdlib FTS tests need no sqlite-vec."""

    def create_table(conn: sqlite3.Connection, dim: int) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks_vec ("
            "rowid INTEGER PRIMARY KEY, embedding BLOB NOT NULL)"
        )

    def serialize(vector: _BytesVector) -> bytes:
        return vector.tobytes()

    with (
        mock.patch("seekr.store._load_vector_extension", lambda conn: None),
        mock.patch("seekr.store._create_vector_table", create_table),
        mock.patch("seekr.store._serialize_vector", serialize),
    ):
        yield


class _KeywordOnlyEmbedder:
    model_name = "keyword-only"
    dim = 8

    def embed_documents(self, texts: list[str]) -> Any:
        raise AssertionError("search must not embed documents")

    def embed_query(self, text: str) -> Any:
        raise AssertionError("keyword-only search must not embed the query")


class _RecordingConnection:
    """Forward to a real connection while remembering executed statements."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.statements: list[tuple[str, tuple[Any, ...]]] = []

    def execute(self, sql: str, parameters: Any = ()) -> sqlite3.Cursor:
        self.statements.append((" ".join(sql.split()), tuple(parameters)))
        return self._conn.execute(sql, parameters)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def ranked_matches(self) -> list[str]:
        """Return the MATCH expression of every BM25-ordered statement."""
        return [
            str(parameters[0])
            for sql, parameters in self.statements
            if "bm25(chunks_fts)" in sql and "ORDER BY" in sql
        ]

    def counted_matches(self) -> list[str]:
        """Return the MATCH expression of every match-counting statement."""
        return [
            str(parameters[0])
            for sql, parameters in self.statements
            if "count(*)" in sql and "MATCH" in sql
        ]

    def exact_counts(self) -> list[str]:
        """Return the MATCH expression of every count that can reach half the index."""
        return [
            str(parameters[0])
            for sql, parameters in self.statements
            if "count(*)" in sql and "MATCH" in sql and "rowid <=" not in sql
        ]


class _FinishedRows:
    """The rows of a statement that has already run to its end."""

    def __init__(self, rows: list[Any]) -> None:
        self._rows = iter(rows)

    def __iter__(self) -> Iterator[Any]:
        return self._rows

    def fetchone(self) -> Any:
        return next(self._rows, None)

    def fetchall(self) -> list[Any]:
        return list(self._rows)


class _InterruptedConnection:
    """Forward to a real connection and step in once, after a chosen statement.

    The first statement containing ``marker`` is read to its end before
    ``action`` runs, so the action falls between two statements, the way a
    write from another process does.  Rows returned by ``action`` replace the
    statement's own.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        marker: str,
        action: Callable[[], list[Any] | None],
    ) -> None:
        self._conn = conn
        self._marker = marker
        self._action: Callable[[], list[Any] | None] | None = action

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        cursor = self._conn.execute(sql, parameters)
        if self._action is None or self._marker not in " ".join(sql.split()):
            return cursor
        rows = cursor.fetchall()
        cursor.close()
        action, self._action = self._action, None
        replaced = action()
        return _FinishedRows(rows if replaced is None else replaced)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def _plain_distance(left: str, right: str) -> int:
    """Optimal-string-alignment distance from the textbook table, no shortcuts."""
    table = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for row in range(len(left) + 1):
        table[row][0] = row
    for column in range(len(right) + 1):
        table[0][column] = column
    for row in range(1, len(left) + 1):
        for column in range(1, len(right) + 1):
            cost = min(
                table[row - 1][column] + 1,
                table[row][column - 1] + 1,
                table[row - 1][column - 1] + (left[row - 1] != right[column - 1]),
            )
            if (
                row > 1
                and column > 1
                and left[row - 1] == right[column - 2]
                and left[row - 2] == right[column - 1]
            ):
                cost = min(cost, table[row - 2][column - 2] + 1)
            table[row][column] = cost
    return table[-1][-1]


@unittest.skipUnless(_HAS_FTS5, "SQLite was not built with FTS5")
class _FtsStoreTestCase(unittest.TestCase):
    def setUp(self) -> None:
        use_posix_stored_paths(self)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "index.db"
        self._fake_backend = _fake_vector_backend()
        self._fake_backend.__enter__()
        self.addCleanup(self._fake_backend.__exit__, None, None, None)
        self.store = Store(self.db_path, "test/model", 8)
        self.addCleanup(self.store.close)
        self._documents = 0

    def add(self, *texts: str, path: str | None = None) -> None:
        """Store each text as one chunk of a new document."""
        self._documents += 1
        doc_path = path or f"/notes/doc{self._documents:04d}.md"
        doc_id = self.store.upsert_document(doc_path, 1, 1, "a" * 64, "text")
        self.store.replace_chunks(
            doc_id,
            [
                StoredChunk(
                    spec=ChunkSpec(text=text, locator="", loc_start=0.0),
                    text_sha=text_sha(text),
                    vector=_BytesVector(),
                )
                for text in texts
            ],
        )

    def add_noise(self, count: int) -> None:
        """Add unrelated chunks so the terms under test stay rare."""
        for index in range(count):
            self.add(f"unrelated filler passage number{index}")

    def texts(self, pairs: list[tuple[int, float]]) -> list[str]:
        chunks = self.store.fetch_chunks([chunk_id for chunk_id, _ in pairs])
        return [chunks[chunk_id].text for chunk_id, _ in pairs]

    def plain(self, match_query: str, limit: int) -> list[tuple[int, float]]:
        """Rank ``match_query`` with one unmodified FTS5 statement."""
        rows = self.store._conn.execute(_PLAIN_RANKED_SQL, (match_query, limit))
        return [(int(chunk_id), float(score)) for chunk_id, score in rows]

    def _tiers(self, strict_query: str, any_query: str) -> list[tuple[int, float]]:
        """All-term matches in BM25 order, then the other matches in BM25 order."""
        strict = self.plain(strict_query, 5000)
        strict_ids = {chunk_id for chunk_id, _ in strict}
        partial = [pair for pair in self.plain(any_query, 5000) if pair[0] not in strict_ids]
        return strict + partial

    def add_large_corpus(self, extra: dict[str, Any]) -> None:
        """Add 1,200 chunks; ``extra`` maps a word to the chunk numbers holding it."""
        texts = []
        for index in range(1200):
            words = [f"filler{index}"]
            words.extend(word for word, where in extra.items() if where(index))
            texts.append(" ".join(words))
        self.add(*texts)

    def record(self) -> _RecordingConnection:
        recording = _RecordingConnection(self.store._conn)
        self.store._conn = recording  # type: ignore[assignment]
        self.addCleanup(setattr, self.store, "_conn", recording._conn)
        return recording

    def interrupt(self, marker: str, action: Callable[[], list[Any] | None]) -> None:
        """Run ``action`` once, right after the first statement holding ``marker``."""
        real = self.store._conn
        self.store._conn = _InterruptedConnection(real, marker, action)  # type: ignore[assignment]
        self.addCleanup(setattr, self.store, "_conn", real)

    def searcher(self) -> Searcher:
        return Searcher(self.store, _KeywordOnlyEmbedder())


class AllTermPreferenceTests(_FtsStoreTestCase):
    def _add_alpha_beta_corpus(self) -> None:
        padding = " ".join(f"pad{index}" for index in range(40))
        for index in range(4):
            self.add(f"alpha beta both{index} {padding}")
        for index in range(3):
            self.add(f"alpha alpha alpha alpha only{index}")
        for index in range(2):
            self.add(f"beta beta beta single{index}")
        self.add_noise(12)

    def test_all_term_matches_fill_the_limit_before_partial_matches(self) -> None:
        self._add_alpha_beta_corpus()
        match_query = fts_query("alpha beta")

        # Premise: plain any-term BM25 ranks short single-term chunks first.
        plain_texts = self.texts(self.plain(match_query, 4))
        self.assertTrue(all("both" not in text for text in plain_texts), plain_texts)

        hits = self.store.keyword_search(match_query, 4)

        self.assertEqual(len(hits), 4)
        for text in self.texts(hits):
            self.assertIn("alpha", text)
            self.assertIn("beta", text)
        self.assertEqual([score for _, score in hits], sorted(score for _, score in hits))

    def test_all_term_preference_needs_one_ranked_statement(self) -> None:
        self._add_alpha_beta_corpus()
        recording = self.record()

        self.store.keyword_search(fts_query("alpha beta"), 4)

        self.assertEqual(recording.ranked_matches(), ['"alpha" AND "beta"'])

    def test_backs_off_to_any_term_matches_when_all_term_matches_are_scarce(self) -> None:
        self._add_alpha_beta_corpus()
        match_query = fts_query("alpha beta")

        hits = self.store.keyword_search(match_query, 50)

        texts = self.texts(hits)
        self.assertEqual(len(hits), 9)
        self.assertEqual(sum("both" in text for text in texts), 4)
        self.assertEqual(sum("only" in text for text in texts), 3)
        self.assertEqual(sum("single" in text for text in texts), 2)

    def test_backoff_is_deduplicated_and_keeps_each_tier_in_bm25_order(self) -> None:
        self._add_alpha_beta_corpus()
        match_query = fts_query("alpha beta")

        hits = self.store.keyword_search(match_query, 50)

        ids = [chunk_id for chunk_id, _ in hits]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(hits, self._tiers('"alpha" AND "beta"', match_query))
        for tier in (hits[:4], hits[4:]):
            self.assertEqual(tier, sorted(tier, key=lambda pair: (pair[1], pair[0])))
        self.assertTrue(all("both" in text for text in self.texts(hits[:4])))

    def test_partial_matches_never_displace_all_term_matches(self) -> None:
        self._add_alpha_beta_corpus()
        match_query = fts_query("alpha beta")
        tiers = self._tiers('"alpha" AND "beta"', match_query)

        # Premise: plain any-term BM25 would fill six slots without all four
        # all-term chunks.
        plain_texts = self.texts(self.plain(match_query, 6))
        self.assertLess(sum("both" in text for text in plain_texts), 4)

        for limit in range(1, len(tiers) + 2):
            with self.subTest(limit=limit):
                hits = self.store.keyword_search(match_query, limit)
                self.assertEqual(hits, tiers[:limit])

    def test_repeated_query_terms_keep_their_plain_scores(self) -> None:
        self._add_alpha_beta_corpus()
        match_query = fts_query("alpha beta alpha")

        hits = self.store.keyword_search(match_query, 50)

        self.assertEqual(hits, self._tiers('"alpha" AND "beta" AND "alpha"', match_query))

    def test_single_term_query_is_one_exact_statement(self) -> None:
        self._add_alpha_beta_corpus()
        expected = self.plain('"alpha"', 50)
        recording = self.record()

        hits = self.store.keyword_search(fts_query("alpha"), 50)

        self.assertEqual(hits, expected)
        self.assertEqual(recording.ranked_matches(), ['"alpha"'])
        self.assertEqual(len(recording.statements), 1)

    def test_hand_written_match_expressions_run_unchanged(self) -> None:
        self._add_alpha_beta_corpus()
        for match_query in (
            "alpha OR beta",
            '"alpha" AND "beta"',
            '"alpha" NOT "beta"',
            'NEAR("alpha" "beta", 4)',
            '"alpha beta"',
            "alph*",
        ):
            with self.subTest(match_query=match_query):
                expected = self.plain(match_query, 50)
                recording = _RecordingConnection(self.store._conn)
                self.store._conn = recording  # type: ignore[assignment]
                try:
                    hits = self.store.keyword_search(match_query, 50)
                finally:
                    self.store._conn = recording._conn

                self.assertEqual(hits, expected)
                self.assertEqual(recording.ranked_matches(), [match_query])

    def test_document_filters_apply_to_every_tier(self) -> None:
        padding = " ".join(f"pad{index}" for index in range(40))
        for index in range(3):
            self.add(f"alpha beta inside{index} {padding}", path=f"/notes/in{index}.md")
        for index in range(3):
            self.add(f"alpha beta outside{index}", path=f"/other/out{index}.md")
        self.add("alpha alpha alpha partial", path="/notes/partial.md")
        self.add_noise(12)
        match_query = fts_query("alpha beta")

        strict = self.store.keyword_search(match_query, 3, path_prefix="/notes")
        relaxed = self.store.keyword_search(match_query, 50, path_prefix="/notes")

        self.assertEqual(sorted(self.texts(strict)), sorted(
            f"alpha beta inside{index} {padding}" for index in range(3)
        ))
        relaxed_texts = self.texts(relaxed)
        self.assertEqual(len(relaxed_texts), 4)
        self.assertTrue(all("outside" not in text for text in relaxed_texts))
        self.assertIn("alpha alpha alpha partial", relaxed_texts)

    def test_non_positive_limit_and_blank_queries_return_nothing(self) -> None:
        self._add_alpha_beta_corpus()

        self.assertEqual(self.store.keyword_search(fts_query("alpha beta"), 0), [])
        self.assertEqual(self.store.keyword_search(fts_query("alpha beta"), -3), [])
        self.assertEqual(self.store.keyword_search("  ", 5), [])


class ContentTermTests(_FtsStoreTestCase):
    def test_zero_weight_terms_are_left_out_of_any_term_ranking(self) -> None:
        for index in range(6):
            self.add(f"common needle haystack both{index}")
        for index in range(6):
            self.add(f"common needle alone{index}")
        for index in range(18):
            self.add(f"common unrelated passage{index}")
        match_query = fts_query("common needle haystack")
        expected = self.plain(match_query, 8)
        recording = self.record()

        hits = self.store.keyword_search(match_query, 8)

        self.assertEqual([chunk_id for chunk_id, _ in hits], [c for c, _ in expected])
        for (_, score), (_, plain_score) in zip(hits, expected):
            self.assertTrue(math.isclose(score, plain_score, abs_tol=1e-4))
        self.assertEqual(
            recording.ranked_matches(),
            ['"common" AND "needle" AND "haystack"', '"needle" OR "haystack"'],
        )

    def test_a_frequent_term_stays_in_the_all_term_tier(self) -> None:
        padding = " ".join(f"pad{index}" for index in range(40))
        self.add(f"alpha beta exact {padding}")
        self.add("beta beta beta alone")
        for index in range(10):
            self.add(f"alpha frequent passage{index}")
        match_query = fts_query("alpha beta")

        # Premise: alpha is in most chunks, so plain BM25 ignores it and
        # prefers the chunk without it.
        self.assertIn("alone", self.texts(self.plain(match_query, 1))[0])
        recording = self.record()

        hits = self.store.keyword_search(match_query, 1)

        self.assertIn("alpha beta exact", self.texts(hits)[0])
        self.assertEqual(recording.ranked_matches(), ['"alpha" AND "beta"'])
        self.assertEqual(recording.counted_matches(), [])

    def test_frequent_terms_are_counted_only_when_backing_off(self) -> None:
        self.add("alpha beta exact")
        self.add("beta beta beta alone")
        for index in range(10):
            self.add(f"alpha frequent passage{index}")
        recording = self.record()

        hits = self.store.keyword_search(fts_query("alpha beta"), 2)

        self.assertEqual(self.texts(hits), ["alpha beta exact", "beta beta beta alone"])
        self.assertEqual(recording.ranked_matches(), ['"alpha" AND "beta"', '"beta"'])
        self.assertEqual(recording.counted_matches(), ['"alpha"', '"beta"'])

    def test_zero_weight_only_matches_still_fill_remaining_slots(self) -> None:
        for index in range(3):
            self.add(f"common needle keep{index}")
        for index in range(7):
            self.add(f"common unrelated passage{index} " + "common " * index)
        match_query = fts_query("common needle rare")

        hits = self.store.keyword_search(match_query, 50)

        expected = self.plain(match_query, 50)
        self.assertEqual(len(hits), 10)
        self.assertEqual([chunk_id for chunk_id, _ in hits], [c for c, _ in expected])
        self.assertTrue(all("needle" in text for text in self.texts(hits)[:3]))

    def test_queries_made_only_of_zero_weight_terms_keep_plain_ranking(self) -> None:
        for index in range(8):
            self.add(f"common shared passage{index} " + "common " * index)
        match_query = fts_query("common shared")

        self.assertEqual(
            self.store.keyword_search(match_query, 5),
            self.plain('"common" AND "shared"', 5),
        )
        self.assertEqual(
            self.store.keyword_search(match_query, 50),
            self.plain(match_query, 50),
        )

    def test_function_words_do_not_block_all_content_term_matches(self) -> None:
        padding = " ".join(f"pad{index}" for index in range(40))
        for index in range(3):
            self.add(f"gradient descent topic{index} {padding}")
        self.add("what what what is is the weather")
        self.add("gradient gradient gradient boosting")
        self.add_noise(14)
        match_query = fts_query("What is the gradient descent?")

        # Premise: the plain any-term ranking is led by a function-word chunk.
        self.assertIn("weather", self.texts(self.plain(match_query, 3))[0])

        hits = self.store.keyword_search(match_query, 3)

        self.assertEqual(
            sorted(self.texts(hits)),
            sorted(f"gradient descent topic{index} {padding}" for index in range(3)),
        )

    def test_mid_frequency_terms_are_screened_instead_of_counted(self) -> None:
        self.add_large_corpus(
            {
                "often": lambda index: index % 5 == 0,
                "mostly": lambda index: index % 3 != 0,
                "needle": lambda index: index in (10, 500, 900),
            }
        )
        match_query = fts_query("often mostly needle")
        tiers = self._tiers('"often" AND "mostly" AND "needle"', match_query)
        recording = self.record()

        hits = self.store.keyword_search(match_query, 20)

        self.assertEqual([chunk_id for chunk_id, _ in hits], [c for c, _ in tiers[:20]])
        self.assertEqual(
            recording.ranked_matches(),
            ['"often" AND "mostly" AND "needle"', '"often" OR "needle"'],
        )
        # Only the term that is dense at the start of the index is counted to
        # the halfway mark; the others are settled by a bounded look.
        self.assertEqual(recording.exact_counts(), ['"mostly"'])
        self.assertEqual(
            recording.counted_matches(), ['"often"', '"mostly"', '"mostly"', '"needle"']
        )

    def test_a_term_dense_only_at_the_start_keeps_its_weight(self) -> None:
        self.add_large_corpus(
            {
                "early": lambda index: index < 300,
                "needle": lambda index: index in (10, 500, 900),
            }
        )
        match_query = fts_query("early needle")
        tiers = self._tiers('"early" AND "needle"', match_query)
        recording = self.record()

        hits = self.store.keyword_search(match_query, 20)

        self.assertEqual(hits, tiers[:20])
        self.assertEqual(recording.exact_counts(), ['"early"'])
        self.assertEqual(
            recording.ranked_matches(), ['"early" AND "needle"', '"early" OR "needle"']
        )

    def test_a_frequent_term_sparse_at_the_start_is_still_ranked_exactly(self) -> None:
        self.add_large_corpus(
            {
                "late": lambda index: index >= 420,
                "needle": lambda index: index in (10, 500, 900),
            }
        )
        match_query = fts_query("late needle")
        tiers = self._tiers('"late" AND "needle"', match_query)
        recording = self.record()

        hits = self.store.keyword_search(match_query, 20)

        # Premise: the term is in most chunks, just not in the oldest ones.
        self.assertGreater(len(self.plain('"late"', 5000)), 600)
        self.assertEqual(hits, tiers[:20])
        self.assertEqual(recording.exact_counts(), [])

    def test_a_term_in_much_of_a_large_index_is_not_ranked(self) -> None:
        self.add_large_corpus(
            {
                "wide": lambda index: index % 20 < 9,
                "needle": lambda index: index in (10, 500, 900),
            }
        )
        match_query = fts_query("wide needle")
        both = self.plain('"wide" AND "needle"', 20)
        needle = self.plain('"needle"', 20)
        # Premise: the term is in under half of the chunks, so FTS5 gives it
        # weight and a plain any-term query would rank all of its chunks.
        self.assertEqual(len(self.plain('"wide"', 5000)), 540)
        recording = self.record()

        hits = self.store.keyword_search(match_query, 20)

        self.assertEqual(recording.ranked_matches(), ['"wide" AND "needle"', '"needle"'])
        # Its chunks are counted no further than a third of the index and
        # only fill leftover slots, from a bounded read.
        self.assertEqual(
            [
                parameters
                for sql, parameters in recording.statements
                if "count(*)" in sql and "MATCH" in sql and "rowid <=" not in sql
            ],
            [('"wide"', 400)],
        )
        self.assertEqual(
            [
                parameters
                for sql, parameters in recording.statements
                if "bm25(chunks_fts)" in sql and "ORDER BY" not in sql
            ],
            [('"wide"', 23)],
        )
        self.assertEqual(len(both), 2)
        self.assertEqual(hits[:2], both)
        both_ids = {chunk_id for chunk_id, _ in both}
        self.assertEqual(hits[2:3], [pair for pair in needle if pair[0] not in both_ids])
        self.assertEqual(len(hits), 20)
        self.assertTrue(all(" wide" in text for text in self.texts(hits[3:])))

    def test_an_evenly_spread_term_is_never_both_counted_and_ranked(self) -> None:
        # One term just under a third of the index, one between a third and
        # the density that gets a term counted.
        for share in (16, 18):
            with self.subTest(share=share):
                self.add_large_corpus(
                    {
                        "spread": lambda index, share=share: index % 50 < share,
                        "needle": lambda index: index in (10, 500, 900),
                    }
                )
                match_query = fts_query("spread needle")
                tiers = self._tiers('"spread" AND "needle"', match_query)
                recording = _RecordingConnection(self.store._conn)
                self.store._conn = recording  # type: ignore[assignment]
                try:
                    hits = self.store.keyword_search(match_query, 20)
                finally:
                    self.store._conn = recording._conn

                self.assertEqual(hits, tiers[:20])
                self.assertEqual(recording.exact_counts(), [])
                self.assertEqual(
                    recording.ranked_matches(),
                    ['"spread" AND "needle"', '"spread" OR "needle"'],
                )
                self.store.delete_document(f"/notes/doc{self._documents:04d}.md")

    def test_a_small_index_ranks_every_term_found_in_under_half_of_it(self) -> None:
        for index in range(40):
            self.add(f"filler{index} wide" if index % 20 < 9 else f"filler{index}")
        self.add("needle alone")
        match_query = fts_query("wide needle")
        expected = self.plain(match_query, 50)
        recording = self.record()

        hits = self.store.keyword_search(match_query, 50)

        self.assertEqual(hits, expected)
        self.assertEqual(
            recording.ranked_matches(), ['"wide" AND "needle"', '"wide" OR "needle"']
        )

    def test_function_word_matches_fill_slots_after_content_matches(self) -> None:
        padding = " ".join(f"pad{index}" for index in range(40))
        for index in range(3):
            self.add(f"gradient descent topic{index} {padding}")
        self.add("what what what is is the weather")
        self.add_noise(14)
        match_query = fts_query("What is the gradient descent?")

        # Premise: the plain any-term ranking is led by the function-word chunk.
        self.assertIn("weather", self.texts(self.plain(match_query, 50))[0])

        hits = self.store.keyword_search(match_query, 50)

        self.assertEqual(hits[:3], self.plain('"gradient" AND "descent"', 3))
        self.assertEqual(self.texts(hits[3:]), ["what what what is is the weather"])

    def test_a_conversational_miss_never_ranks_or_counts_function_words(self) -> None:
        self.add("how do i do it my way")
        self.add("my my my oh my")
        self.add("gradient descent")
        self.add_noise(14)
        match_query = fts_query("How do I fix my zzzqx?")
        expected = self.plain('"How" OR "do" OR "I" OR "my"', 50)
        recording = self.record()

        hits = self.store.keyword_search(match_query, 50)

        self.assertEqual(hits, expected)
        self.assertEqual(len(hits), 2)
        self.assertEqual(
            recording.ranked_matches(), ['"fix" AND "zzzqx"', '"fix" OR "zzzqx"']
        )
        self.assertEqual(recording.counted_matches(), ['"fix"', '"zzzqx"'])
        # Six reads, inside the one transaction that gives them a shared view.
        self.assertEqual(
            [sql for sql, _ in (recording.statements[0], recording.statements[-1])],
            ["BEGIN", "COMMIT"],
        )
        self.assertEqual(len(recording.statements), 8)

    def test_function_word_filler_is_a_bounded_read(self) -> None:
        for index in range(40):
            self.add(f"what is it note{index}")
        self.add("recursion explained")
        self.add_noise(60)
        match_query = fts_query("what is recursion")
        recording = self.record()

        hits = self.store.keyword_search(match_query, 5)

        self.assertEqual(self.texts(hits)[0], "recursion explained")
        self.assertEqual(len(hits), 5)
        self.assertEqual(recording.ranked_matches(), ['"recursion"'])
        filler = [
            (sql, parameters)
            for sql, parameters in recording.statements
            if "bm25(chunks_fts)" in sql and "ORDER BY" not in sql
        ]
        self.assertEqual([parameters for _, parameters in filler], [('"what" OR "is"', 6)])

    def test_a_lone_content_term_is_ranked_without_the_function_words(self) -> None:
        padding = " ".join(f"pad{index}" for index in range(40))
        for index in range(3):
            self.add(f"recursion topic{index} {padding}")
        self.add("what what what is is the weather")
        self.add_noise(14)
        match_query = fts_query("What is recursion?")

        # Premise: the plain any-term ranking is led by a function-word chunk.
        self.assertIn("weather", self.texts(self.plain(match_query, 3))[0])

        hits = self.store.keyword_search(match_query, 3)

        self.assertEqual(hits, self.plain('"recursion"', 3))

    def test_function_word_only_queries_rank_only_their_all_term_matches(self) -> None:
        self.add("what is it")
        self.add("it is what it is")
        self.add("what a day")
        self.add("is that so")
        self.add("gradient descent")
        self.add_noise(12)
        match_query = fts_query("what is it")
        strict = self.plain('"what" AND "is" AND "it"', 50)
        recording = self.record()

        hits = self.store.keyword_search(match_query, 50)

        self.assertEqual(len(strict), 2)
        self.assertEqual(hits[:2], strict)
        self.assertEqual(sorted(self.texts(hits[2:])), ["is that so", "what a day"])
        self.assertEqual(recording.ranked_matches(), ['"what" AND "is" AND "it"'])
        self.assertEqual(recording.counted_matches(), [])

    def test_function_word_only_queries_without_matches_return_nothing(self) -> None:
        self.add("gradient descent")
        self.add_noise(12)

        self.assertEqual(self.store.keyword_search(fts_query("who are you"), 50), [])

    def test_content_matches_lead_function_word_matches(self) -> None:
        self.add("what is it")
        self.add("it is what it is")
        self.add("gradient descent")
        self.add_noise(12)

        hits = self.store.keyword_search(fts_query("what is gradient"), 50)

        self.assertEqual(
            self.texts(hits), ["gradient descent", "what is it", "it is what it is"]
        )


class SnapshotTests(_FtsStoreTestCase):
    """Every tier of one search reads the index as it was when the search began."""

    def setUp(self) -> None:
        super().setUp()
        self.add_large_corpus(
            {
                "often": lambda index: index % 5 == 0,
                "mostly": lambda index: index % 3 != 0,
                "needle": lambda index: index in (10, 500, 900),
            }
        )
        self.match_query = fts_query("often mostly needle")
        self.expected = self._tiers(
            '"often" AND "mostly" AND "needle"', self.match_query
        )[:20]

    def test_chunks_deleted_by_another_writer_mid_search_do_not_break_it(self) -> None:
        writer = Store(self.db_path, "test/model", 8)
        self.addCleanup(writer.close)
        # Every chunk goes away between counting the chunks and looking up
        # where the oldest ones end.
        self.interrupt(
            "SELECT count(*) FROM chunks",
            lambda: writer.delete_document("/notes/doc0001.md"),
        )

        hits = self.store.keyword_search(self.match_query, 20)

        self.assertEqual(hits, self.expected)
        self.assertEqual(self.store.keyword_search(self.match_query, 20), [])

    def test_a_missing_boundary_chunk_does_not_break_the_search(self) -> None:
        self.interrupt("LIMIT 1 OFFSET", list)

        self.assertEqual(self.store.keyword_search(self.match_query, 20), self.expected)

    def test_the_tiers_of_one_search_share_a_read_transaction(self) -> None:
        recording = self.record()

        self.store.keyword_search(self.match_query, 20)

        statements = [sql for sql, _ in recording.statements]
        self.assertGreater(len(statements), 4)
        self.assertEqual((statements[0], statements[-1]), ("BEGIN", "COMMIT"))
        self.assertTrue(all("chunks" in sql for sql in statements[1:-1]), statements)

    def test_a_search_inside_a_transaction_reads_its_snapshot(self) -> None:
        with self.store.transaction():
            recording = self.record()
            hits = self.store.keyword_search(self.match_query, 20)
            statements = [sql for sql, _ in recording.statements]

        self.assertEqual(hits, self.expected)
        self.assertTrue(all("chunks" in sql for sql in statements), statements)

    def test_a_failed_search_leaves_no_transaction_open(self) -> None:
        connection = self.store._conn

        def fail() -> None:
            raise sqlite3.OperationalError("disk I/O error")

        self.interrupt("SELECT count(*) FROM chunks", fail)

        with self.assertRaises(sqlite3.OperationalError):
            self.store.keyword_search(self.match_query, 20)

        self.assertFalse(connection.in_transaction)
        self.assertEqual(self.store.keyword_search(self.match_query, 20), self.expected)


class AdversarialQueryTests(_FtsStoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.add("alpha beta gamma", "not near and or", "naive cafe 日本語 alpha_beta")
        self.add_noise(8)

    def test_sanitised_queries_never_raise_in_the_store(self) -> None:
        for raw in ADVERSARIAL_QUERIES:
            with self.subTest(raw=raw[:40]):
                match_query = fts_query(raw)
                for limit in (1, 50):
                    hits = self.store.keyword_search(match_query, limit)
                    self.assertIsInstance(hits, list)
                    self.assertLessEqual(len(hits), limit)

    def test_raw_malformed_match_strings_never_raise_in_the_store(self) -> None:
        for raw in ADVERSARIAL_QUERIES:
            with self.subTest(raw=raw[:40]):
                self.assertIsInstance(self.store.keyword_search(raw, 10), list)

    def test_searcher_never_raises_on_adversarial_queries(self) -> None:
        searcher = self.searcher()
        for raw in ADVERSARIAL_QUERIES:
            with self.subTest(raw=raw[:40]):
                outcome = searcher.search_with_metadata(raw, mode="keyword", k=5)
                self.assertIsInstance(outcome.hits, list)
                self.assertIsInstance(searcher.search(raw, mode="keyword", k=5), list)

    def test_reserved_words_are_searched_as_plain_words(self) -> None:
        searcher = self.searcher()
        for raw in ("NOT NEAR", "AND OR NOT", "near"):
            with self.subTest(raw=raw):
                hits = searcher.search(raw, mode="keyword", k=5)
                self.assertEqual([hit.snippet for hit in hits][:1], ["not near and or"])

    def test_punctuated_multi_term_query_finds_all_term_chunk(self) -> None:
        hits = self.searcher().search('alpha/beta: "gamma', mode="keyword", k=5)

        self.assertEqual(hits[0].snippet, "alpha beta gamma")


class TypoSuggestionTests(_FtsStoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.add(
            "Backpropagation computes gradients layer by layer.",
            "Gradient descent follows the slope downhill.",
            "The theory of computation studies automata.",
        )
        self.add("A modal dialog blocks the page.", "The model overfits the data.")
        self.add_noise(8)

    def outcome(self, query: str, **kwargs: Any) -> SearchOutcome:
        return self.searcher().search_with_metadata(query, mode="keyword", k=5, **kwargs)

    def test_one_character_typo_finds_the_intended_chunk(self) -> None:
        hits = self.searcher().search("backpropogation", mode="keyword", k=5)

        self.assertEqual(len(hits), 1)
        self.assertIn("Backpropagation", hits[0].snippet)
        self.assertTrue(hits[0].highlights)

    def test_one_character_typo_is_reported_as_did_you_mean(self) -> None:
        outcome = self.outcome("backpropogation")

        self.assertEqual(outcome.did_you_mean, ("backpropagation",))
        self.assertEqual(outcome.corrected_query, "backpropagation")
        self.assertEqual(len(outcome.hits), 1)

    def test_correction_can_be_reported_without_being_applied(self) -> None:
        outcome = self.outcome("backpropogation", correct_typos=False)

        self.assertEqual(outcome.hits, [])
        self.assertEqual(outcome.did_you_mean, ("backpropagation",))
        self.assertIsNone(outcome.corrected_query)

    def test_common_single_edits_are_recovered(self) -> None:
        cases = {
            "gradeint": "gradient",  # transposition
            "gradint": "gradient",  # missing letter
            "graddient": "gradient",  # doubled letter
            "gradiant": "gradient",  # wrong letter
            "theroy": "theory",  # stem differs from the surface word
            "computaton": "computation",  # typo inside a stripped suffix
        }
        for typed, intended in cases.items():
            with self.subTest(typed=typed):
                outcome = self.outcome(typed)
                self.assertEqual(outcome.did_you_mean[:1], (intended,))
                self.assertEqual(outcome.corrected_query, intended)
                self.assertTrue(outcome.hits)

    def test_every_unknown_word_of_a_query_is_corrected(self) -> None:
        outcome = self.outcome("Gradiant descnt!")

        self.assertEqual(outcome.did_you_mean, ("gradient descent!",))
        self.assertEqual(outcome.corrected_query, "gradient descent!")
        self.assertIn("Gradient descent", outcome.hits[0].snippet)

    def test_known_words_are_never_second_guessed(self) -> None:
        outcome = self.outcome("gradient")

        self.assertEqual(outcome.did_you_mean, ())
        self.assertIsNone(outcome.corrected_query)
        self.assertTrue(outcome.hits)

    def test_a_matching_term_suppresses_suggestions_for_the_rest(self) -> None:
        outcome = self.outcome("gradient descnt")

        self.assertTrue(outcome.hits)
        self.assertEqual(outcome.did_you_mean, ())
        self.assertIsNone(outcome.corrected_query)

    def test_unrelated_and_short_words_get_no_suggestion(self) -> None:
        for typed in ("zzzzqqqq", "xylophonist", "grd", "mo", "12345"):
            with self.subTest(typed=typed):
                outcome = self.outcome(typed)
                self.assertEqual(outcome.hits, [])
                self.assertEqual(outcome.did_you_mean, ())
                self.assertIsNone(outcome.corrected_query)

    def test_ambiguous_corrections_are_suggested_but_not_applied(self) -> None:
        outcome = self.outcome("modul")

        self.assertEqual(outcome.hits, [])
        self.assertEqual(sorted(outcome.did_you_mean), ["modal", "model"])
        self.assertIsNone(outcome.corrected_query)

    def test_a_spelling_inferred_from_a_stem_is_suggested_but_not_applied(self) -> None:
        # "jumping" is never written in the index; only its stem is there.
        self.add("The fox jumped over the fence.")

        outcome = self.outcome("jumoing")

        self.assertEqual(outcome.hits, [])
        self.assertEqual(outcome.did_you_mean, ("jumping",))
        self.assertIsNone(outcome.corrected_query)

    def test_a_second_one_edit_spelling_blocks_the_correction(self) -> None:
        # "parsing" is written in the index, "parking" only shares a stem with
        # "parked": the written spelling leads, but neither is applied.
        self.add("The car is parked outside.", "Parsing the grammar takes time.")

        outcome = self.outcome("parxing")

        self.assertEqual(outcome.hits, [])
        self.assertEqual(outcome.did_you_mean, ("parsing", "parking"))
        self.assertIsNone(outcome.corrected_query)

    def test_spellings_sharing_their_first_matches_stay_distinct(self) -> None:
        # Both words of a pair are in the same leading chunks; only the later
        # chunks tell them apart.
        for index in range(20):
            self.add(f"mortal mortar shared{index}")
        for index in range(3):
            self.add(f"mortar brick{index}")
        for index in range(70):
            self.add(f"cancel cancer shared{index}")
        for index in range(3):
            self.add(f"cancer ward{index}")

        for typed, spellings in (
            ("mortas", ["mortal", "mortar"]),
            ("cancet", ["cancel", "cancer"]),
        ):
            with self.subTest(typed=typed):
                outcome = self.outcome(typed)
                self.assertEqual(outcome.hits, [])
                self.assertEqual(sorted(outcome.did_you_mean), spellings)
                self.assertIsNone(outcome.corrected_query)

    def test_forms_of_one_word_matching_the_same_chunks_are_one_suggestion(self) -> None:
        self.add("She walks home.", "They walked far.")

        outcome = self.outcome("walkd")

        self.assertEqual(outcome.did_you_mean, ("walked",))
        self.assertEqual(outcome.corrected_query, "walked")
        self.assertEqual(len(outcome.hits), 2)

    def test_spellings_are_only_merged_when_all_their_matches_are_known(self) -> None:
        for index in range(35):
            self.add(f"walks note{index}", f"walked note{index}")

        outcome = self.outcome("walkd")

        self.assertEqual(outcome.hits, [])
        self.assertEqual(sorted(outcome.did_you_mean), ["walked", "walks"])
        self.assertIsNone(outcome.corrected_query)

    def test_accented_words_are_suggested_as_written(self) -> None:
        self.add("Le résumé de l'école est prêt.")

        for typed, intended in (("resune", "résumé"), ("ecolr", "école")):
            with self.subTest(typed=typed):
                outcome = self.outcome(typed)
                self.assertEqual(outcome.did_you_mean, (intended,))
                self.assertEqual(outcome.corrected_query, intended)
                self.assertEqual(len(outcome.hits), 1)

    def test_filters_that_exclude_a_known_word_do_not_trigger_suggestions(self) -> None:
        outcome = self.outcome("gradient", path_prefix="/elsewhere")

        self.assertEqual(outcome.hits, [])
        self.assertEqual(outcome.did_you_mean, ())

    def test_corrected_query_respects_document_filters(self) -> None:
        outcome = self.outcome("backpropogation", path_prefix="/elsewhere")

        self.assertEqual(outcome.hits, [])
        self.assertEqual(outcome.did_you_mean, ("backpropagation",))
        self.assertIsNone(outcome.corrected_query)

    def test_vector_mode_never_suggests(self) -> None:
        class _Embedder:
            model_name = "fixed"
            dim = 8

            def embed_query(self, text: str) -> Any:
                return _BytesVector()

        with mock.patch.object(Store, "vector_search", return_value=[]):
            outcome = Searcher(self.store, _Embedder()).search_with_metadata(
                "backpropogation", mode="vector", k=5
            )

        self.assertEqual(outcome.hits, [])
        self.assertEqual(outcome.did_you_mean, ())

    def test_read_only_store_suggests_too(self) -> None:
        read_only = Store(self.db_path, "test/model", 8, read_only=True)
        self.addCleanup(read_only.close)

        outcome = Searcher(read_only, _KeywordOnlyEmbedder()).search_with_metadata(
            "backpropogation", mode="keyword", k=5
        )

        self.assertEqual(outcome.corrected_query, "backpropagation")
        self.assertEqual(len(outcome.hits), 1)
        query_only = read_only._conn.execute("PRAGMA query_only").fetchone()
        self.assertEqual(int(query_only[0]), 1)

    def test_vocabulary_scan_is_bounded(self) -> None:
        self.add(" ".join(f"zzterm{index:04d}" for index in range(600)))
        calls: list[int] = []
        original = self.store.index_terms

        def counting(prefix: str, limit: int, **kwargs: Any) -> list[tuple[str, int]]:
            terms = original(prefix, limit, **kwargs)
            self.assertLessEqual(len(terms), limit)
            calls.append(len(terms))
            return terms

        self.store.index_terms = counting  # type: ignore[method-assign]

        outcome = self.outcome("zztermination")

        self.assertEqual(outcome.hits, [])
        self.assertTrue(calls)
        self.assertLessEqual(sum(calls), 64)
        self.assertLessEqual(len(calls), 64)

    def _counting(self, target: Any, name: str) -> list[tuple[tuple[Any, ...], Any]]:
        """Record the arguments and result of every call to ``target.name``."""
        calls: list[tuple[tuple[Any, ...], Any]] = []
        original = getattr(target, name)

        def counting(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            calls.append((args, result))
            return result

        patcher = mock.patch.object(target, name, counting)
        patcher.start()
        self.addCleanup(patcher.stop)
        return calls

    def test_long_chunks_do_not_add_to_the_work_of_a_suggestion(self) -> None:
        # Five chunks of 301 words, nearly all of them close to the typed word.
        letters = "abcdefghijklmnopqrstuvwxyz"
        for letter in letters[:5]:
            close = [f"gradi{letter}{first}{second}" for first in letters for second in letters]
            self.add(" ".join(["gradient", *close[:300]]))
        compared = self._counting(search_module, "_edit_distance")
        fetched = self._counting(self.store, "fetch_chunks")
        probed = self._counting(self.store, "first_matches")

        outcome = self.outcome("gradiant")

        self.assertLessEqual(len(compared), 48)
        self.assertLessEqual(max(len(chunks) for _, chunks in fetched), 15)
        self.assertLessEqual(len(probed), 20)
        # The closest frequent word still leads, but with so many words one
        # edit away nothing is applied.
        self.assertEqual(outcome.did_you_mean[:1], ("gradient",))
        self.assertIsNone(outcome.corrected_query)
        self.assertEqual(outcome.hits, [])

    def test_only_the_start_of_a_very_long_chunk_is_read(self) -> None:
        self.add("stuffing " * 600 + "parsing")

        outcome = self.outcome("parxing")

        # The word is past the part that is read, so it is only inferred from
        # its stem and never applied.
        self.assertEqual(outcome.did_you_mean, ("parsing",))
        self.assertIsNone(outcome.corrected_query)

    def test_a_very_long_word_is_not_respelt(self) -> None:
        # Two indexed tokens far longer than any word.  The typed one is a
        # single edit from the first and shares only its start with the second.
        indexed = "ab" * 692
        self.add(f"{indexed} ab{'ba' * 691}")
        typed = indexed[:-1] + "x"
        scanned = self._counting(self.store, "index_terms")
        compared = self._counting(search_module, "_edit_distance")
        probed = self._counting(self.store, "first_matches")

        outcome = self.outcome(typed)

        self.assertEqual(outcome.hits, [])
        self.assertEqual(outcome.did_you_mean, ())
        self.assertEqual((scanned, compared, probed), ([], [], []))

    def test_only_words_of_a_plausible_length_are_respelt(self) -> None:
        at_the_cap = "gradient" * 6
        over_the_cap = "momentum" * 6 + "s"
        self.add(f"{at_the_cap} first")
        self.add(f"{over_the_cap} second")
        self.assertEqual((len(at_the_cap), len(over_the_cap)), (48, 49))

        respelt = self.outcome(at_the_cap[:20] + "x" + at_the_cap[21:])
        left_alone = self.outcome(over_the_cap[:20] + "x" + over_the_cap[21:])

        self.assertEqual(respelt.did_you_mean, (at_the_cap,))
        self.assertEqual(respelt.corrected_query, at_the_cap)
        self.assertEqual(len(respelt.hits), 1)
        self.assertEqual(left_alone.did_you_mean, ())
        self.assertEqual(left_alone.hits, [])

    def test_long_queries_are_only_looked_up_so_far(self) -> None:
        probed = self._counting(self.store, "first_matches")

        outcome = self.outcome("gradient " * 40, path_prefix="/elsewhere")

        self.assertEqual(outcome.hits, [])
        self.assertEqual(outcome.did_you_mean, ())
        self.assertLessEqual(len(probed), 8)

    def test_every_unknown_word_gets_a_share_of_the_work(self) -> None:
        # The first word alone could use up the whole vocabulary scan.
        self.add(" ".join(f"zzterm{index:04d}" for index in range(600)))
        scanned = self._counting(self.store, "index_terms")
        compared = self._counting(search_module, "_edit_distance")
        probed = self._counting(self.store, "first_matches")

        outcome = self.outcome("zztermination gradiant theroy")

        self.assertEqual(outcome.did_you_mean, ("zztermination gradient theory",))
        self.assertEqual(outcome.corrected_query, "zztermination gradient theory")
        self.assertTrue(outcome.hits)
        self.assertLessEqual(sum(len(terms) for _, terms in scanned), 48)
        self.assertLessEqual(len(compared), 48)
        self.assertLessEqual(len(probed), 24)

    def test_index_terms_lists_distinct_terms_by_prefix(self) -> None:
        terms = self.store.index_terms("grad", 10)

        self.assertEqual([term for term, _ in terms], ["gradient"])
        chunk = self.store.fetch_chunks([terms[0][1]])[terms[0][1]]
        self.assertIn("radient", chunk.text)
        self.assertEqual(self.store.index_terms("mod", 1), [("modal", mock.ANY)])
        self.assertEqual(
            [term for term, _ in self.store.index_terms("mod", 10, skip_prefix="moda")],
            ["model"],
        )
        self.assertEqual(self.store.index_terms("zzzz", 10), [])
        self.assertEqual(self.store.index_terms("", 10), [])
        self.assertEqual(self.store.index_terms("grad", 0), [])

    def test_index_terms_steps_over_terms_with_many_occurrences(self) -> None:
        self.add(" ".join(["alpha"] * 70), "alphabet soup", *["alpha again"] * 40)

        terms = self.store.index_terms("alpha", 10)

        self.assertEqual([term for term, _ in terms], ["alpha", "alphabet"])
        self.assertEqual(
            [term for term, _ in self.store.index_terms("alph", 10, skip_prefix="alpha")],
            [],
        )
        self.assertEqual([term for term, _ in self.store.index_terms("alpha", 1)], ["alpha"])

    def test_first_matches_is_an_unranked_bounded_probe(self) -> None:
        self.assertEqual(len(self.store.first_matches('"unrelated"', 3)), 3)
        self.assertEqual(len(self.store.first_matches('"unrelated"', 50)), 8)
        self.assertEqual(self.store.first_matches('"backpropogation"', 3), [])
        self.assertEqual(self.store.first_matches('"unterminated', 3), [])
        self.assertEqual(self.store.first_matches('"unrelated"', 0), [])
        self.assertEqual(self.store.first_matches("", 3), [])


class EditDistanceTests(unittest.TestCase):
    @staticmethod
    def _pairs() -> Iterator[tuple[str, str]]:
        short = [
            "".join(letters)
            for size in range(6)
            for letters in itertools.product("ab", repeat=size)
        ]
        yield from itertools.product(short, repeat=2)
        rng = random.Random(7)
        for _ in range(300):
            left = "".join(rng.choice("abc") for _ in range(rng.randint(6, 14)))
            right = left
            for _ in range(rng.randint(0, 4)):
                at = rng.randrange(len(right) + 1)
                right = rng.choice(
                    (
                        right[:at] + rng.choice("abc") + right[at:],
                        right[:at] + rng.choice("abc") + right[at + 1 :],
                        right[:at] + right[at + 1 :],
                        right[:at] + right[at : at + 2][::-1] + right[at + 2 :],
                    )
                )
            yield left, right

    def test_distances_agree_with_the_textbook_table(self) -> None:
        for left, right in self._pairs():
            exact = [_plain_distance(left, right[:cut]) for cut in range(len(right) + 1)]
            closest = min(exact)
            for limit in (1, 2, 3):
                where = f"{left!r} against {right!r} within {limit}"
                self.assertEqual(
                    search_module._edit_distance(left, right, limit),
                    min(exact[-1], limit + 1),
                    where,
                )
                distances = search_module._prefix_distances(left, right, limit)
                self.assertEqual(distances, {cut: exact[cut] for cut in distances}, where)
                if closest <= limit:
                    self.assertEqual(
                        sorted(cut for cut, edits in distances.items() if edits == closest),
                        [cut for cut, edits in enumerate(exact) if edits == closest],
                        where,
                    )

    def test_comparing_long_words_takes_time_in_proportion_to_their_length(self) -> None:
        left, right = "ab" * 2000, "ba" * 2000

        started = time.monotonic()
        edits = search_module._edit_distance(left, right, 2)
        elapsed = time.monotonic() - started

        self.assertEqual(edits, 2)
        self.assertLess(elapsed, 0.5, f"took {elapsed:.2f}s")

    def test_a_far_longer_word_is_rejected_without_being_compared(self) -> None:
        self.assertEqual(search_module._prefix_distances("ab" * 2000, "abx", 3), {})


class _MinimalStore:
    """A store exposing only the retrieval surface older callers rely on."""

    def __init__(self, chunks: dict[int, ChunkRow]) -> None:
        self.chunks = chunks
        self.keyword_calls: list[str] = []

    def stats(self) -> dict[str, int]:
        return {"documents": len(self.chunks), "chunks": len(self.chunks)}

    def keyword_search(self, match_query: str, limit: int) -> list[tuple[int, float]]:
        self.keyword_calls.append(match_query)
        return []

    def fetch_chunks(self, ids: list[int]) -> dict[int, ChunkRow]:
        return {chunk_id: self.chunks[chunk_id] for chunk_id in ids if chunk_id in self.chunks}


class CompatibilityTests(unittest.TestCase):
    def test_hit_and_explain_fields_are_unchanged(self) -> None:
        self.assertEqual(
            [field.name for field in dataclasses.fields(Hit)],
            [
                "chunk_id",
                "path",
                "locator",
                "loc_start",
                "snippet",
                "score",
                "kind",
                "explain",
                "module",
                "week",
                "highlights",
            ],
        )
        self.assertEqual(
            [field.name for field in dataclasses.fields(HitExplain)],
            [
                "keyword_rank",
                "keyword_bm25",
                "vector_rank",
                "vector_distance",
                "rrf_score",
                "rerank_rank",
                "rerank_score",
            ],
        )

    def test_stores_without_vocabulary_access_keep_working(self) -> None:
        chunk = ChunkRow(
            id=1, doc_id=1, path="/a.md", kind="text", text="alpha", locator="", loc_start=0.0
        )
        store = _MinimalStore({1: chunk})
        searcher = Searcher(store, _KeywordOnlyEmbedder())  # type: ignore[arg-type]

        outcome = searcher.search_with_metadata("backpropogation", mode="keyword")

        self.assertEqual(outcome, SearchOutcome(hits=[]))
        self.assertEqual(searcher.search("backpropogation", mode="keyword"), [])
        self.assertEqual(searcher.get_hits("backpropogation", mode="keyword"), [])
        self.assertEqual(store.keyword_calls, ['"backpropogation"'] * 3)

    def test_outcome_defaults_describe_an_uncorrected_search(self) -> None:
        outcome = SearchOutcome(hits=[])

        self.assertEqual(outcome.did_you_mean, ())
        self.assertIsNone(outcome.corrected_query)


@unittest.skipUnless(
    _HAS_NUMPY and _HAS_SQLITE_VEC and _HAS_FTS5,
    "numpy, sqlite-vec and a loadable FTS5 build are required",
)
class HybridTypoTests(unittest.TestCase):
    def setUp(self) -> None:
        use_posix_stored_paths(self)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = Store(Path(self._tmp.name) / "index.db", "test/model", 2)
        self.addCleanup(self.store.close)

    @staticmethod
    def _vec(values: list[float]) -> Any:
        import numpy as np

        vector = np.asarray(values, dtype=np.float32)
        return vector / float(np.linalg.norm(vector))

    def _add(self, path: str, text: str, vector: Any) -> None:
        doc_id = self.store.upsert_document(path, 1, 1, "a" * 64, "text")
        self.store.replace_chunks(
            doc_id,
            [
                StoredChunk(
                    spec=ChunkSpec(text=text, locator="", loc_start=0.0),
                    text_sha=text_sha(text),
                    vector=vector,
                )
            ],
        )

    def test_hybrid_search_adds_keyword_evidence_for_the_corrected_word(self) -> None:
        self._add("/notes/bp.md", "Backpropagation computes gradients.", self._vec([0.0, 1.0]))
        for index in range(6):
            self._add(
                f"/notes/other{index}.md",
                f"Unrelated passage number{index}.",
                self._vec([1.0, 0.05 * index]),
            )
        query_vector = self._vec([1.0, 0.0])

        class _Embedder:
            model_name = "fixed"
            dim = 2

            def __init__(self) -> None:
                self.queries: list[str] = []

            def embed_query(self, text: str) -> Any:
                self.queries.append(text)
                return query_vector

        embedder = _Embedder()
        searcher = Searcher(self.store, embedder)

        outcome = searcher.search_with_metadata(
            "backpropogation", mode="hybrid", k=10, explain=True
        )

        self.assertEqual(outcome.corrected_query, "backpropagation")
        self.assertEqual(embedder.queries, ["backpropogation"])
        by_path = {hit.path: hit for hit in outcome.hits}
        corrected = by_path["/notes/bp.md"]
        assert corrected.explain is not None
        self.assertEqual(corrected.explain.keyword_rank, 1)
        self.assertIsNotNone(corrected.explain.vector_rank)
        self.assertEqual(
            {hit.explain.keyword_rank for hit in outcome.hits if hit.path != "/notes/bp.md"},
            {None},
        )


if __name__ == "__main__":
    unittest.main()
