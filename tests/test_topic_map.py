"""Tests for the TF-IDF weekly topic map engine and ``GET /api/topics`` endpoint."""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from seekr.models import ChunkSpec
from seekr.spread import extract_week_topics
from seekr.store import Store, StoredChunk
from seekr.web_contract import TopicsView, WeekTopicDTO
from seekr.web_server import SECURITY_HEADERS, create_server
from seekr.web_service import WebService

ROOT = Path(__file__).resolve().parents[1]
_DIM = 4


def _unit_vec(seed: int) -> np.ndarray:
    vec = np.zeros(_DIM, dtype=np.float32)
    vec[seed % _DIM] = 1.0
    return vec


def _add_doc(
    store: Store,
    path: str,
    chunks: list[str],
    *,
    module: str | None = None,
    week: int | None = None,
    kind: str = "markdown",
) -> int:
    doc_id = store.upsert_document(
        path=path,
        mtime_ns=1_000_000,
        size=sum(len(text) for text in chunks),
        sha256=f"sha-{path}",
        kind=kind,
        module=module,
        week=week,
    )
    stored = [
        StoredChunk(
            spec=ChunkSpec(text=text, locator=f"L{idx + 1}", loc_start=float(idx + 1)),
            text_sha=f"chunk-{path}-{idx}",
            vector=_unit_vec(idx),
        )
        for idx, text in enumerate(chunks)
    ]
    store.replace_chunks(doc_id, stored)
    return doc_id


def _build_course_store(db_path: Path) -> Store:
    store = Store(db_path, "fake", _DIM, vector_quant="int8")
    boilerplate = (
        "university lecture notes syllabus copyright overview "
        "university lecture notes syllabus copyright overview "
        "the and for with that this from are was were have has had "
        "to in on of at by an or is it ml cs ai 2025 100 "
    )
    _add_doc(
        store,
        "/course/machine-learning/week1/slides.md",
        [
            boilerplate + "gradient descent convexity optimization learning rate",
            boilerplate + "gradient descent step size convergence",
        ],
        module="machine-learning",
        week=1,
    )
    _add_doc(
        store,
        "/course/machine-learning/week1/lab.md",
        [boilerplate + "stochastic gradient descent momentum"],
        module="machine-learning",
        week=1,
    )
    _add_doc(
        store,
        "/course/machine-learning/week5/slides.md",
        [
            boilerplate + "backpropagation Jacobian autograd computation graph",
            boilerplate + "backpropagation vanishing gradients chain rule",
        ],
        module="machine-learning",
        week=5,
    )
    _add_doc(
        store,
        "/course/machine-learning/syllabus.md",
        [boilerplate + "grading rubric coursework deadlines"],
        module="machine-learning",
        week=None,
    )
    _add_doc(
        store,
        "/course/operating-systems/week2/slides.md",
        [
            boilerplate + "virtual memory paging page tables translation lookaside buffer",
            boilerplate + "paging demand paging thrashing",
        ],
        module="operating-systems",
        week=2,
    )
    _add_doc(
        store,
        "/course/README.md",
        ["root level unassigned document about zettelkasten"],
        module=None,
        week=None,
    )
    return store


@dataclass
class _Response:
    status: int
    headers: dict[str, list[str]]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)

    def header(self, name: str) -> list[str]:
        return self.headers.get(name.lower(), [])

    def one_header(self, name: str) -> str:
        values = self.header(name)
        assert len(values) == 1, (name, values)
        return values[0]


def _request(
    server: Any,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> _Response:
    conn = http.client.HTTPConnection("127.0.0.1", server.bound_port, timeout=5.0)
    try:
        conn.request(method, path, body=body, headers=dict(headers or {}))
        raw = conn.getresponse()
        data = raw.read()
        collected: dict[str, list[str]] = {}
        for name, value in raw.getheaders():
            collected.setdefault(name.lower(), []).append(value)
        return _Response(raw.status, collected, data)
    finally:
        conn.close()


def _write_config(tmp_path: Path, db_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        'embed_model = "fake"\n'
        f"db_path = {json.dumps(str(db_path))}\n"
        'vector_quant = "int8"\n',
        encoding="utf-8",
    )
    return cfg_path


@contextmanager
def _running_service_server(cfg_path: Path) -> Iterator[tuple[Any, str]]:
    service = WebService(cfg_path)
    server = create_server(service, port=0)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.02},
        name="seekr-topic-map-test",
        daemon=True,
    )
    thread.start()
    try:
        yield server, server.token
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        server.server_close()
        service.shutdown()


# --------------------------------------------------------------------------
# TF-IDF engine tests
# --------------------------------------------------------------------------


def test_distinctive_terms_rank_above_stopwords_and_boilerplate(tmp_path: Path) -> None:
    store = _build_course_store(tmp_path / "index.db")
    try:
        topics = extract_week_topics(store, top_k=5)
    finally:
        store.close()

    by_key = {(item["module"], item["week"]): item for item in topics}

    # Unassigned root-level files (module=None) are excluded.
    assert all(item["module"] is not None for item in topics)
    assert list(by_key.keys()) == [
        ("machine-learning", 1),
        ("machine-learning", 5),
        ("machine-learning", None),
        ("operating-systems", 2),
    ]

    ml_w1 = by_key[("machine-learning", 1)]
    ml_w5 = by_key[("machine-learning", 5)]
    ml_none = by_key[("machine-learning", None)]
    os_w2 = by_key[("operating-systems", 2)]

    # Distinct document counts (not chunk counts).
    assert ml_w1["doc_count"] == 2
    assert ml_w5["doc_count"] == 1
    assert ml_none["doc_count"] == 1
    assert os_w2["doc_count"] == 1

    # Distinctive terms appear at the top, ahead of boilerplate and stopwords.
    assert "descent" in ml_w1["terms"][:3]
    assert "backpropagation" in ml_w5["terms"][:3]
    assert "paging" in os_w2["terms"][:3]
    assert "rubric" in ml_none["terms"]

    boilerplate_and_noise = {
        "university",
        "lecture",
        "notes",
        "syllabus",
        "copyright",
        "overview",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "ml",
        "cs",
        "ai",
        "2025",
        "100",
    }
    for entry in (ml_w1, ml_w5, ml_none, os_w2):
        terms = entry["terms"]
        assert isinstance(terms, list)
        assert len(terms) <= 5
        assert all(isinstance(term, str) and len(term) >= 3 for term in terms)
        assert not (set(terms) & boilerplate_and_noise), (entry["module"], entry["week"], terms)


def test_extract_week_topics_is_deterministic_and_supports_read_only_store(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "index.db"
    store = _build_course_store(db_path)
    first = extract_week_topics(store, top_k=6)
    second = extract_week_topics(store, top_k=6)
    store.close()
    assert first == second

    ro_store = Store(db_path, "fake", _DIM, vector_quant="int8", read_only=True)
    try:
        from_ro = extract_week_topics(ro_store, top_k=6)
    finally:
        ro_store.close()
    assert from_ro == first


def test_module_filtering_and_empty_index_behavior(tmp_path: Path) -> None:
    # Empty index returns [] both unfiltered and filtered.
    empty_store = Store(tmp_path / "empty.db", "fake", _DIM, vector_quant="int8")
    try:
        assert extract_week_topics(empty_store) == []
        assert extract_week_topics(empty_store, module="machine-learning") == []
    finally:
        empty_store.close()

    # Populated index filters by exact raw name or case-insensitive display name.
    store = _build_course_store(tmp_path / "populated.db")
    try:
        only_ml = extract_week_topics(store, module="machine-learning", top_k=5)
        assert [item["week"] for item in only_ml] == [1, 5, None]
        assert all(item["module"] == "machine-learning" for item in only_ml)

        by_display = extract_week_topics(store, module="Machine Learning", top_k=5)
        assert by_display == only_ml

        assert extract_week_topics(store, module="nonexistent") == []
        assert extract_week_topics(store, top_k=0)[0]["terms"] == []
    finally:
        store.close()


def test_idf_ranks_rare_week_term_above_frequent_multi_week_term(
    tmp_path: Path,
) -> None:
    """Prove real IDF weighting: 1/4-week term strictly outranks 3/4-week term at equal TF."""
    store = Store(tmp_path / "idf.db", "fake", _DIM, vector_quant="int8")
    try:
        # "xavier" sorts alphabetically AFTER "alpha" so alphabetical tie-breaking
        # cannot accidentally satisfy the assertion; neither term is in all 4 weeks.
        _add_doc(
            store,
            "/course/ml/week1/notes.md",
            ["xavier xavier alpha alpha"],
            module="ml",
            week=1,
        )
        _add_doc(
            store,
            "/course/ml/week2/notes.md",
            ["alpha kernel"],
            module="ml",
            week=2,
        )
        _add_doc(
            store,
            "/course/ml/week3/notes.md",
            ["alpha boosting"],
            module="ml",
            week=3,
        )
        _add_doc(
            store,
            "/course/ml/week4/notes.md",
            ["clustering centroids"],
            module="ml",
            week=4,
        )
        topics = extract_week_topics(store, module="ml", top_k=5)
    finally:
        store.close()

    by_week = {item["week"]: item["terms"] for item in topics}
    w1_terms = by_week[1]
    assert isinstance(w1_terms, list)
    assert "xavier" in w1_terms
    assert "alpha" in w1_terms
    assert w1_terms.index("xavier") < w1_terms.index("alpha")


def test_exact_module_matching_preserves_leading_trailing_spaces(
    tmp_path: Path,
) -> None:
    """Exact raw module labels with surrounding spaces must not collapse into siblings."""
    db_path = tmp_path / "spaces.db"
    store = Store(db_path, "fake", _DIM, vector_quant="int8")
    try:
        _add_doc(
            store,
            "/course/ml/week1/notes.md",
            ["gradient descent optimization"],
            module="ml",
            week=1,
        )
        _add_doc(
            store,
            "/course/spaced/week1/notes.md",
            ["quantum entanglement qubits"],
            module=" ml ",
            week=1,
        )
        exact_spaced = extract_week_topics(store, module=" ml ", top_k=5)
        exact_plain = extract_week_topics(store, module="ml", top_k=5)
    finally:
        store.close()

    assert len(exact_spaced) == 1
    assert exact_spaced[0]["module"] == " ml "
    assert "quantum" in exact_spaced[0]["terms"]
    assert len(exact_plain) == 1
    assert exact_plain[0]["module"] == "ml"
    assert "gradient" in exact_plain[0]["terms"]

    # Via HTTP /api/topics, %20ml%20 selects " ml " and not sibling "ml".
    cfg_path = _write_config(tmp_path, db_path)
    with _running_service_server(cfg_path) as (server, token):
        auth = {"X-Seekr-Token": token}
        spaced_resp = _request(server, "GET", "/api/topics?module=%20ml%20", headers=auth)
        assert spaced_resp.status == 200
        spaced_topics = spaced_resp.json()["topics"]
        assert len(spaced_topics) == 1
        assert spaced_topics[0]["module"] == " ml "
        assert "quantum" in spaced_topics[0]["terms"]

        plain_resp = _request(server, "GET", "/api/topics?module=ml", headers=auth)
        assert plain_resp.status == 200
        plain_topics = plain_resp.json()["topics"]
        assert len(plain_topics) == 1
        assert plain_topics[0]["module"] == "ml"
        assert "gradient" in plain_topics[0]["terms"]

    # When only "ml" exists (no " ml " sibling), " ml " must not silently select "ml".
    only_plain_db = tmp_path / "only_plain.db"
    only_plain = Store(only_plain_db, "fake", _DIM, vector_quant="int8")
    try:
        _add_doc(
            only_plain,
            "/course/ml/week1/notes.md",
            ["gradient descent optimization"],
            module="ml",
            week=1,
        )
        assert extract_week_topics(only_plain, module=" ml ", top_k=5) == []
    finally:
        only_plain.close()

    only_plain_cfg = _write_config(tmp_path / "only_plain_cfg", only_plain_db)
    with _running_service_server(only_plain_cfg) as (server, token):
        resp = _request(
            server, "GET", "/api/topics?module=%20ml%20", headers={"X-Seekr-Token": token}
        )
        assert resp.status == 200
        assert resp.json() == {"topics": []}


def test_single_bucket_falls_back_to_term_frequency(tmp_path: Path) -> None:
    store = Store(tmp_path / "single.db", "fake", _DIM, vector_quant="int8")
    try:
        _add_doc(
            store,
            "/course/algorithms/week3/notes.md",
            ["dijkstra dijkstra dijkstra shortest path relaxation"],
            module="algorithms",
            week=3,
        )
        topics = extract_week_topics(store, top_k=3)
    finally:
        store.close()

    assert len(topics) == 1
    assert topics[0]["module"] == "algorithms"
    assert topics[0]["week"] == 3
    assert topics[0]["doc_count"] == 1
    assert topics[0]["terms"][0] == "dijkstra"
    assert len(topics[0]["terms"]) == 3


# --------------------------------------------------------------------------
# Web API (/api/topics) tests
# --------------------------------------------------------------------------


def test_topics_endpoint_auth_and_method_enforcement(tmp_path: Path) -> None:
    db_path = tmp_path / "index.db"
    _build_course_store(db_path).close()
    cfg_path = _write_config(tmp_path, db_path)

    with _running_service_server(cfg_path) as (server, token):
        # Missing token -> 403 forbidden (Seekr web security contract).
        no_token = _request(server, "GET", "/api/topics")
        assert no_token.status == 403
        assert no_token.json()["error"]["code"] == "forbidden"
        assert not no_token.header("access-control-allow-origin")
        assert no_token.one_header("cache-control") == "no-store"

        # Wrong token -> 403 forbidden.
        wrong_token = _request(
            server, "GET", "/api/topics", headers={"X-Seekr-Token": "wrong-token"}
        )
        assert wrong_token.status == 403
        assert wrong_token.json()["error"]["code"] == "forbidden"

        # Bad Host header -> 403 forbidden.
        bad_host = _request(
            server,
            "GET",
            "/api/topics",
            headers={"Host": f"localhost:{server.bound_port}", "X-Seekr-Token": token},
        )
        assert bad_host.status == 403
        assert bad_host.json()["error"]["code"] == "forbidden"

        # Bad Origin header -> 403 forbidden.
        bad_origin = _request(
            server,
            "GET",
            "/api/topics",
            headers={"Origin": "http://evil.example", "X-Seekr-Token": token},
        )
        assert bad_origin.status == 403
        assert bad_origin.json()["error"]["code"] == "forbidden"

        # Cross-site fetch metadata rejected even with a valid token.
        cross_site = _request(
            server,
            "GET",
            "/api/topics",
            headers={"X-Seekr-Token": token, "Sec-Fetch-Site": "cross-site"},
        )
        assert cross_site.status == 403
        assert cross_site.json()["error"]["code"] == "forbidden"

        # Wrong methods -> 405 method_not_allowed with no CORS headers.
        for method in ("POST", "OPTIONS", "DELETE"):
            resp = _request(server, method, "/api/topics", headers={"X-Seekr-Token": token})
            assert resp.status == 405, method
            assert resp.json()["error"]["code"] == "method_not_allowed"
            assert not any(name.startswith("access-control-") for name in resp.headers)


def test_topics_endpoint_schema_filtering_and_parameter_clamping(tmp_path: Path) -> None:
    db_path = tmp_path / "index.db"
    store = _build_course_store(db_path)
    # Add a bucket with 25 distinct words so top_k upper clamping (20) is exercised.
    many_words = " ".join(f"concept{idx:02d}" for idx in range(25))
    _add_doc(
        store,
        "/course/chemistry/week4/notes.md",
        [many_words],
        module="chemistry",
        week=4,
    )
    store.close()
    cfg_path = _write_config(tmp_path, db_path)

    with _running_service_server(cfg_path) as (server, token):
        auth = {"X-Seekr-Token": token}

        # Unfiltered request returns full JSON schema and security headers.
        resp = _request(server, "GET", "/api/topics", headers=auth)
        assert resp.status == 200
        assert resp.one_header("content-type") == "application/json; charset=utf-8"
        assert resp.one_header("cache-control") == "no-store"
        for name, value in SECURITY_HEADERS:
            assert resp.header(name) == [value]

        payload = resp.json()
        assert set(payload) == {"topics"}
        assert isinstance(payload["topics"], list)
        assert len(payload["topics"]) == 5
        for item in payload["topics"]:
            assert set(item) == {"module", "week", "doc_count", "terms"}
            assert isinstance(item["module"], str)
            assert item["week"] is None or isinstance(item["week"], int)
            assert isinstance(item["doc_count"], int) and item["doc_count"] >= 1
            assert isinstance(item["terms"], list)
            assert len(item["terms"]) <= 8

        # Module filtering (exact and URL-encoded display name).
        filtered = _request(
            server, "GET", "/api/topics?module=machine-learning&top_k=3", headers=auth
        )
        assert filtered.status == 200
        ml_topics = filtered.json()["topics"]
        assert [(t["module"], t["week"]) for t in ml_topics] == [
            ("machine-learning", 1),
            ("machine-learning", 5),
            ("machine-learning", None),
        ]
        assert all(len(t["terms"]) <= 3 for t in ml_topics)

        encoded = _request(
            server, "GET", "/api/topics?module=Machine%20Learning&top_k=3", headers=auth
        )
        assert encoded.status == 200
        assert encoded.json() == filtered.json()

        # Lower clamp: top_k <= 0 (including 30-digit negative) clamps to 1.
        huge_neg = "-" + "9" * 30
        for low in ("0", "-5", huge_neg):
            low_resp = _request(
                server, "GET", f"/api/topics?module=chemistry&top_k={low}", headers=auth
            )
            assert low_resp.status == 200, low
            assert len(low_resp.json()["topics"][0]["terms"]) == 1

        # Upper clamp: top_k > 20 (including 30-digit positive) clamps to 20.
        huge_pos = "9" * 30
        for high in ("99", huge_pos, f"%2B{huge_pos}"):
            high_resp = _request(
                server, "GET", f"/api/topics?module=chemistry&top_k={high}", headers=auth
            )
            assert high_resp.status == 200, high
            assert len(high_resp.json()["topics"][0]["terms"]) == 20

        # Malformed, non-integer, bad percent-escape, or invalid UTF-8 query params -> 400.
        for bad_target in (
            "/api/topics?",
            "/api/topics?top_k=abc",
            "/api/topics?top_k=3.5",
            "/api/topics?top_k=",
            "/api/topics?top_k=+",
            "/api/topics?top_k=-",
            "/api/topics?unknown=1",
            "/api/topics?top_k=2&top_k=5",
            "/api/topics?module=a&module=b",
            "/api/topics?module=bad%ZZescape",
            "/api/topics?module=trailing%",
            "/api/topics?module=short%2",
            "/api/topics?module=%FF",
            "/api/topics?module=%C0%AF",
            "/api/topics?top_k=%FF",
            f"/api/topics?X-Seekr-Token={token}",
        ):
            bad = _request(server, "GET", bad_target, headers=auth)
            assert bad.status == 400, bad_target
            assert bad.json()["error"]["code"] == "invalid_request"


def test_topics_endpoint_missing_and_empty_index(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, tmp_path / "missing.db")
    with _running_service_server(cfg_path) as (server, token):
        resp = _request(server, "GET", "/api/topics", headers={"X-Seekr-Token": token})
        assert resp.status == 200
        assert resp.json() == {"topics": []}


def test_topics_contract_dtos_and_docs() -> None:
    dto = WeekTopicDTO(module="ml", week=5, doc_count=2, terms=("backpropagation", "jacobian"))
    view = TopicsView(topics=(dto,))
    assert view.to_dict() == {
        "topics": [
            {
                "module": "ml",
                "week": 5,
                "doc_count": 2,
                "terms": ["backpropagation", "jacobian"],
            }
        ]
    }
    doc = (ROOT / "docs" / "web-api.md").read_text(encoding="utf-8")
    for needle in ("/api/topics", "top_k", "TopicsView", "WeekTopicDTO"):
        assert needle in doc, needle
