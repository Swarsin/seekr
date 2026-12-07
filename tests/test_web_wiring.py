"""Search wiring for material types and spelling suggestions.

Covers the ``POST /api/search`` ``material`` filter, the per-hit
``material_type`` field and the response-level ``did_you_mean`` list, through
both the HTTP layer (with the synthetic backend) and the real web service
(with a temporary index and :class:`seekr.embed.FakeEmbedder`).  Everything is
offline.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from _platform import legacy_daemon_only
from seekr.embed import FakeEmbedder
from seekr.web_contract import ApiError, HitDTO, SearchRequest, SearchResult
from seekr.web_service import WebService
from test_web_server import fetch_token, json_headers, request, running_server
from web_fixtures import FakeWebBackend


def _write_config(tmp_path: Path, roots: list[Path]) -> Path:
    lines = [
        'embed_model = "fake"',
        f"db_path = {json.dumps(str(tmp_path / 'index.db'))}",
        'vector_quant = "int8"',
        "roots = [" + ", ".join(json.dumps(str(root)) for root in roots) + "]",
    ]
    path = tmp_path / "config.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _indexed_service(tmp_path: Path, files: dict[str, str], **options: object) -> WebService:
    docs = tmp_path / "docs"
    for relative, content in files.items():
        target = docs / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    embedder = FakeEmbedder(dim=64)
    options.setdefault("daemon_socket_path", tmp_path / "seekr.sock")
    options.setdefault("daemon_probe", lambda _path: False)
    service = WebService(
        _write_config(tmp_path, [docs]),
        embedder_factory=lambda _cfg: embedder,
        **options,
    )
    job_id = service.start_index()
    deadline = time.monotonic() + 10.0
    while service.job(job_id).state == "running":
        assert time.monotonic() < deadline, "index job did not finish"
        time.sleep(0.01)
    assert service.job(job_id).state == "succeeded"
    return service


def _search(server, token: str, payload: dict[str, object]):
    return request(
        server,
        "POST",
        "/api/search",
        headers=json_headers(token),
        body=json.dumps(payload).encode(),
    )


# -- wire shape -------------------------------------------------------------


def test_hit_and_result_always_serialize_the_new_fields() -> None:
    hit = HitDTO(
        chunk_id=1, path="/n/a.md", locator="", loc_start=0.0, snippet="s", score=1.0,
        kind="markdown",
    )
    assert hit.to_dict()["material_type"] is None
    typed = HitDTO(
        chunk_id=1, path="/n/a.md", locator="", loc_start=0.0, snippet="s", score=1.0,
        kind="markdown", material_type="lab",
    )
    assert typed.to_dict()["material_type"] == "lab"

    assert SearchResult(hits=(), took_ms=1.0).to_dict() == {
        "hits": [], "took_ms": 1.0, "did_you_mean": [],
    }
    suggested = SearchResult(hits=(), took_ms=1.0, did_you_mean=("backpropagation",))
    assert suggested.to_dict()["did_you_mean"] == ["backpropagation"]


def test_material_is_not_a_get_hits_keyword() -> None:
    kwargs = SearchRequest("trees", material="lab").to_query_kwargs()
    assert "material" not in kwargs


# -- HTTP contract ----------------------------------------------------------


def test_http_material_is_canonicalised_and_reaches_the_backend() -> None:
    with running_server(FakeWebBackend()) as (server, backend):
        token = fetch_token(server)
        response = _search(server, token, {"query": "trees", "material": "Past paper"})
        assert response.status == 200
        assert response.json()["did_you_mean"] == []
        assert backend.calls[-1][1]["request"] == SearchRequest(
            query="trees", material="past_paper"
        )

        null_material = _search(server, token, {"query": "trees", "material": None})
        assert null_material.status == 200
        assert backend.calls[-1][1]["request"].material is None


@pytest.mark.parametrize("material", ["textbook", "", 3, True, ["lab"]])
def test_http_invalid_material_is_400_before_the_backend(material: object) -> None:
    with running_server(FakeWebBackend()) as (server, backend):
        token = fetch_token(server)
        response = _search(server, token, {"query": "trees", "material": material})
        assert response.status == 400
        error = response.json()["error"]
        assert error["code"] == "invalid_request"
        assert "material" in error["fields"]
        assert backend.calls == []


def test_http_material_search_keeps_the_security_contract() -> None:
    body = json.dumps({"query": "trees", "material": "lab"}).encode()
    with running_server(FakeWebBackend()) as (server, backend):
        no_token = request(
            server, "POST", "/api/search",
            headers={"Content-Type": "application/json"}, body=body,
        )
        assert no_token.status == 403
        assert no_token.json()["error"]["code"] == "forbidden"

        token = fetch_token(server)
        wrong_token = request(
            server, "POST", "/api/search",
            headers=json_headers("0" * len(token)), body=body,
        )
        assert wrong_token.status == 403

        cross_site = request(
            server, "POST", "/api/search",
            headers=json_headers(token, **{"Sec-Fetch-Site": "cross-site"}), body=body,
        )
        assert cross_site.status == 403

        foreign_origin = request(
            server, "POST", "/api/search",
            headers=json_headers(token, Origin="http://evil.example"), body=body,
        )
        assert foreign_origin.status == 403

        bad_host = request(
            server, "POST", "/api/search",
            headers=json_headers(token, Host="evil.example"), body=body,
        )
        assert bad_host.status == 403

        unknown_field = _search(server, token, {"query": "trees", "materials": "lab"})
        assert unknown_field.status == 400
        assert backend.calls == []


# -- real service -----------------------------------------------------------


_COURSE = {
    "lectures/week1-intro.md": "# Intro\n\ngradient descent basics\n",
    "past-papers/exam-2023.md": "# Exam\n\ngradient descent question\n",
    "labs/lab1.md": "# Lab\n\ngradient descent practice\n",
    "reading.md": "# Reading\n\ngradient descent overview\n",
}


@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
def test_every_hit_carries_its_material_type(tmp_path: Path, mode: str) -> None:
    service = _indexed_service(tmp_path, _COURSE)
    try:
        result = service.search(SearchRequest("gradient", mode=mode, k=10))
        by_name = {Path(hit.path).name: hit.material_type for hit in result.hits}
        assert by_name == {
            "week1-intro.md": "lecture",
            "exam-2023.md": "past_paper",
            "lab1.md": "lab",
            "reading.md": None,
        }
        for hit in result.to_dict()["hits"]:
            assert "material_type" in hit
    finally:
        service.shutdown()


@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
def test_material_filter_keeps_only_matching_hits(tmp_path: Path, mode: str) -> None:
    service = _indexed_service(tmp_path, _COURSE)
    try:
        result = service.search(SearchRequest("gradient", mode=mode, material="Past-paper"))
        assert [Path(hit.path).name for hit in result.hits] == ["exam-2023.md"]
        assert result.hits[0].material_type == "past_paper"
    finally:
        service.shutdown()


def test_material_filter_over_fetches_so_k_fills(tmp_path: Path) -> None:
    files = {
        f"lectures/lecture{i}.md": "# Lecture\n\n" + "entropy " * 8 + "\n" for i in range(12)
    }
    files["labs/lab1.md"] = "# Lab\n\nentropy once\n"
    files["labs/lab2.md"] = "# Lab\n\nentropy appears here too\n"
    service = _indexed_service(tmp_path, files)
    try:
        unfiltered = service.search(SearchRequest("entropy", mode="keyword", k=2))
        assert all(hit.material_type == "lecture" for hit in unfiltered.hits)

        labs = service.search(SearchRequest("entropy", mode="keyword", k=2, material="lab"))
        assert sorted(Path(hit.path).name for hit in labs.hits) == ["lab1.md", "lab2.md"]

        one = service.search(SearchRequest("entropy", mode="keyword", k=1, material="lab"))
        assert len(one.hits) == 1
    finally:
        service.shutdown()


def test_material_filter_applies_to_spread(tmp_path: Path) -> None:
    service = _indexed_service(tmp_path, _COURSE)
    try:
        result = service.search(
            SearchRequest("gradient", mode="keyword", material="lab", spread=True)
        )
        lab_ids = {hit.chunk_id for hit in result.hits}
        spread_ids = {cid for group in result.spread or () for cid in group["chunk_ids"]}
        assert spread_ids <= lab_ids
    finally:
        service.shutdown()


def test_service_rejects_an_invalid_material(tmp_path: Path) -> None:
    service = _indexed_service(tmp_path, _COURSE)
    try:
        with pytest.raises(ApiError) as err:
            service.search(SearchRequest("gradient", mode="keyword", material="textbook"))
        assert err.value.status == 400
        assert err.value.code == "invalid_request"
        assert "material" in (err.value.fields or {})
    finally:
        service.shutdown()


_TYPO_COURSE = {
    "ml/week3/backprop.md": "# Backprop\n\nbackpropagation through layers\n",
    "ml/week4/trees.md": "# Trees\n\ndecision trees and forests\n",
}


@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
def test_mistyped_query_returns_did_you_mean(tmp_path: Path, mode: str) -> None:
    service = _indexed_service(tmp_path, _TYPO_COURSE)
    try:
        result = service.search(SearchRequest("backpropogation", mode=mode))
        assert result.did_you_mean[:1] == ("backpropagation",)
        assert result.to_dict()["did_you_mean"][0] == "backpropagation"

        exact = service.search(SearchRequest("backpropagation", mode=mode))
        assert exact.did_you_mean == ()
        assert exact.to_dict()["did_you_mean"] == []
    finally:
        service.shutdown()


def test_did_you_mean_defaults_to_empty_without_a_local_searcher(tmp_path: Path) -> None:
    service = _indexed_service(tmp_path, _TYPO_COURSE)
    try:
        assert service.search(SearchRequest("   ")).to_dict()["did_you_mean"] == []
    finally:
        service.shutdown()

    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    empty = WebService(
        _write_config(empty_root, [empty_root]),
        embedder_factory=lambda _cfg: FakeEmbedder(dim=64),
        daemon_socket_path=empty_root / "seekr.sock",
        daemon_probe=lambda _path: False,
    )
    try:
        assert empty.search(SearchRequest("backpropogation")).did_you_mean == ()
    finally:
        empty.shutdown()


@legacy_daemon_only
def test_daemon_results_carry_an_empty_did_you_mean(tmp_path: Path) -> None:
    _indexed_service(tmp_path, _TYPO_COURSE).shutdown()
    daemon = WebService(
        tmp_path / "config.toml",
        embedder_factory=lambda _cfg: FakeEmbedder(dim=64),
        daemon_socket_path=tmp_path / "seekr.sock",
        daemon_probe=lambda _path: True,
        daemon_search=lambda *args, **kwargs: [],
    )
    try:
        result = daemon.search(SearchRequest("backpropogation", mode="hybrid"))
        assert result.to_dict() == {
            "hits": [], "took_ms": result.took_ms, "did_you_mean": [],
        }
    finally:
        daemon.shutdown()
