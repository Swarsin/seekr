"""Search wiring for material types and spelling suggestions.

Covers the ``POST /api/search`` and ``POST /api/similar`` ``material``
filter, the per-hit ``material_type`` field and the search-only
``did_you_mean`` list, through the HTTP layer (with the synthetic backend), the
real web service (with a temporary index and
:class:`seekr.embed.FakeEmbedder`), and real HTTP requests to a server backed by
that service.  Everything is offline.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from _platform import legacy_daemon_only
from seekr.embed import FakeEmbedder
from seekr.web_contract import ApiError, HitDTO, SearchRequest, SearchResult, SimilarRequest
from seekr.web_server import SeekrHTTPServer, create_server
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

    # Similarity has no typed words, so its result omits the field entirely.
    assert SearchResult(hits=(), took_ms=1.0, did_you_mean=None).to_dict() == {
        "hits": [], "took_ms": 1.0,
    }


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


# -- similar ------------------------------------------------------------------


def _similar(server, token: str, payload: dict[str, object]):
    return request(
        server,
        "POST",
        "/api/similar",
        headers=json_headers(token),
        body=json.dumps(payload).encode(),
    )


def test_http_similar_accepts_material_and_omits_did_you_mean(tmp_path: Path) -> None:
    # A platform-absolute path, so path validation passes on every OS and the
    # request reaches the material check.
    source = str(tmp_path / "a.md")
    with running_server(FakeWebBackend()) as (server, backend):
        token = fetch_token(server)
        response = _similar(server, token, {"path": source, "material": "Past paper"})
        assert response.status == 200
        assert set(response.json()) == {"hits", "took_ms"}
        assert backend.calls[-1][1]["request"] == SimilarRequest(
            path=source, material="past_paper"
        )


def test_http_similar_never_leaks_spread_or_did_you_mean(tmp_path: Path) -> None:
    hit = HitDTO(
        chunk_id=1, path=str(tmp_path / "b.md"), locator="", loc_start=0.0, snippet="s",
        score=1.0, kind="markdown",
    )
    noisy = SearchResult(
        hits=(hit,),
        took_ms=2.5,
        spread=({"module": "ml", "week": 1, "first": True, "chunk_ids": [1]},),
        did_you_mean=("entropy",),
    )
    with running_server(FakeWebBackend(similar_result=noisy)) as (server, _backend):
        token = fetch_token(server)
        response = _similar(server, token, {"path": str(tmp_path / "a.md")})
        assert response.status == 200
        assert response.json() == {"hits": [hit.to_dict()], "took_ms": 2.5}


@pytest.mark.parametrize("material", ["textbook", "", 3, ["lab"]])
def test_http_similar_invalid_material_is_400_before_the_backend(
    tmp_path: Path, material: object
) -> None:
    with running_server(FakeWebBackend()) as (server, backend):
        token = fetch_token(server)
        response = _similar(server, token, {"path": str(tmp_path / "a.md"), "material": material})
        assert response.status == 400
        error = response.json()["error"]
        assert error["code"] == "invalid_request"
        assert "material" in error["fields"]
        assert backend.calls == []


_SIMILAR_COURSE = {
    **{f"lectures/lecture{i}.md": f"# Lecture {i}\n\nentropy and information {i}\n" for i in range(10)},
    "labs/lab1.md": "# Lab\n\nentropy and information practice\n",
    "labs/lab2.md": "# Lab\n\nentropy and information exercise\n",
    "past-papers/exam-2023.md": "# Exam\n\nentropy and information question\n",
}


def test_service_similar_filters_by_material_with_over_fetch(tmp_path: Path) -> None:
    service = _indexed_service(tmp_path, _SIMILAR_COURSE)
    source = str((tmp_path / "docs" / "lectures" / "lecture0.md").resolve())
    try:
        everything = service.similar(SimilarRequest(path=source, k=50))
        assert {hit.material_type for hit in everything.hits} == {"lecture", "lab", "past_paper"}
        assert everything.did_you_mean is None
        assert "did_you_mean" not in everything.to_dict()

        labs = service.similar(SimilarRequest(path=source, k=10, material="lab"))
        assert sorted(Path(hit.path).name for hit in labs.hits) == ["lab1.md", "lab2.md"]
        assert {hit.material_type for hit in labs.hits} == {"lab"}

        one = service.similar(SimilarRequest(path=source, k=1, material="Past-paper"))
        assert [Path(hit.path).name for hit in one.hits] == ["exam-2023.md"]

        with pytest.raises(ApiError) as err:
            service.similar(SimilarRequest(path=source, material="textbook"))
        assert err.value.status == 400
        assert "material" in (err.value.fields or {})
    finally:
        service.shutdown()


# -- real HTTP end to end -------------------------------------------------------


@contextlib.contextmanager
def _serving(service: WebService) -> Iterator[SeekrHTTPServer]:
    server = create_server(service, port=0)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.02},
        name="seekr-wiring-test-serve",
        daemon=True,
    )
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        server.server_close()


def _browser_headers(server: SeekrHTTPServer, token: str) -> dict[str, str]:
    """Headers a same-origin page sends: exact Host and Origin, Fetch Metadata, token."""
    return {
        "Host": urlsplit(server.url).netloc,
        "Origin": server.url,
        "Sec-Fetch-Site": "same-origin",
        "Sec-Fetch-Mode": "cors",
        "Sec-Fetch-Dest": "empty",
        "X-Seekr-Token": token,
        "Content-Type": "application/json",
    }


def _post(server: SeekrHTTPServer, token: str, path: str, payload: dict[str, object]):
    return request(
        server,
        "POST",
        path,
        headers=_browser_headers(server, token),
        body=json.dumps(payload).encode(),
    )


def test_real_http_search_filters_material_and_suggests_spellings(tmp_path: Path) -> None:
    service = _indexed_service(tmp_path, {**_COURSE, **_TYPO_COURSE})
    try:
        with _serving(service) as server:
            token = fetch_token(server)
            for mode in ("keyword", "hybrid"):
                filtered = _post(
                    server, token, "/api/search",
                    {"query": "gradient", "mode": mode, "material": "Past paper"},
                )
                assert filtered.status == 200, filtered.text
                payload = filtered.json()
                assert set(payload) == {"hits", "took_ms", "did_you_mean"}
                assert [Path(hit["path"]).name for hit in payload["hits"]] == ["exam-2023.md"]
                assert [hit["material_type"] for hit in payload["hits"]] == ["past_paper"]

                typo = _post(server, token, "/api/search", {"query": "backpropogation", "mode": mode})
                assert typo.status == 200, typo.text
                assert typo.json()["did_you_mean"][:1] == ["backpropagation"]

            invalid = _post(server, token, "/api/search", {"query": "gradient", "material": "textbook"})
            assert invalid.status == 400
            assert invalid.json()["error"]["code"] == "invalid_request"
            assert "material" in invalid.json()["error"]["fields"]

            unauthenticated = request(
                server, "POST", "/api/search",
                headers={**_browser_headers(server, token), "X-Seekr-Token": "0" * len(token)},
                body=b'{"query": "gradient", "material": "lab"}',
            )
            assert unauthenticated.status == 403
    finally:
        service.shutdown()


def test_real_http_similar_filters_material_and_rejects_invalid(tmp_path: Path) -> None:
    service = _indexed_service(tmp_path, _SIMILAR_COURSE)
    source = str((tmp_path / "docs" / "lectures" / "lecture0.md").resolve())
    try:
        with _serving(service) as server:
            token = fetch_token(server)
            labs = _post(server, token, "/api/similar", {"path": source, "material": "lab"})
            assert labs.status == 200, labs.text
            payload = labs.json()
            assert set(payload) == {"hits", "took_ms"}
            assert sorted(Path(hit["path"]).name for hit in payload["hits"]) == ["lab1.md", "lab2.md"]
            assert {hit["material_type"] for hit in payload["hits"]} == {"lab"}

            invalid = _post(server, token, "/api/similar", {"path": source, "material": "textbook"})
            assert invalid.status == 400
            assert invalid.json()["error"]["code"] == "invalid_request"
            assert "material" in invalid.json()["error"]["fields"]
    finally:
        service.shutdown()


# -- quick search density in a real browser -------------------------------------

_QUICK_STUB = r"""
(function () {
  var names = ["lecture-04-gradient-descent.pdf", "exam-2023-paper.pdf", "lab3-backprop.ipynb",
    "revision-notes-week5.md", "coursework-2-brief.docx", "lecture-05-optimisers.pdf",
    "tutorial-sheet-6.pdf", "summary.md"];
  var types = ["lecture", "past_paper", "lab", "notes", "coursework", "lecture", "lab", "notes"];
  var hits = names.map(function (name, i) {
    return {chunk_id: i + 1, path: "/course/machine-learning/week" + (i + 1) + "/" + name,
      locator: "p.12", loc_start: 12, kind: "pdf", module: "machine-learning", week: i + 1,
      score: 1, highlights: __HIGHLIGHTS__, material_type: types[i],
      snippet: "backpropagation computes gradients layer by layer using the chain rule, " +
        "so every weight receives its share of the error signal from the output."};
  });
  var replies = {
    "/api/session": {token: "layout-token", limits: {}},
    "/api/status": {index: {state: "ready", documents: 8, chunks: 40}, model: {state: "ready"},
      daemon: {present: false}, config: {state: "ok", roots: 1},
      activity: {lane: "idle", job_id: null, watch_paused: false},
      service: {running: false, pid: null, version: null}},
    "/api/roots": {roots: ["/course"], config_path: "/c.toml", revision: "r"},
    "/api/course": {modules: [{name: "machine-learning", display: "machine learning", weeks: [1], files: 8}]},
    "/api/search": {hits: hits, took_ms: 3, did_you_mean: __SUGGESTIONS__},
  };
  window.fetch = function (url) {
    var key = String(url).split("?")[0];
    var data = Object.prototype.hasOwnProperty.call(replies, key) ? replies[key] : {};
    return Promise.resolve(new Response(JSON.stringify(data),
      {status: 200, headers: {"Content-Type": "application/json"}}));
  };
  function measure() {
    var results = document.getElementById("results").getBoundingClientRect();
    var bottom = Math.min(results.bottom, window.innerHeight);
    var complete = Array.prototype.filter.call(document.querySelectorAll("#hit-list .hit"),
      function (row) {
        var rect = row.getBoundingClientRect();
        return rect.top >= results.top - 0.5 && rect.bottom <= bottom + 0.5;
      }).length;
    var bar = document.getElementById("did-you-mean");
    var notices = document.querySelectorAll("#results-state .notice").length;
    window.parent.document.title = "layout rows=" + complete + " bar=" + (bar.hidden ? "hidden" : "shown") +
      " notices=" + notices + " viewport=" + window.innerWidth + "x" + window.innerHeight;
  }
  window.addEventListener("load", function () {
    setTimeout(function () {
      var query = document.getElementById("query");
      query.value = "parxing";
      query.dispatchEvent(new Event("input", {bubbles: true}));
      setTimeout(measure, 1500);
    }, 500);
  });
})();
"""


@pytest.mark.slow
@pytest.mark.parametrize(
    ("suggestions", "highlighted"),
    [
        (["backpropagation", "backpropagated", "backpropagating"], True),
        ([], True),
        # A hybrid typo search: suggestions plus semantic hits with no exact
        # word highlighted, which would also raise the low-confidence cue.
        (["parsing", "parking"], False),
        ([], False),
    ],
)
def test_quick_search_keeps_five_rows_with_the_spelling_bar(
    tmp_path: Path, suggestions: list[str], highlighted: bool
) -> None:
    import http.server
    import re
    import shutil
    import subprocess

    from test_browser_desktop_flows import _find_browser

    browser = _find_browser()
    if browser is None:
        pytest.skip("no Chromium/Chrome executable found for the layout test")
    assets = Path(__file__).resolve().parents[1] / "src" / "seekr" / "web_assets"
    page = (assets / "index.html").read_text(encoding="utf-8").replace(
        '<script src="/flows.js" defer></script>',
        '<script src="/layout-stub.js"></script>\n<script src="/flows.js" defer></script>',
        1,
    )
    files = {
        # The quick page runs in an exact 640x420 frame, whatever window
        # chrome the headless browser adds around its own viewport.
        "/frame": (
            (
                b'<!doctype html><html><head><title>pending</title></head>'
                b'<body style="margin:0"><iframe src="/quick" width="640" height="420" '
                b'style="border:0;display:block"></iframe></body></html>'
            ),
            "text/html",
        ),
        "/quick": (page.encode(), "text/html"),
        "/layout-stub.js": (
            _QUICK_STUB.replace("__SUGGESTIONS__", json.dumps(suggestions))
            .replace("__HIGHLIGHTS__", "[[0, 15]]" if highlighted else "[]")
            .encode(),
            "text/javascript",
        ),
        **{
            f"/{name}": ((assets / name).read_bytes(), kind)
            for name, kind in (
                ("app.js", "text/javascript"),
                ("flows.js", "text/javascript"),
                ("styles.css", "text/css"),
            )
        },
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body, kind = files.get(self.path, (b"", "text/plain"))
            self.send_response(200 if self.path in files else 404)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    profile = tmp_path / "profile"
    try:
        completed = subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                f"--user-data-dir={profile}",
                "--window-size=1000,800",
                "--virtual-time-budget=10000",
                "--dump-dom",
                f"http://127.0.0.1:{server.server_address[1]}/frame",
            ],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        server.server_close()
        shutil.rmtree(profile, ignore_errors=True)
    match = re.search(
        r"<title>layout rows=(\d+) bar=(\w+) notices=(\d+) viewport=(\d+)x(\d+)</title>",
        completed.stdout,
    )
    assert match, completed.stderr[-2000:]
    rows, bar, notices = int(match[1]), match[2], int(match[3])
    assert (int(match[4]), int(match[5])) == (640, 420)
    assert bar == ("shown" if suggestions else "hidden")
    # Quick search never stacks the spelling bar and the exact-words cue.
    assert notices == (0 if suggestions or highlighted else 1)
    assert rows >= 5, (
        f"only {rows} complete quick-search rows fit 640x420 "
        f"(spelling bar {bar}, {notices} notices)"
    )
