"""Pinned topics persist independently of the index and use the token-protected API."""

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from seekr.web_contract import ApiError
from test_web_server import fetch_token, json_headers, request, running_server
from test_web_service import _root, _service, _wait_job, _write_config, _write_docs


@pytest.fixture
def app(tmp_path, monkeypatch):
    state = tmp_path / "state"
    monkeypatch.setenv("SEEKR_STATE_DIR", str(state))
    docs = _root(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(docs, target_is_directory=True)
    with (
        _service(_write_config(tmp_path, roots=[alias]), tmp_path) as service,
        running_server(service) as (server, _),
    ):
        token = fetch_token(server)

        def call(method="GET", payload=None, path="/api/pins"):
            return request(
                server,
                method,
                path,
                headers=json_headers(token),
                body=json.dumps(payload).encode() if payload is not None else None,
            )

        yield call, state / "pinned_topics.json", docs, service


def test_atomic_pin_storage_and_recovery(app, monkeypatch):
    call, path, _, _ = app
    path.parent.mkdir(exist_ok=True)
    path.write_text("broken JSON")
    assert call().json() == {"pins": []}
    writes = []
    replace = os.replace

    def track_replace(src, dst):
        if Path(dst) == path:
            assert Path(src) != path and Path(src).parent == path.parent
            writes.append(json.loads(Path(src).read_text()))
        replace(src, dst)

    monkeypatch.setattr(os, "replace", track_replace)
    response = call("POST", {"query": "  Straße  "})
    assert response.status == 201
    data = response.json()
    pin = data["pin"]
    assert pin["query"] == "Straße" and pin["spread"] == [] and data["created"]
    assert datetime.fromisoformat(pin["created_at"]).tzinfo
    assert writes and json.loads(path.read_text()) == writes[0]
    assert call("POST", {"query": "STRASSE"}).json() == {"created": False, "pin": pin}
    assert call().json() == {"pins": [pin]}
    assert call("DELETE", {"query": " strasse "}).json() == {"removed": True}
    assert call("DELETE", {"query": "Straße"}).json() == {"removed": False}
    assert call().json() == {"pins": []}


def test_pin_limits(app):
    call, *_ = app
    for method in ("POST", "DELETE"):
        for payload in (
            {},
            {"query": 1},
            {"query": "  "},
            {"query": "x" * 201},
            {"query": "ok", "extra": 1},
        ):
            response = call(method, payload)
            assert (response.status, response.json()["error"]["code"]) == (400, "invalid_request")
    for i in range(50):
        assert call("POST", {"query": str(i)}).status == 201
    assert call("POST", {"query": "49"}).json()["created"] is False
    response = call("POST", {"query": "overflow"})
    assert (response.status, response.json()["error"]["code"]) == (409, "pins_limit")
    assert len(call().json()["pins"]) == 50


@pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
def test_pins_security(method):
    with running_server() as (server, _):
        headers = json_headers(fetch_token(server))
        for overrides in (
            {"Host": "example.invalid"},
            {"Origin": "https://example.invalid"},
            {"Sec-Fetch-Site": "cross-site"},
            {"X-Seekr-Token": "wrong"},
            {"X-Seekr-Token": None},
        ):
            supplied = {k: v for k, v in (headers | overrides).items() if v is not None}
            response = request(server, method, "/api/pins", headers=supplied)
            assert (response.status, response.json()["error"]["code"]) == (403, "forbidden")
        assert request(server, method, "/api/pins?q=x", headers=headers).status == 400
        if method == "GET":
            assert request(server, method, "/api/pins", headers=headers, body=b"{}").status == 400


def test_pinned_spread_tracks_index(app):
    call, _, docs, service = app
    assert call("POST", {"query": "entropy"}).json()["pin"]["spread"] == []
    for week in (1, 2):
        _write_docs(docs, {f"math/week{week}/notes.md": "# Entropy\n\nentropy in probability."})
        assert _wait_job(service, service.start_index()).state == "succeeded"
        spread = call().json()["pins"][0]["spread"]
        assert {(g["module"], g["week"]) for g in spread} == {
            ("math", i) for i in range(1, week + 1)
        }


def test_roots_include_canonical_alias(app):
    call, _, docs, _ = app
    roots = call(path="/api/roots").json()
    assert roots["roots"] != roots["resolved_roots"] == [str(docs.resolve())]


def test_duplicate_uses_original_query_for_live_spread(app):
    call, _, docs, service = app
    _write_docs(docs, {"math/week1/road.md": "# Straße\n\nStraße"})
    assert _wait_job(service, service.start_index()).state == "succeeded"
    pin = call("POST", {"query": "Straße"}).json()["pin"]
    assert pin["spread"]
    assert call("POST", {"query": "STRASSE"}).json() == {"created": False, "pin": pin}


@pytest.mark.parametrize(
    "failure",
    [
        ApiError(409, "busy", "index is locked"),
        ApiError(409, "incompatible_index", "schema changed"),
        ApiError(503, "index_unavailable", "index is unavailable"),
        FileNotFoundError("index was removed"),
        PermissionError("index cannot be read"),
        sqlite3.DatabaseError("file is not a database"),
    ],
)
def test_index_failure_preserves_pin_and_returns_empty_spread(app, monkeypatch, failure):
    call, path, _, service = app
    saved_at_lookup = []

    def unavailable(request):
        saved = json.loads(path.read_text()) if path.exists() else []
        saved_at_lookup.append(any(pin["query"] == request.query for pin in saved))
        raise failure

    monkeypatch.setattr(service, "search", unavailable)
    created = call("POST", {"query": "entropy"})
    assert created.status == 201
    pin = created.json()["pin"]
    assert pin["query"] == "entropy" and pin["spread"] == []
    listed = call()
    assert listed.status == 200
    assert listed.json() == {"pins": [pin]}
    assert saved_at_lookup == [True, True]
