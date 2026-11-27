import json

import pytest
from fastapi.testclient import TestClient

from hoprag.api import create_app
from tests.conftest import FTX_QUESTION


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


@pytest.fixture
def client(indexed):
    with TestClient(create_app(indexed)) as c:
        yield c


def test_health_and_ready(client):
    assert client.get("/healthz").json()["status"] == "ok"
    ready = client.get("/readyz")
    assert ready.status_code == 200 and ready.json()["index_version"]
    info = client.get("/v1/index").json()
    assert info["documents"] == 8 and info["sources"] == 6
    assert info["cache"] == {"size": 0, "hits": 0}


def test_query_json(client):
    response = client.post("/v1/query", json={"question": FTX_QUESTION})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Sam Bankman-Fried"
    assert body["citations"]
    assert "trace" not in body and "raw" not in body
    assert response.headers["x-request-id"]
    debug = client.post(
        "/v1/query", json={"question": FTX_QUESTION, "debug": True, "use_cache": False}
    ).json()
    assert debug["trace"] and debug["raw"].startswith("Answer:")


def test_query_stream(client):
    response = client.post("/v1/query", json={"question": FTX_QUESTION, "stream": True})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert events[0][0] == "sources"
    assert events[-1][0] == "done"
    assert events[-1][1]["answer"] == "Sam Bankman-Fried"
    assert "trace" not in events[-1][1]


def test_bad_requests(client):
    assert client.post("/v1/query", json={"question": ""}).status_code == 422
    assert client.post("/v1/query", json={"question": "x" * 2001}).status_code == 422
    assert client.post("/v1/query", json={"question": "   "}).status_code == 422
    assert client.post("/v1/query", json={}).status_code == 422
    big = client.post(
        "/v1/query",
        content=b"{" + b" " * (1024 * 1024 + 10) + b"}",
        headers={"content-type": "application/json"},
    )
    assert big.status_code == 413


def test_metrics_after_traffic(client):
    client.post("/v1/query", json={"question": FTX_QUESTION})
    client.post("/v1/query", json={"question": FTX_QUESTION})
    text = client.get("/metrics").text
    assert 'hoprag_requests_total{route="/v1/query",status="200"} 2.0' in text
    assert 'hoprag_answers_total{outcome="cached"} 1.0' in text
    assert 'hoprag_stage_seconds_count{stage="retrieve"}' in text
    assert "hoprag_index_chunks" in text


def test_api_key_is_enforced(indexed, monkeypatch):
    monkeypatch.setenv("HOPRAG_API_KEY", "s3cret")
    with TestClient(create_app(indexed)) as c:
        assert c.post("/v1/query", json={"question": FTX_QUESTION}).status_code == 401
        wrong = {"x-api-key": "nope"}
        assert c.post("/v1/query", json={"question": "q"}, headers=wrong).status_code == 401
        ok = c.post("/v1/query", json={"question": FTX_QUESTION}, headers={"x-api-key": "s3cret"})
        assert ok.status_code == 200
        assert c.get("/healthz").status_code == 200


def test_ingest_documents_and_query(cfg):
    with TestClient(create_app(cfg)) as c:
        assert c.get("/readyz").status_code == 503
        assert c.post("/v1/query", json={"question": "anything"}).status_code == 503
        doc = {
            "title": "Tesla opens a factory",
            "body": "Tesla opened a new factory in Mexico on Monday to build cheaper cars.",
            "source": "Reuters",
            "published_at": "2023-09-01",
        }
        report = c.post("/v1/ingest", json={"documents": [doc]})
        assert report.status_code == 200 and report.json()["added"] == 1
        assert c.get("/readyz").status_code == 200
        answer = c.post("/v1/query", json={"question": "Where did Tesla open a factory?"}).json()
        assert answer["sources"][0]["title"] == "Tesla opens a factory"
        doc["body"] += " Production starts next year."
        again = c.post("/v1/ingest", json={"documents": [doc]}).json()
        assert again["updated"] == 1
        assert c.post("/v1/ingest", json={}).status_code == 422
        assert c.post("/v1/ingest", json={"path": "/tmp"}).status_code == 403
        assert c.post("/v1/ingest", json={"documents": [doc], "prune": True}).status_code == 422


def test_path_ingest_when_allowed(cfg, tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "a.md").write_text("# Release notes\n\nVersion 2 adds streaming answers.")
    allowed = cfg.override({"server.allow_path_ingest": True})
    with TestClient(create_app(allowed)) as c:
        report = c.post("/v1/ingest", json={"path": str(folder), "prune": True})
        assert report.status_code == 200 and report.json()["documents"] == 1
        missing = c.post("/v1/ingest", json={"path": str(tmp_path / "nope")})
        assert missing.status_code == 422


def test_busy_server_returns_503(indexed):
    slow = indexed.override({"server.max_concurrency": 1, "server.queue_timeout_s": 0.0})
    app = create_app(slow)
    with TestClient(app) as c:
        state = app.state.core

        async def hold():
            await state.limiter.acquire()

        c.portal.call(hold)
        busy = c.post("/v1/query", json={"question": FTX_QUESTION})
        assert busy.status_code == 503
        state.limiter.release()
        assert c.post("/v1/query", json={"question": FTX_QUESTION}).status_code == 200
