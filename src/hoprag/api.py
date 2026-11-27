from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from hoprag import __version__
from hoprag.config import Config
from hoprag.guard import GuardError
from hoprag.index import IndexNotFoundError, IndexSnapshot
from hoprag.ingest import IngestError, Ingestor, document_from_record, load_path
from hoprag.pipeline import Engine

log = logging.getLogger("hoprag.api")


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=100000)
    stream: bool = False
    use_cache: bool = True
    debug: bool = False


class DocumentIn(BaseModel):
    title: str = Field(default="", max_length=1000)
    body: str = Field(min_length=1)
    doc_id: str | None = Field(default=None, max_length=512)
    source: str = ""
    url: str = ""
    author: str = ""
    category: str = ""
    published_at: str = ""


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(default_factory=list)
    path: str | None = None
    prune: bool = False


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "hoprag_requests", "HTTP requests", ["route", "status"], registry=self.registry
        )
        self.latency = Histogram(
            "hoprag_request_seconds",
            "HTTP request latency",
            ["route"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64),
            registry=self.registry,
        )
        self.stages = Histogram(
            "hoprag_stage_seconds",
            "Pipeline stage latency",
            ["stage"],
            buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
            registry=self.registry,
        )
        self.answers = Counter(
            "hoprag_answers", "Answers by outcome", ["outcome"], registry=self.registry
        )
        self.chunks = Gauge("hoprag_index_chunks", "Chunks in the index", registry=self.registry)
        self.inflight = Gauge("hoprag_inflight", "Requests in flight", registry=self.registry)

    def observe_stage(self, stage: str, seconds: float) -> None:
        self.stages.labels(stage).observe(seconds)

    def outcome(self, answer: dict[str, Any]) -> None:
        if answer.get("cached"):
            self.answers.labels("cached").inc()
        self.answers.labels("abstained" if answer.get("abstained") else "answered").inc()


class AppState:
    def __init__(self, cfg: Config, engine: Engine | None, warmup: bool) -> None:
        self.cfg = cfg
        self.engine = engine
        self.warmup = warmup
        self.metrics = Metrics()
        self.limiter = asyncio.Semaphore(cfg.server.max_concurrency)
        self.ingest_lock = threading.Lock()
        self.load_error = ""

    def load(self) -> None:
        if self.engine is None:
            try:
                self.engine = Engine(self.cfg)
            except IndexNotFoundError as exc:
                self.load_error = str(exc)
                return
        self.engine.observer = self.metrics.observe_stage
        self.metrics.chunks.set(len(self.engine.snapshot))
        if self.warmup:
            self.engine.warm()

    def require_engine(self) -> Engine:
        if self.engine is None:
            raise HTTPException(503, self.load_error or "index is not loaded")
        return self.engine


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n".encode()


def create_app(cfg: Config, engine: Engine | None = None, warmup: bool = False) -> FastAPI:
    state = AppState(cfg, engine, warmup)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await run_in_threadpool(state.load)
        yield

    app = FastAPI(title="hoprag", version=__version__, lifespan=lifespan)
    app.state.core = state
    max_body = cfg.server.max_body_kb * 1024

    async def check_key(request: Request) -> None:
        expected = os.environ.get(cfg.server.api_key_env)
        if not expected:
            return
        given = request.headers.get("x-api-key", "")
        if not hmac.compare_digest(given.encode(), expected.encode()):
            raise HTTPException(401, "missing or wrong API key")

    @app.middleware("http")
    async def instrument(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        length = request.headers.get("content-length")
        route = request.url.path
        started = time.perf_counter()
        if length and length.isdigit() and int(length) > max_body:
            response = JSONResponse({"detail": "request body too large"}, status_code=413)
        else:
            state.metrics.inflight.inc()
            try:
                response = await call_next(request)
            finally:
                state.metrics.inflight.dec()
        elapsed = time.perf_counter() - started
        response.headers["x-request-id"] = request_id
        state.metrics.requests.labels(route, str(response.status_code)).inc()
        state.metrics.latency.labels(route).observe(elapsed)
        return response

    async def acquire() -> None:
        if not state.limiter.locked():
            await state.limiter.acquire()
            return
        try:
            await asyncio.wait_for(state.limiter.acquire(), timeout=cfg.server.queue_timeout_s)
        except TimeoutError as exc:
            raise HTTPException(503, "server is busy, try again") from exc

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        if state.engine is None:
            return JSONResponse({"status": "not ready", "detail": state.load_error}, 503)
        return JSONResponse({"status": "ready", "index_version": state.engine.snapshot.version})

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(state.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/index", dependencies=[Depends(check_key)])
    async def index_info() -> dict[str, Any]:
        engine = state.require_engine()
        snap = engine.snapshot
        cache = engine.cache
        return {
            "version": snap.version,
            "documents": len(snap.doc_ids),
            "chunks": len(snap),
            "sources": len(snap.sources),
            "embedding": snap.meta.get("embedding", ""),
            "created_at": snap.meta.get("created_at", ""),
            "cache": None if cache is None else {"size": len(cache), "hits": cache.hits},
        }

    @app.post("/v1/query", dependencies=[Depends(check_key)])
    async def query(body: QueryRequest):
        engine = state.require_engine()
        if len(body.question) > cfg.guard.max_query_chars:
            raise HTTPException(
                422, f"question is longer than {cfg.guard.max_query_chars} characters"
            )
        await acquire()
        if body.stream:
            return StreamingResponse(
                _stream(engine, body),
                media_type="text/event-stream",
                headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
            )
        try:
            result = await run_in_threadpool(engine.answer, body.question, None, body.use_cache)
        except GuardError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            log.exception("query failed")
            raise HTTPException(500, f"query failed: {exc}") from exc
        finally:
            state.limiter.release()
        payload = result.as_dict()
        if not body.debug:
            payload.pop("trace")
            payload.pop("raw")
        state.metrics.outcome(payload)
        return payload

    async def _stream(engine: Engine, body: QueryRequest) -> AsyncIterator[bytes]:
        try:
            events: Iterator[dict[str, Any]] = engine.stream(body.question, body.use_cache)
            async for item in iterate_in_threadpool(events):
                data = item["data"]
                if item["event"] == "done":
                    state.metrics.outcome(data)
                    if not body.debug:
                        data = {k: v for k, v in data.items() if k not in ("trace", "raw")}
                yield _sse(item["event"], data)
        finally:
            state.limiter.release()

    @app.post("/v1/ingest", dependencies=[Depends(check_key)])
    async def ingest(body: IngestRequest) -> dict[str, Any]:
        if body.path and not cfg.server.allow_path_ingest:
            raise HTTPException(403, "path ingest is disabled (server.allow_path_ingest)")
        if not body.documents and not body.path:
            raise HTTPException(422, "send documents or a path")
        if not state.ingest_lock.acquire(blocking=False):
            raise HTTPException(409, "another ingest is running")
        try:
            report = await run_in_threadpool(_run_ingest, state, body)
        except IngestError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            state.ingest_lock.release()
        return report

    return app


def _run_ingest(state: AppState, body: IngestRequest) -> dict[str, Any]:
    cfg = state.cfg
    if body.prune and not body.path:
        raise IngestError("prune needs a path so the full document set is known")
    docs = [document_from_record(d.model_dump(exclude_none=True)) for d in body.documents]
    if body.path:
        docs.extend(load_path(Path(body.path), cfg))
    hub = state.engine.hub if state.engine is not None else None
    report = Ingestor(cfg, hub).ingest(docs, prune=body.prune)
    snapshot = IndexSnapshot.load(cfg.index_dir, cfg.index.quantization, cfg.index.rescore_factor)
    if state.engine is None:
        state.engine = Engine(cfg, snapshot)
        state.engine.observer = state.metrics.observe_stage
        state.load_error = ""
    else:
        state.engine.reload(snapshot)
    state.metrics.chunks.set(len(snapshot))
    return report.as_dict()
