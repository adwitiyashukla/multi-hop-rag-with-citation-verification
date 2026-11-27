from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from hoprag.config import Config
from hoprag.index import IndexSnapshot
from hoprag.models import ModelHub
from hoprag.routing import Route, SourceMatcher, plan_routes
from hoprag.text import terms
from hoprag.tracing import Trace


@dataclass(frozen=True)
class Hit:
    row: int
    score: float
    rerank: float | None = None
    sparse_rank: int | None = None
    dense_rank: int | None = None
    route: int = 0


@dataclass
class Retrieval:
    query: str
    routes: list[Route]
    hits: list[Hit]
    confidence: float
    per_route: list[list[Hit]] = field(default_factory=list)


def rrf_fuse(rankings: Sequence[tuple[np.ndarray, float]], k: int) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ids, weight in rankings:
        if weight <= 0:
            continue
        for rank, row in enumerate(ids.tolist(), start=1):
            scores[row] = scores.get(row, 0.0) + weight / (k + rank)
    return scores


def weighted_fuse(runs: Sequence[tuple[np.ndarray, np.ndarray, float]]) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ids, values, weight in runs:
        if weight <= 0 or ids.size == 0:
            continue
        lo, hi = float(values.min()), float(values.max())
        span = hi - lo
        norm = np.ones_like(values) if span <= 1e-12 else (values - lo) / span
        for row, value in zip(ids.tolist(), norm.tolist(), strict=True):
            scores[row] = scores.get(row, 0.0) + weight * value
    return scores


def mmr_select(
    rows: list[int], relevance: np.ndarray, similarity: np.ndarray, k: int, lam: float
) -> list[int]:
    if not rows:
        return []
    lo, hi = float(relevance.min()), float(relevance.max())
    rel = np.ones_like(relevance) if hi - lo <= 1e-12 else (relevance - lo) / (hi - lo)
    chosen: list[int] = []
    remaining = list(range(len(rows)))
    while remaining and len(chosen) < k:
        if chosen:
            penalty = similarity[np.ix_(remaining, chosen)].max(axis=1)
        else:
            penalty = np.zeros(len(remaining))
        values = lam * rel[remaining] - (1.0 - lam) * penalty
        best = remaining[int(np.argmax(values))]
        chosen.append(best)
        remaining.remove(best)
    return chosen


class Retriever:
    def __init__(self, snapshot: IndexSnapshot, hub: ModelHub, cfg: Config) -> None:
        self.snapshot = snapshot
        self.hub = hub
        self.cfg = cfg
        self.matcher = SourceMatcher(snapshot.sources) if snapshot.sources else None
        self.dates = {s: snapshot.dates_for(s) for s in snapshot.sources}
        self.contextual = cfg.chunking.contextual_header

    def with_config(self, cfg: Config) -> Retriever:
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone.cfg = cfg
        clone.hub = self.hub.share_with(cfg)
        return clone

    def plan(self, query: str, broaden: bool = False) -> list[Route]:
        r = self.cfg.routing
        if not r.enabled:
            return [Route()]
        routes = plan_routes(
            query,
            self.matcher,
            self.dates,
            use_dates=r.use_dates and not broaden,
            global_route=r.global_route or broaden,
            max_routes=r.max_routes,
        )
        return routes

    def _legs(self, qterms: list[str], qvec: np.ndarray | None, route: Route):
        cfg = self.cfg.retrieval
        mask = self.snapshot.mask(route.sources, route.dates)
        sparse_ids = np.empty(0, dtype=np.int64)
        sparse_scores = np.empty(0, dtype=np.float32)
        dense_ids = np.empty(0, dtype=np.int64)
        dense_scores = np.empty(0, dtype=np.float32)
        if cfg.fusion != "dense":
            sparse_ids, sparse_scores = self.snapshot.bm25.search(qterms, cfg.sparse_k, mask)
        if cfg.fusion != "sparse" and qvec is not None:
            dense_ids, dense_scores = self.snapshot.vectors.search(qvec, cfg.dense_k, mask)
        return sparse_ids, sparse_scores, dense_ids, dense_scores

    def _fuse(self, legs) -> list[Hit]:
        cfg = self.cfg.retrieval
        sparse_ids, sparse_scores, dense_ids, dense_scores = legs
        if cfg.fusion == "sparse":
            fused = dict(zip(sparse_ids.tolist(), sparse_scores.tolist(), strict=True))
        elif cfg.fusion == "dense":
            fused = dict(zip(dense_ids.tolist(), dense_scores.tolist(), strict=True))
        elif cfg.fusion == "rrf":
            fused = rrf_fuse(
                [(sparse_ids, cfg.sparse_weight), (dense_ids, cfg.dense_weight)], cfg.rrf_k
            )
        else:
            fused = weighted_fuse(
                [
                    (sparse_ids, sparse_scores, cfg.sparse_weight),
                    (dense_ids, dense_scores, cfg.dense_weight),
                ]
            )
        sparse_rank = {row: i + 1 for i, row in enumerate(sparse_ids.tolist())}
        dense_rank = {row: i + 1 for i, row in enumerate(dense_ids.tolist())}
        ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[: cfg.fused_k]
        return [
            Hit(row, float(score), None, sparse_rank.get(row), dense_rank.get(row))
            for row, score in ordered
        ]

    def _rerank(
        self, query: str, hits: list[Hit], cache: dict[tuple[str, int], float]
    ) -> list[Hit]:
        reranker = self.hub.reranker
        if reranker is None or not hits or self.cfg.reranker.role != "rank":
            return hits
        head = hits[: self.cfg.reranker.top_n]
        tail = hits[self.cfg.reranker.top_n :]
        missing = [h.row for h in head if (query, h.row) not in cache]
        if missing:
            texts = [self.snapshot.chunks[row].index_text(self.contextual) for row in missing]
            for row, value in zip(missing, reranker.score(query, texts).tolist(), strict=True):
                cache[(query, row)] = float(value)
        scored = [
            replace(h, rerank=cache[(query, h.row)], score=cache[(query, h.row)]) for h in head
        ]
        scored.sort(key=lambda h: (-h.score, h.row))
        floor = scored[-1].score if scored else 0.0
        demoted = [replace(h, score=floor - 1.0 - i) for i, h in enumerate(tail)]
        return scored + demoted

    def _score(self, query: str, hits: list[Hit], cache: dict[tuple[str, int], float]) -> list[Hit]:
        reranker = self.hub.reranker
        if reranker is None or not hits or self.cfg.reranker.role != "confidence":
            return hits
        missing = [h.row for h in hits if (query, h.row) not in cache]
        if missing:
            texts = [self.snapshot.chunks[row].index_text(self.contextual) for row in missing]
            for row, value in zip(missing, reranker.score(query, texts).tolist(), strict=True):
                cache[(query, row)] = float(value)
        return [replace(h, rerank=cache[(query, h.row)]) for h in hits]

    def _diversify(self, hits: list[Hit], k: int) -> list[Hit]:
        lam = self.cfg.retrieval.mmr_lambda
        if lam >= 1.0 or len(hits) <= 1:
            return hits[:k]
        rows = [h.row for h in hits]
        relevance = np.asarray([h.score for h in hits], dtype=np.float64)
        similarity = self.snapshot.vectors.similarity(np.asarray(rows), np.asarray(rows))
        order = mmr_select(rows, relevance, similarity, k, lam)
        return [hits[i] for i in order]

    def route_search(
        self,
        query: str,
        route: Route,
        index: int,
        qterms: list[str],
        qvec: np.ndarray | None,
        cache: dict[tuple[str, int], float],
    ) -> list[Hit]:
        hits = self._fuse(self._legs(qterms, qvec, route))
        hits = self._rerank(query, hits, cache)
        hits = self._diversify(hits, self.cfg.retrieval.final_k)
        return [replace(h, route=index) for h in hits]

    def query_vector(self, query: str) -> np.ndarray | None:
        if self.cfg.retrieval.fusion == "sparse":
            return None
        return self.hub.embedder.embed_queries([query])[0]

    def search(
        self,
        query: str,
        routes: list[Route] | None = None,
        k: int | None = None,
        trace: Trace | None = None,
        cache: dict[tuple[str, int], float] | None = None,
        vector: np.ndarray | None = None,
    ) -> Retrieval:
        trace = trace or Trace()
        k = k or self.cfg.retrieval.final_k
        cache = {} if cache is None else cache
        routes = routes if routes is not None else self.plan(query)
        with trace.span("embed_query"):
            qvec = self.query_vector(query) if vector is None else vector
        qterms = terms(query)
        per_route = []
        with trace.span("retrieve", routes=len(routes)):
            for i, route in enumerate(routes):
                per_route.append(self.route_search(query, route, i, qterms, qvec, cache))
        hits = merge_routes(per_route, routes, k, self.snapshot, self.cfg.routing.merge)
        with trace.span("score", hits=len(hits)):
            hits = self._score(query, hits, cache)
        return Retrieval(query, routes, hits, self.confidence(hits), per_route)

    def confidence(self, hits: list[Hit]) -> float:
        reranked = [h.rerank for h in hits if h.rerank is not None]
        reranker = self.hub.reranker if reranked else None
        if reranker is not None:
            return float(reranker.probability(np.asarray([max(reranked)]))[0])
        return 1.0 if hits else 0.0


def merge_routes(
    per_route: list[list[Hit]],
    routes: list[Route],
    k: int,
    snapshot: IndexSnapshot,
    mode: str = "interleave",
) -> list[Hit]:
    if len(per_route) == 1:
        return per_route[0][:k]
    if mode == "score":
        best: dict[int, Hit] = {}
        for hits in per_route:
            for hit in hits:
                if hit.row not in best or hit.score > best[hit.row].score:
                    best[hit.row] = hit
        heads = {hits[0].row for hits in per_route if hits}
        ordered = sorted(best.values(), key=lambda h: (h.row not in heads, -h.score, h.row))
        return ordered[:k]
    order = sorted(
        range(len(per_route)),
        key=lambda i: (routes[i].is_global, -(per_route[i][0].score if per_route[i] else -1e9), i),
    )
    picked: list[Hit] = []
    seen_rows: set[int] = set()
    seen_docs: set[int] = set()
    deferred: list[Hit] = []
    pointers = [0] * len(per_route)
    while len(picked) < k:
        progressed = False
        for i in order:
            quota = routes[i].weight
            hits = per_route[i]
            while quota > 0 and pointers[i] < len(hits) and len(picked) < k:
                hit = hits[pointers[i]]
                pointers[i] += 1
                progressed = True
                if hit.row in seen_rows:
                    continue
                doc = int(snapshot.doc_of[hit.row])
                if doc in seen_docs:
                    deferred.append(hit)
                    continue
                picked.append(hit)
                seen_rows.add(hit.row)
                seen_docs.add(doc)
                quota -= 1
        if not progressed:
            break
    for hit in deferred:
        if len(picked) >= k:
            break
        if hit.row not in seen_rows:
            picked.append(hit)
            seen_rows.add(hit.row)
    return picked[:k]
