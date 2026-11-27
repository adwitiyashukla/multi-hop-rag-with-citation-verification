from __future__ import annotations

import hashlib
import json
import platform
import random
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from hoprag import __version__
from hoprag.bm25 import BM25Index
from hoprag.config import Config
from hoprag.datasets import (
    NULL_TYPE,
    QUESTION_TYPES,
    BeirData,
    Query,
    fetch_beir,
    load_beir,
    load_multihop,
)
from hoprag.evaluation import (
    answer_correct,
    auroc,
    binary_prf,
    bootstrap_ci,
    evidence_recall,
    exact_match,
    full_coverage,
    is_abstention,
    mrr_at_k,
    ndcg_at_k,
    official_lenient_correct,
    official_retrieval_scores,
    paired_permutation_test,
    percentile,
    recall_at_k,
    token_f1,
)
from hoprag.index import ChunkRecord, IndexSnapshot
from hoprag.models import ModelHub
from hoprag.pipeline import Engine
from hoprag.prompts import INSUFFICIENT, template_fingerprint
from hoprag.retrieval import Retriever
from hoprag.text import terms
from hoprag.tracing import Trace
from hoprag.vectors import VectorIndex
from hoprag.verify import parse_answer

Progress = Callable[[str, int, int], None]

RETRIEVAL_VARIANTS: dict[str, dict[str, Any]] = {
    "bm25": {"retrieval.fusion": "sparse", "reranker.backend": "none", "routing.enabled": False},
    "bm25+routing": {"retrieval.fusion": "sparse", "reranker.backend": "none"},
    "dense": {"retrieval.fusion": "dense", "reranker.backend": "none", "routing.enabled": False},
    "hybrid": {"reranker.backend": "none", "routing.enabled": False},
    "hybrid+routing": {"reranker.backend": "none"},
    "hybrid+rerank": {"routing.enabled": False, "reranker.role": "rank"},
    "hybrid+rerank+routing": {"reranker.role": "rank"},
    "dense-int8": {
        "retrieval.fusion": "dense",
        "reranker.backend": "none",
        "routing.enabled": False,
        "index.quantization": "int8",
    },
    "dense-binary": {
        "retrieval.fusion": "dense",
        "reranker.backend": "none",
        "routing.enabled": False,
        "index.quantization": "binary",
    },
}
DEFAULT_RETRIEVAL = [
    "bm25",
    "bm25+routing",
    "dense",
    "hybrid",
    "hybrid+routing",
    "hybrid+rerank",
    "hybrid+rerank+routing",
    "dense-int8",
    "dense-binary",
]

QA_VARIANTS: dict[str, dict[str, Any]] = {
    "full": {},
    "no-routing": {"routing.enabled": False},
    "single-round": {"agent.max_rounds": 1},
    "llm-decompose": {"agent.decompose": "llm"},
    "closed-book": {},
}
DEFAULT_QA = ["full", "no-routing", "closed-book"]

RETRIEVAL_COMPARISONS = [
    ("bm25", "bm25+routing"),
    ("bm25", "hybrid"),
    ("dense", "hybrid"),
    ("hybrid", "hybrid+routing"),
    ("bm25+routing", "hybrid+routing"),
    ("hybrid", "hybrid+rerank"),
    ("hybrid+routing", "hybrid+rerank+routing"),
    ("hybrid+rerank", "hybrid+rerank+routing"),
    ("dense", "dense-int8"),
    ("dense", "dense-binary"),
]

BEIR_VARIANTS: dict[str, dict[str, Any]] = {
    "bm25": {"retrieval.fusion": "sparse", "reranker.backend": "none"},
    "dense": {"retrieval.fusion": "dense", "reranker.backend": "none"},
    "hybrid": {"reranker.backend": "none"},
    "hybrid+rerank": {"reranker.top_n": 50, "reranker.role": "rank"},
}
BEIR_BASE = {
    "routing.enabled": False,
    "retrieval.sparse_k": 100,
    "retrieval.dense_k": 100,
    "retrieval.fused_k": 100,
    "retrieval.final_k": 100,
}


def _environment(cfg: Config) -> dict[str, Any]:
    info = {
        "hoprag": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config_fingerprint": cfg.fingerprint(),
    }
    try:
        import torch
        import transformers

        info["torch"] = torch.__version__
        info["transformers"] = transformers.__version__
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    return info


def _models(cfg: Config) -> dict[str, str]:
    return {
        "embedding": f"{cfg.embedding.backend}:{cfg.embedding.model}@{cfg.embedding.revision[:12]}",
        "reranker": f"{cfg.reranker.backend}:{cfg.reranker.model}@{cfg.reranker.revision[:12]}",
        "verifier": f"{cfg.verification.backend}:{cfg.verification.model}",
        "generator": f"{cfg.generation.backend}:{cfg.generation.model}",
    }


def _summary(values: list[float], samples: int, seed: int) -> dict[str, float]:
    mean, lo, hi = bootstrap_ci(values, samples, seed)
    return {"mean": round(mean, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


def _write(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")
    return path


def _variant_snapshot(snapshot: IndexSnapshot, cfg: Config) -> IndexSnapshot:
    if cfg.index.quantization == snapshot.vectors.quantization:
        return snapshot
    clone = object.__new__(IndexSnapshot)
    clone.__dict__.update(snapshot.__dict__)
    clone.vectors = VectorIndex(
        np.asarray(snapshot.vectors.vectors), cfg.index.quantization, cfg.index.rescore_factor
    )
    return clone


def _check_multihop_index(snapshot: IndexSnapshot, docs) -> None:
    wanted = {d.doc_id for d in docs}
    present = wanted & set(snapshot.doc_ids)
    if len(present) < 0.95 * len(wanted):
        raise RuntimeError(
            "the current index does not hold the MultiHop-RAG corpus; "
            "run `hoprag ingest --multihop` first"
        )


def run_retrieval(
    cfg: Config,
    variants: list[str] | None = None,
    limit: int | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    variants = variants or DEFAULT_RETRIEVAL
    unknown = [v for v in variants if v not in RETRIEVAL_VARIANTS]
    if unknown:
        raise ValueError(f"unknown retrieval variants: {', '.join(unknown)}")
    docs, queries = load_multihop(cfg.datasets_dir / "multihop")
    snapshot = IndexSnapshot.load(cfg.index_dir)
    _check_multihop_index(snapshot, docs)
    answerable = [q for q in queries if q.answerable][:limit]
    hub = ModelHub(cfg)
    base = Retriever(snapshot, hub, cfg)
    samples, seed = cfg.eval.bootstrap, cfg.eval.seed
    results = []
    per_query: dict[str, dict[str, list[float]]] = {}
    exact_top: dict[str, list[set[int]]] = {}
    official_dir = cfg.reports_dir / "multihop_official"
    timed = min(cfg.eval.latency_queries, len(answerable))
    score_caches: dict[str, dict[tuple[str, int], float]] = {}
    vector_caches: dict[str, dict[str, np.ndarray]] = {}
    for name in variants:
        vcfg = cfg.override(RETRIEVAL_VARIANTS[name])
        retriever = base.with_config(vcfg)
        retriever.snapshot = _variant_snapshot(snapshot, vcfg)
        scores = score_caches.setdefault(vcfg.fingerprint("reranker", "chunking"), {})
        vectors = vector_caches.setdefault(vcfg.fingerprint("embedding"), {})
        dense = vcfg.retrieval.fusion != "sparse"
        metrics: dict[str, list[float]] = defaultdict(list)
        latencies = []
        search_ms = []
        official_rows = []
        tops = []
        for i, q in enumerate(answerable, start=1):
            trace = Trace()
            if i <= timed:
                started = time.perf_counter()
                result = retriever.search(q.text, k=10, trace=trace)
                latencies.append((time.perf_counter() - started) * 1000)
                search_ms.append(trace.stage_ms("retrieve"))
            else:
                vector = vectors.get(q.text) if dense else None
                if dense and vector is None:
                    vector = vectors[q.text] = retriever.query_vector(q.text)
                result = retriever.search(q.text, k=10, trace=trace, cache=scores, vector=vector)
            chunks = [retriever.snapshot.chunks[h.row] for h in result.hits]
            texts = [c.text for c in chunks]
            doc_ids = [c.doc_id for c in chunks]
            tops.append({h.row for h in result.hits})
            gold = [e.fact for e in q.evidence]
            for key, value in official_retrieval_scores(texts, gold).items():
                metrics[key].append(value)
            metrics["evidence_recall@10"].append(evidence_recall(doc_ids, q.gold_docs, 10))
            metrics["evidence_recall@4"].append(evidence_recall(doc_ids, q.gold_docs, 4))
            metrics["full_coverage@10"].append(full_coverage(doc_ids, q.gold_docs, 10))
            official_rows.append(
                {
                    "query": q.text,
                    "answer": q.answer,
                    "question_type": q.qtype,
                    "retrieval_list": [{"text": t} for t in texts],
                    "gold_list": [asdict(e) for e in q.evidence],
                }
            )
            if progress:
                progress(name, i, len(answerable))
        exact_top[name] = tops
        per_query[name] = metrics
        official_dir.mkdir(parents=True, exist_ok=True)
        (official_dir / f"{name}.json").write_text(
            json.dumps(official_rows, ensure_ascii=True), encoding="utf-8"
        )
        entry: dict[str, Any] = {
            "variant": name,
            "overrides": RETRIEVAL_VARIANTS[name],
            "metrics": {k: _summary(v, samples, seed) for k, v in metrics.items()},
            "latency_ms": {
                "p50": round(percentile(latencies, 50), 2),
                "p95": round(percentile(latencies, 95), 2),
                "search_p50": round(percentile(search_ms, 50), 2),
            },
            "by_type": {},
        }
        for qtype in QUESTION_TYPES:
            idx = [j for j, q in enumerate(answerable) if q.qtype == qtype]
            if idx:
                entry["by_type"][qtype] = {
                    "n": len(idx),
                    "mrr@10": round(float(np.mean([metrics["mrr@10"][j] for j in idx])), 4),
                    "hits@10": round(float(np.mean([metrics["hits@10"][j] for j in idx])), 4),
                    "evidence_recall@10": round(
                        float(np.mean([metrics["evidence_recall@10"][j] for j in idx])), 4
                    ),
                }
        vec = retriever.snapshot.vectors
        entry["vector_bytes"] = vec.memory_bytes()
        if name.startswith("dense-") and "dense" in exact_top:
            overlap = [
                len(a & b) / max(len(b), 1) for a, b in zip(tops, exact_top["dense"], strict=True)
            ]
            entry["top10_overlap_with_float"] = round(float(np.mean(overlap)), 4)
        results.append(entry)
    comparisons = []
    for prev, cur in RETRIEVAL_COMPARISONS:
        if prev not in per_query or cur not in per_query:
            continue
        row = {"from": prev, "to": cur}
        for key in ("mrr@10", "map@10", "hits@4", "evidence_recall@10"):
            a, b = per_query[cur][key], per_query[prev][key]
            row[key] = {
                "delta": round(float(np.mean(a) - np.mean(b)), 4),
                "p_value": round(paired_permutation_test(a, b, samples, seed), 4),
            }
        comparisons.append(row)
    report = {
        "benchmark": "MultiHop-RAG retrieval",
        "queries": len(answerable),
        "latency_queries": timed,
        "index": {
            "version": snapshot.version,
            "chunks": len(snapshot),
            "documents": len(snapshot.doc_ids),
        },
        "models": _models(cfg),
        "environment": _environment(cfg),
        "variants": results,
        "comparisons": comparisons,
    }
    _write(cfg.reports_dir / "retrieval_multihop.json", report)
    return report


def sample_queries(queries: list[Query], per_type: int, seed: int) -> list[Query]:
    rng = random.Random(seed)
    picked = []
    for qtype in QUESTION_TYPES:
        pool = [q for q in queries if q.qtype == qtype]
        picked.extend(rng.sample(pool, min(per_type, len(pool))))
    return picked


def split_dev(queries: list[Query], fraction: float, seed: int) -> set[str]:
    rng = random.Random(seed + 1)
    dev = set()
    for qtype in QUESTION_TYPES:
        ids = sorted(q.qid for q in queries if q.qtype == qtype)
        rng.shuffle(ids)
        dev.update(ids[: int(round(len(ids) * fraction))])
    return dev


def _record(engine: Engine, q: Query, closed_book: bool) -> dict[str, Any]:
    result = engine.answer(q.text, use_cache=False, mode="closed_book" if closed_book else "rag")
    verification = result.verification or {}
    stages: dict[str, float] = defaultdict(float)
    for span in result.trace:
        stages[span["name"]] += span["ms"]
    by_n = {c.n: c.doc_id for c in result.sources}
    return {
        "qid": q.qid,
        "qtype": q.qtype,
        "gold": q.answer,
        "prediction": result.answer,
        "abstained": result.abstained,
        "reason": result.abstain_reason,
        "confidence": result.confidence,
        "rounds": result.rounds,
        "verified": bool(verification.get("passed")),
        "checked": bool(verification.get("checked")),
        "support": verification.get("support"),
        "claims": [
            {k: c[k] for k in ("text", "support", "supported", "joint", "evidence")}
            for c in verification.get("sentences", [])
        ],
        "cited_docs": [c.doc_id for c in result.citations],
        "model_cited_docs": [by_n[n] for n in parse_answer(result.raw).citations if n in by_n],
        "source_docs": [c.doc_id for c in result.sources],
        "gold_docs": sorted(q.gold_docs),
        "latency_ms": result.latency_ms,
        "stages": {k: round(v, 2) for k, v in stages.items()},
        "attempts": result.attempts,
        "raw": result.raw,
    }


def _load_done(path: Path, key: str) -> dict[str, dict]:
    done = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("run_key") == key:
                done[row["qid"]] = row
    return done


def _predict(row: dict, threshold: float = 0.0, abstain_unsupported: bool = False) -> str:
    unsupported = abstain_unsupported and row["checked"] and not row["verified"]
    if row["abstained"] or row["confidence"] < threshold or unsupported:
        return INSUFFICIENT
    return row["prediction"]


def _accuracy(rows: list[dict], threshold: float, abstain_unsupported: bool) -> float:
    if not rows:
        return 0.0
    hits = [answer_correct(_predict(r, threshold, abstain_unsupported), r["gold"]) for r in rows]
    return float(np.mean(hits))


def _choose_threshold(rows: list[dict], abstain_unsupported: bool = False) -> tuple[float, float]:
    candidates = sorted({0.0} | {round(r["confidence"], 4) for r in rows})
    best_t, best_acc = 0.0, -1.0
    for t in candidates:
        acc = _accuracy(rows, t, abstain_unsupported)
        if acc > best_acc + 1e-12:
            best_t, best_acc = t, acc
    return best_t, best_acc


def _policies(rows: list[dict], dev: set[str]) -> dict[str, Any]:
    dev_rows = [r for r in rows if r["qid"] in dev]
    test_rows = [r for r in rows if r["qid"] not in dev]
    out: dict[str, Any] = {"dev_n": len(dev_rows), "test_n": len(test_rows)}
    for name, strict in (("confidence_threshold", False), ("threshold_and_unsupported", True)):
        threshold, dev_acc = _choose_threshold(dev_rows, strict)
        out[name] = {
            "threshold": threshold,
            "dev_accuracy": round(dev_acc, 4),
            "test_accuracy": round(_accuracy(test_rows, threshold, strict), 4),
        }
    out["as_run"] = {"test_accuracy": round(_accuracy(test_rows, 0.0, False), 4)}
    out["abstain_unsupported"] = {"test_accuracy": round(_accuracy(test_rows, 0.0, True), 4)}
    return out


def _qa_metrics(rows: list[dict], samples: int, seed: int) -> dict[str, Any]:
    correct = [float(answer_correct(r["prediction"], r["gold"])) for r in rows]
    lenient = [float(official_lenient_correct(r["prediction"], r["gold"])) for r in rows]
    exact = [float(exact_match(r["prediction"], r["gold"])) for r in rows]
    f1 = [token_f1(r["prediction"], r["gold"]) for r in rows]
    is_null = [r["qtype"] == NULL_TYPE for r in rows]
    abstained = [bool(r["abstained"]) or is_abstention(r["prediction"]) for r in rows]
    answerable = [r for r in rows if r["qtype"] != NULL_TYPE]
    out: dict[str, Any] = {
        "n": len(rows),
        "accuracy": _summary(correct, samples, seed),
        "official_lenient_accuracy": _summary(lenient, samples, seed),
        "exact_match": round(float(np.mean(exact)), 4) if rows else 0.0,
        "token_f1": round(float(np.mean(f1)), 4) if rows else 0.0,
        "abstention": {k: round(v, 4) for k, v in binary_prf(abstained, is_null).items()},
        "abstain_rate": round(float(np.mean(abstained)), 4) if rows else 0.0,
        "by_type": {},
        "latency_ms": {
            "p50": round(percentile([r["latency_ms"] for r in rows], 50), 1),
            "p95": round(percentile([r["latency_ms"] for r in rows], 95), 1),
        },
    }
    for qtype in QUESTION_TYPES:
        sub = [i for i, r in enumerate(rows) if r["qtype"] == qtype]
        if sub:
            out["by_type"][qtype] = {
                "n": len(sub),
                "accuracy": round(float(np.mean([correct[i] for i in sub])), 4),
                "official_lenient_accuracy": round(float(np.mean([lenient[i] for i in sub])), 4),
            }
    confidences = [r["confidence"] for r in rows]
    if any(c > 0 for c in confidences):
        value = auroc([-c for c in confidences], [int(x) for x in is_null])
        out["null_detection_auroc"] = None if value is None else round(value, 4)
    for field, name in (("cited_docs", "citation"), ("model_cited_docs", "model_citation")):
        cited = [r for r in answerable if r.get(field) and not r["abstained"]]
        if cited:
            precision = [
                len(set(r[field]) & set(r["gold_docs"])) / len(set(r[field])) for r in cited
            ]
            out[f"{name}_precision"] = round(float(np.mean(precision)), 4)
            out[f"{name}_rate"] = round(len(cited) / max(len(answerable), 1), 4)
    with_sources = [r for r in answerable if r["gold_docs"]]
    if with_sources and any(r["source_docs"] for r in with_sources):
        recall = [
            len(set(r["source_docs"]) & set(r["gold_docs"])) / len(set(r["gold_docs"]))
            for r in with_sources
        ]
        out["context_evidence_recall"] = round(float(np.mean(recall)), 4)
    checked = [r for r in answerable if r["checked"] and not r["abstained"]]
    if checked:
        passed = [r for r in checked if r["verified"]]
        failed = [r for r in checked if not r["verified"]]
        out["verification"] = {
            "pass_rate": round(len(passed) / len(checked), 4),
            "accuracy_when_passed": round(
                float(np.mean([answer_correct(r["prediction"], r["gold"]) for r in passed])), 4
            )
            if passed
            else None,
            "accuracy_when_failed": round(
                float(np.mean([answer_correct(r["prediction"], r["gold"]) for r in failed])), 4
            )
            if failed
            else None,
        }
        supported = [c for r in checked for c in r.get("claims", []) if c["supported"]]
        if supported:
            out["verification"]["joint_share"] = round(
                sum(c["joint"] for c in supported) / len(supported), 4
            )
    rounds = Counter(r["rounds"] for r in rows)
    out["rounds"] = {str(k): v for k, v in sorted(rounds.items())}
    first = [
        float(
            answer_correct(
                r["attempts"][0]["answer"] if r.get("attempts") else r["prediction"], r["gold"]
            )
        )
        for r in rows
    ]
    retried = [i for i, r in enumerate(rows) if r["rounds"] > 1]
    out["first_round_accuracy"] = round(float(np.mean(first)), 4) if rows else 0.0
    out["retry"] = {
        "rate": round(len(retried) / len(rows), 4) if rows else 0.0,
        "fixed": sum(1 for i in retried if correct[i] > first[i]),
        "broken": sum(1 for i in retried if correct[i] < first[i]),
    }
    return out


def run_qa(
    cfg: Config,
    variants: list[str] | None = None,
    per_type: int | None = None,
    progress: Progress | None = None,
    engine_factory: Callable[[Config], Engine] | None = None,
) -> dict[str, Any]:
    variants = variants or DEFAULT_QA
    unknown = [v for v in variants if v not in QA_VARIANTS]
    if unknown:
        raise ValueError(f"unknown QA variants: {', '.join(unknown)}")
    docs, queries = load_multihop(cfg.datasets_dir / "multihop")
    per_type = per_type or cfg.eval.qa_per_type
    sample = sample_queries(queries, per_type, cfg.eval.seed)
    dev = split_dev(sample, cfg.eval.dev_fraction, cfg.eval.seed)
    base_cfg = cfg.override({"cache.enabled": False, "runtime.log_queries": False})
    samples, seed = cfg.eval.bootstrap, cfg.eval.seed
    shared: Engine | None = None
    results = []
    per_query: dict[str, list[float]] = {}
    for name in variants:
        vcfg = base_cfg.override(QA_VARIANTS[name])
        if engine_factory is not None:
            engine = engine_factory(vcfg)
        elif shared is None:
            engine = Engine(vcfg)
            _check_multihop_index(engine.snapshot, docs)
            shared = engine
        else:
            engine = Engine(vcfg, shared.snapshot, shared.hub.share_with(vcfg), shared._llm)
        run_key = hashlib.sha256(
            f"{name}|{vcfg.fingerprint()}|{engine.snapshot.version}|{template_fingerprint()}".encode()
        ).hexdigest()[:16]
        log_path = cfg.reports_dir / "qa_runs" / f"{name}.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        done = _load_done(log_path, run_key)
        rows = []
        with log_path.open("a", encoding="utf-8") as fh:
            for i, q in enumerate(sample, start=1):
                if q.qid in done:
                    rows.append(done[q.qid])
                else:
                    row = _record(engine, q, closed_book=name == "closed-book")
                    row["run_key"] = run_key
                    fh.write(json.dumps(row, ensure_ascii=True) + "\n")
                    fh.flush()
                    rows.append(row)
                if progress:
                    progress(name, i, len(sample))
        if shared is not None and engine is not shared:
            shared._llm = engine._llm
        metrics = _qa_metrics(rows, samples, seed)
        if name != "closed-book":
            metrics["policies"] = _policies(rows, dev)
        per_query[name] = [float(answer_correct(r["prediction"], r["gold"])) for r in rows]
        results.append(
            {
                "variant": name,
                "overrides": QA_VARIANTS[name],
                "metrics": metrics,
                "log": str(log_path),
            }
        )
    comparisons = []
    if "full" in per_query:
        for name, values in per_query.items():
            if name == "full":
                continue
            comparisons.append(
                {
                    "from": name,
                    "to": "full",
                    "accuracy_delta": round(float(np.mean(per_query["full"]) - np.mean(values)), 4),
                    "p_value": round(
                        paired_permutation_test(per_query["full"], values, samples, seed), 4
                    ),
                }
            )
    report = {
        "benchmark": "MultiHop-RAG question answering",
        "sample": {"per_type": per_type, "total": len(sample), "seed": cfg.eval.seed},
        "models": _models(cfg),
        "environment": _environment(cfg),
        "variants": results,
        "comparisons": comparisons,
    }
    _write(cfg.reports_dir / "qa_multihop.json", report)
    return report


def _beir_snapshot(
    data: BeirData, hub: ModelHub, cfg: Config, cache_dir: Path, progress: Progress | None
) -> IndexSnapshot:
    records = [
        ChunkRecord(i, d.doc_id, 0, 0, len(d.body), d.body, 0, "", d.title, "", "", "")
        for i, d in enumerate(data.docs)
    ]
    texts = [r.index_text(True) for r in records]
    key = hashlib.sha256(
        (hub.embedding_key() + "|" + str(len(texts)) + "|" + texts[0][:200]).encode()
    ).hexdigest()[:16]
    cache = cache_dir / f"{data.name}-{key}.npy"
    if cache.is_file():
        matrix = np.load(cache)
    else:
        batch = 512
        parts = []
        for start in range(0, len(texts), batch):
            parts.append(hub.embedder.embed_documents(texts[start : start + batch]))
            if progress:
                progress(f"{data.name}:embed", min(start + batch, len(texts)), len(texts))
        matrix = np.concatenate(parts).astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, matrix)
    bm25 = BM25Index.build([terms(t) for t in texts], cfg.bm25.k1, cfg.bm25.b)
    meta = {"version": f"beir-{data.name}-{key}", "documents": len(records)}
    return IndexSnapshot(records, bm25, VectorIndex(matrix), meta)


def run_beir(
    cfg: Config, names: list[str] | None = None, progress: Progress | None = None
) -> dict[str, Any]:
    names = names or cfg.eval.beir_datasets
    base_cfg = cfg.override(BEIR_BASE)
    hub = ModelHub(base_cfg)
    samples, seed = cfg.eval.bootstrap, cfg.eval.seed
    reports = {}
    for name in names:
        data = load_beir(fetch_beir(cfg.datasets_dir, name))
        snapshot = _beir_snapshot(data, hub, base_cfg, cfg.data_dir / "beir_vectors", progress)
        base = Retriever(snapshot, hub, base_cfg)
        qids = sorted(data.queries)
        variants = []
        per_query: dict[str, list[float]] = {}
        for variant, overrides in BEIR_VARIANTS.items():
            vcfg = base_cfg.override(overrides)
            retriever = base.with_config(vcfg)
            ndcg, recall, mrr, latencies = [], [], [], []
            for i, qid in enumerate(qids, start=1):
                started = time.perf_counter()
                result = retriever.search(data.queries[qid], k=100)
                latencies.append((time.perf_counter() - started) * 1000)
                ranked = [snapshot.chunks[h.row].doc_id for h in result.hits]
                qrels = data.qrels[qid]
                ndcg.append(ndcg_at_k(ranked, qrels, 10))
                recall.append(recall_at_k(ranked, qrels, 100))
                mrr.append(mrr_at_k(ranked, qrels, 10))
                if progress:
                    progress(f"{name}:{variant}", i, len(qids))
            per_query[variant] = ndcg
            variants.append(
                {
                    "variant": variant,
                    "ndcg@10": _summary(ndcg, samples, seed),
                    "recall@100": _summary(recall, samples, seed),
                    "mrr@10": _summary(mrr, samples, seed),
                    "latency_ms_p50": round(percentile(latencies, 50), 2),
                }
            )
        names_list = list(BEIR_VARIANTS)
        comparisons = [
            {
                "from": a,
                "to": b,
                "ndcg_delta": round(float(np.mean(per_query[b]) - np.mean(per_query[a])), 4),
                "p_value": round(
                    paired_permutation_test(per_query[b], per_query[a], samples, seed), 4
                ),
            }
            for a, b in zip(names_list, names_list[1:], strict=False)
        ]
        report = {
            "benchmark": f"BEIR {name}",
            "documents": len(data.docs),
            "queries": len(qids),
            "models": _models(cfg),
            "environment": _environment(cfg),
            "variants": variants,
            "comparisons": comparisons,
        }
        _write(cfg.reports_dir / f"beir_{name}.json", report)
        reports[name] = report
    return reports


def _fmt(metric: dict[str, float] | float | None) -> str:
    if metric is None:
        return "-"
    if isinstance(metric, dict):
        return f"{metric['mean']:.3f} [{metric['ci_low']:.3f}, {metric['ci_high']:.3f}]"
    return f"{metric:.3f}"


def render_report(reports_dir: Path) -> str:
    lines: list[str] = []
    path = reports_dir / "retrieval_multihop.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        lines += [
            f"## MultiHop-RAG retrieval ({data['queries']} queries)",
            "",
            "| variant | MRR@10 | MAP@10 | Hits@4 | Hits@10 | evidence recall@10 | p50 ms |",
            "|---|---|---|---|---|---|---|",
        ]
        for v in data["variants"]:
            m = v["metrics"]
            lines.append(
                f"| {v['variant']} | {_fmt(m['mrr@10'])} | {_fmt(m['map@10'])} | "
                f"{_fmt(m['hits@4'])} | {_fmt(m['hits@10'])} | {_fmt(m['evidence_recall@10'])} | "
                f"{v['latency_ms']['p50']:.1f} |"
            )
        lines.append("")
    path = reports_dir / "qa_multihop.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        lines += [
            f"## MultiHop-RAG QA ({data['sample']['total']} questions)",
            "",
            "| variant | accuracy | round 1 | official lenient | abstain F1 | citation precision "
            "| p50 ms |",
            "|---|---|---|---|---|---|---|",
        ]
        for v in data["variants"]:
            m = v["metrics"]
            lines.append(
                f"| {v['variant']} | {_fmt(m['accuracy'])} | {_fmt(m['first_round_accuracy'])} | "
                f"{_fmt(m['official_lenient_accuracy'])} | {m['abstention']['f1']:.3f} | "
                f"{_fmt(m.get('citation_precision'))} | {m['latency_ms']['p50']:.0f} |"
            )
        lines.append("")
    for path in sorted(reports_dir.glob("beir_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        lines += [
            f"## {data['benchmark']} ({data['queries']} queries)",
            "",
            "| variant | nDCG@10 | Recall@100 | MRR@10 |",
            "|---|---|---|---|",
        ]
        for v in data["variants"]:
            lines.append(
                f"| {v['variant']} | {_fmt(v['ndcg@10'])} | {_fmt(v['recall@100'])} | "
                f"{_fmt(v['mrr@10'])} |"
            )
        lines.append("")
    return "\n".join(lines) if lines else "no reports yet"
