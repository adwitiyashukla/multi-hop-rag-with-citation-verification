import json

import pytest

from hoprag import benchmarks
from hoprag.benchmarks import render_report, run_qa, run_retrieval, sample_queries, split_dev
from hoprag.cli import main
from hoprag.datasets import BeirData, load_multihop
from hoprag.ingest import Ingestor
from hoprag.pipeline import Engine
from hoprag.store import Document
from tests.conftest import FTX_QUESTION, ROOT, write_multihop


@pytest.fixture
def multihop(cfg):
    folder = cfg.datasets_dir / "multihop"
    write_multihop(folder)
    docs, queries = load_multihop(folder)
    Ingestor(cfg).ingest(docs)
    return cfg, queries


def test_retrieval_benchmark_report(multihop):
    cfg, queries = multihop
    variants = ["bm25", "bm25+routing", "hybrid+rerank+routing", "dense", "dense-binary"]
    report = run_retrieval(cfg, variants)
    assert report["queries"] == 3
    names = [v["variant"] for v in report["variants"]]
    assert names == variants
    bm25 = report["variants"][0]["metrics"]
    assert set(bm25) >= {"mrr@10", "map@10", "hits@4", "hits@10", "evidence_recall@10"}
    assert 0 < bm25["hits@10"]["mean"] <= 1
    assert bm25["mrr@10"]["ci_low"] <= bm25["mrr@10"]["mean"] <= bm25["mrr@10"]["ci_high"]
    routed = report["variants"][2]["metrics"]
    assert routed["evidence_recall@10"]["mean"] == 1.0
    assert "top10_overlap_with_float" in report["variants"][4]
    assert report["variants"][4]["vector_bytes"] < report["variants"][3]["vector_bytes"]
    pairs = [(c["from"], c["to"]) for c in report["comparisons"]]
    assert pairs == [("bm25", "bm25+routing"), ("dense", "dense-binary")]
    assert set(report["comparisons"][0]) == {
        "from",
        "to",
        "mrr@10",
        "map@10",
        "hits@4",
        "evidence_recall@10",
    }
    official = json.loads((cfg.reports_dir / "multihop_official" / "bm25.json").read_text())
    assert len(official) == 3
    assert set(official[0]) == {"query", "answer", "question_type", "retrieval_list", "gold_list"}
    assert official[0]["gold_list"][0]["fact"]
    saved = json.loads((cfg.reports_dir / "retrieval_multihop.json").read_text())
    assert saved["index"]["documents"] == 8
    table = render_report(cfg.reports_dir)
    assert "| bm25 |" in table


def test_retrieval_benchmark_shares_scores_between_variants(multihop):
    cfg, _ = multihop
    variants = ["hybrid", "hybrid+routing", "hybrid+rerank", "hybrid+rerank+routing", "dense-int8"]
    cold = run_retrieval(cfg, variants)
    assert cold["latency_queries"] == 3
    warm = run_retrieval(cfg.override({"eval.latency_queries": 1}), variants)
    assert warm["latency_queries"] == 1
    for a, b in zip(cold["variants"], warm["variants"], strict=True):
        assert a["variant"] == b["variant"]
        for key in ("mrr@10", "map@10", "hits@4", "hits@10", "evidence_recall@10"):
            assert a["metrics"][key]["mean"] == b["metrics"][key]["mean"]


def test_retrieval_benchmark_checks_inputs(multihop, cfg):
    with pytest.raises(ValueError, match="unknown retrieval variants"):
        run_retrieval(cfg, ["nope"])
    Ingestor(cfg).ingest([Document("x", "t", "unrelated body")], prune=True)
    with pytest.raises(RuntimeError, match="ingest --multihop"):
        run_retrieval(cfg, ["bm25"])


def test_sampling_is_stratified_and_stable(multihop):
    _, queries = multihop
    picked = sample_queries(queries, 5, seed=3)
    assert len(picked) == 4
    assert sample_queries(queries, 5, seed=3) == picked
    dev = split_dev(picked, 0.5, seed=3)
    assert dev <= {q.qid for q in picked}
    assert split_dev(picked, 0.5, seed=3) == dev


class CountingEngine(Engine):
    calls = 0

    def answer(self, question, emit=None, use_cache=True, mode="rag"):
        CountingEngine.calls += 1
        return super().answer(question, emit, use_cache, mode)


def test_qa_benchmark_with_resume(multihop):
    cfg, _ = multihop
    CountingEngine.calls = 0
    report = run_qa(cfg, ["full", "closed-book"], per_type=2, engine_factory=CountingEngine)
    assert CountingEngine.calls == 8
    full = report["variants"][0]["metrics"]
    assert full["n"] == 4
    assert full["accuracy"]["mean"] == 1.0
    assert full["by_type"]["null_query"]["accuracy"] == 1.0
    assert full["abstention"]["recall"] == 1.0
    policies = full["policies"]
    assert policies["dev_n"] + policies["test_n"] == 4
    assert 0.0 <= policies["confidence_threshold"]["threshold"] <= 1.0
    assert set(policies) >= {"as_run", "abstain_unsupported", "threshold_and_unsupported"}
    assert full["first_round_accuracy"] == 1.0
    assert full["retry"] == {"rate": 0.25, "fixed": 0, "broken": 0}
    assert full["citation_precision"] > 0
    assert full["model_citation_precision"] > 0
    assert 0 < full["citation_rate"] <= 1 and 0 < full["model_citation_rate"] <= 1
    assert full["context_evidence_recall"] > 0
    assert set(full["verification"]) == {
        "pass_rate",
        "accuracy_when_passed",
        "accuracy_when_failed",
        "joint_share",
    }
    closed = report["variants"][1]["metrics"]
    assert closed["accuracy"]["mean"] == 0.25
    assert "policies" not in closed
    assert report["comparisons"][0]["from"] == "closed-book"
    again = run_qa(cfg, ["full", "closed-book"], per_type=2, engine_factory=CountingEngine)
    assert CountingEngine.calls == 8
    assert again["variants"][0]["metrics"]["accuracy"] == full["accuracy"]
    changed = cfg.override({"agent.context_k": 2})
    run_qa(changed, ["full"], per_type=2, engine_factory=CountingEngine)
    assert CountingEngine.calls == 12
    assert "MultiHop-RAG QA" in render_report(cfg.reports_dir)
    with pytest.raises(ValueError, match="unknown QA variants"):
        run_qa(cfg, ["best"])


def test_prompt_change_invalidates_cached_runs(multihop, monkeypatch):
    cfg, _ = multihop
    run_qa(cfg, ["full"], per_type=1)
    path = cfg.reports_dir / "qa_runs" / "full.jsonl"
    first = [json.loads(r)["run_key"] for r in path.read_text().splitlines()]
    monkeypatch.setattr(benchmarks, "template_fingerprint", lambda: "deadbeef")
    run_qa(cfg, ["full"], per_type=1)
    keys = [json.loads(r)["run_key"] for r in path.read_text().splitlines()]
    assert len(keys) == 2 * len(first)
    assert set(keys[len(first) :]).isdisjoint(first)


def test_qa_benchmark_shares_one_engine(multihop):
    cfg, _ = multihop
    report = run_qa(cfg, ["full", "no-routing", "single-round"], per_type=1)
    assert [v["variant"] for v in report["variants"]] == ["full", "no-routing", "single-round"]
    rows = (cfg.reports_dir / "qa_runs" / "full.jsonl").read_text().splitlines()
    first = json.loads(rows[0])
    assert first["run_key"]
    keys = {"text", "support", "supported", "joint", "evidence"}
    assert all(set(c) == keys for c in first["claims"])
    assert set(first["model_cited_docs"]) <= set(first["source_docs"])


def test_beir_benchmark(cfg, monkeypatch):
    data = BeirData(
        "tiny",
        [
            Document("d1", "Vitamin D", "Vitamin D improves bone density in older adults."),
            Document("d2", "Coffee", "Coffee raises alertness and heart rate."),
            Document("d3", "", "Bone fractures heal slowly without calcium."),
        ],
        {"q1": "does vitamin d help bone density", "q2": "coffee and alertness"},
        {"q1": {"d1": 1, "d3": 1}, "q2": {"d2": 2}},
    )
    monkeypatch.setattr(benchmarks, "fetch_beir", lambda root, name: root / name)
    monkeypatch.setattr(benchmarks, "load_beir", lambda folder: data)
    reports = benchmarks.run_beir(cfg, ["scifact"])
    variants = reports["scifact"]["variants"]
    assert [v["variant"] for v in variants] == ["bm25", "dense", "hybrid", "hybrid+rerank"]
    assert variants[0]["ndcg@10"]["mean"] > 0.9
    assert variants[0]["recall@100"]["mean"] == 1.0
    cached = list((cfg.data_dir / "beir_vectors").glob("*.npy"))
    assert len(cached) == 1
    benchmarks.run_beir(cfg, ["scifact"])
    assert "BEIR scifact" in render_report(cfg.reports_dir)


def run_cli(*args):
    return main(["--config", str(ROOT / "config.toml"), *args])


def offline_flags(cfg):
    return [
        "--set",
        f"paths.data_dir={cfg.data_dir.as_posix()}",
        "--set",
        "embedding.backend=hash",
        "--set",
        "embedding.hash_dim=256",
        "--set",
        "reranker.backend=lexical",
        "--set",
        "generation.backend=extractive",
        "--set",
        "verification.backend=lexical",
    ]


def test_cli_end_to_end(cfg, tmp_path, capsys):
    flags = offline_flags(cfg)
    assert run_cli(*flags, "info") == 0
    assert "no index" in capsys.readouterr().out
    assert run_cli(*flags, "ingest") == 2
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "ftx.md").write_text(
        "# FTX\n\nSam Bankman-Fried went on trial for fraud, TechCrunch reported."
    )
    assert run_cli(*flags, "ingest", str(folder)) == 0
    assert '"added": 1' in capsys.readouterr().out
    assert run_cli(*flags, "ask", "Who went on trial for fraud?", "--json") == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["answer"] == "Sam Bankman-Fried"
    assert run_cli(*flags, "ask", "Who went on trial for fraud?") == 0
    out = capsys.readouterr().out
    assert "Answer: Sam Bankman-Fried" in out and "verification: passed" in out
    assert run_cli(*flags, "ask", "Who went on trial?", "--closed-book") == 0
    assert "abstained" in capsys.readouterr().out
    assert run_cli(*flags, "ask", "   ") == 1
    assert "question is empty" in capsys.readouterr().err
    assert run_cli(*flags, "report") == 0
    assert "no reports yet" in capsys.readouterr().out
    assert run_cli(*flags, "info") == 0
    assert '"chunks": 1' in capsys.readouterr().out


def test_cli_eval_and_config_errors(multihop, capsys):
    cfg, _ = multihop
    flags = offline_flags(cfg)
    assert run_cli(*flags, "eval", "retrieval", "--variants", "bm25", "--limit", "2") == 0
    assert "| bm25 |" in capsys.readouterr().out
    assert run_cli(*flags, "eval", "qa", "--variants", "full", "--per-type", "1", "--json") == 0
    assert '"benchmark": "MultiHop-RAG question answering"' in capsys.readouterr().out
    assert run_cli("--set", "bm25.k1=high", "info") == 2
    assert "config error" in capsys.readouterr().err
    assert run_cli(*flags, "download", "--only", "embedding") == 0
    assert run_cli(*flags, "--set", "generation.api_base=nope", "info") == 0
    assert FTX_QUESTION
