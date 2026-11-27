import hashlib
import http.server
import io
import json
import threading
import zipfile

import pytest

from hoprag import datasets
from hoprag.datasets import (
    DatasetError,
    download,
    fetch_beir,
    load_beir,
    load_multihop,
    multihop_doc_id,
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
from tests.conftest import write_multihop


def test_official_retrieval_scores_by_hand():
    gold = ["the cat sat", "a dog ran"]
    retrieved = ["noise", "x the  cat\nsat y", "z", "a dog ran and the cat sat"] + ["n"] * 8
    scores = official_retrieval_scores(retrieved, gold)
    assert scores["hits@10"] == 1.0 and scores["hits@4"] == 1.0
    assert scores["mrr@10"] == pytest.approx(0.5)
    assert scores["map@10"] == pytest.approx((1 / 2 + 1 / 4) / 2)


def test_official_scores_ignore_rank_eleven_and_duplicates():
    gold = ["fact one", "fact one"]
    late = ["n"] * 10 + ["fact one"]
    assert official_retrieval_scores(late, gold) == {
        "hits@10": 0.0,
        "hits@4": 0.0,
        "map@10": 0.0,
        "mrr@10": 0.0,
    }
    early = ["n", "n", "n", "n", "fact one"]
    scores = official_retrieval_scores(early, gold)
    assert scores["hits@4"] == 0.0 and scores["hits@10"] == 1.0
    assert scores["map@10"] == pytest.approx((1 / 5) / 2)
    assert official_retrieval_scores([], [])["map@10"] == 0.0


def test_evidence_metrics():
    ranked = ["a", "b", "a", "c"]
    assert evidence_recall(ranked, {"a", "c"}, 2) == 0.5
    assert evidence_recall(ranked, {"a", "c"}, 4) == 1.0
    assert evidence_recall(ranked, set(), 4) == 0.0
    assert full_coverage(ranked, {"a", "c"}, 4) == 1.0
    assert full_coverage(ranked, {"a", "c"}, 3) == 0.0
    assert full_coverage(ranked, set(), 3) == 0.0


def test_ranking_metrics_with_graded_labels():
    qrels = {"d1": 2, "d2": 1, "d3": 0}
    ideal = 2 + 1 / 1.5849625007211562
    assert ndcg_at_k(["d1", "d2"], qrels, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["d2", "d1"], qrels, 10) == pytest.approx((1 + 2 / 1.5849625007211562) / ideal)
    assert ndcg_at_k(["x", "d3"], qrels, 10) == 0.0
    assert ndcg_at_k(["d1"], {}, 10) == 0.0
    assert recall_at_k(["d2", "x"], qrels, 1) == 0.5
    assert recall_at_k(["d3"], {"d3": 0}, 1) == 0.0
    assert mrr_at_k(["x", "d3", "d2"], qrels, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(["x"], qrels, 10) == 0.0


@pytest.mark.parametrize(
    "pred, gold, strict, lenient",
    [
        ("Yes", "Yes", True, True),
        ("yes, both did", "Yes", True, False),
        ("No", "Yes", False, False),
        ("no", "no", True, True),
        ("Sam Bankman-Fried", "Sam Bankman-Fried", True, True),
        ("Former FTX CEO Sam Bankman-Fried", "Sam Bankman-Fried", True, True),
        ("Sam Altman", "Sam Bankman-Fried", False, True),
        ("Insufficient information", "Insufficient information.", True, True),
        ("Google", "Insufficient information.", False, False),
        ("Insufficient information", "Google", False, False),
        ("", "Google", False, False),
        ("The Google company that owns YouTube and Android phones", "Google", False, True),
    ],
)
def test_answer_matching(pred, gold, strict, lenient):
    assert answer_correct(pred, gold) is strict
    assert official_lenient_correct(pred, gold) is lenient


def test_text_scores():
    assert exact_match("The  Apple.", "apple")
    assert token_f1("sam bankman fried", "Sam Bankman-Fried") == pytest.approx(0.4)
    assert token_f1("", "") == 1.0
    assert token_f1("x", "y") == 0.0
    assert is_abstention("insufficient information, sorry")


def test_bootstrap_and_permutation():
    values = [0.0, 1.0] * 50
    mean, lo, hi = bootstrap_ci(values, samples=500, seed=1)
    assert mean == 0.5 and lo < 0.5 < hi
    assert bootstrap_ci([]) == (0.0, 0.0, 0.0)
    same = paired_permutation_test(values, values)
    assert same == 1.0
    better = [1.0] * 100
    worse = [0.0] * 90 + [1.0] * 10
    assert paired_permutation_test(better, worse, samples=500) < 0.01
    noisy = [1.0, 0.0] * 50
    shifted = [0.0, 1.0] * 50
    assert paired_permutation_test(noisy, shifted, samples=500) > 0.5


def test_auroc_percentile_and_prf():
    assert auroc([0.9, 0.8, 0.3, 0.1], [1, 1, 0, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == 0.5
    assert auroc([0.4, 0.4, 0.2], [1, 0, 0]) == pytest.approx(0.75)
    assert auroc([1.0, 2.0], [1, 1]) is None
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([], 50) == 0.0
    prf = binary_prf([True, True, False, False], [True, False, True, False])
    assert prf == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert binary_prf([False], [False]) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_load_multihop_fixture(tmp_path):
    write_multihop(tmp_path / "multihop")
    docs, queries = load_multihop(tmp_path / "multihop")
    assert len(docs) == 8 and len(queries) == 4
    assert queries[0].qid == "mh-0000"
    assert queries[0].gold_docs == {
        multihop_doc_id("https://example.com/verge-ftx"),
        multihop_doc_id("https://example.com/tc-ftx"),
    }
    assert not queries[3].answerable and queries[3].gold_docs == set()
    with pytest.raises(DatasetError, match="hoprag data multihop"):
        load_multihop(tmp_path / "missing")


class _Server:
    def __init__(self, files):
        files = dict(files)

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = files.get(self.path)
                if body is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr("hoprag.datasets.time.sleep", lambda s: None)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    created = []

    def start(files):
        s = _Server(files)
        created.append(s)
        return s

    yield start
    for s in created:
        s.close()


def test_download_verifies_checksums(server, tmp_path):
    payload = b"hello hoprag"
    good = hashlib.sha256(payload).hexdigest()
    srv = server({"/file": payload})
    dest = tmp_path / "out" / "file.bin"
    download([srv.url + "/missing", srv.url + "/file"], dest, good)
    assert dest.read_bytes() == payload
    download(["http://127.0.0.1:9/never-called"], dest, good)
    with pytest.raises(DatasetError, match="checksum mismatch"):
        download([srv.url + "/file"], tmp_path / "bad.bin", "0" * 64)
    assert not (tmp_path / "bad.bin").exists()
    assert list(tmp_path.glob(".*part")) == []


def _beir_zip(name, extra=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        corpus = [
            {"_id": "d1", "title": "Vitamin D", "text": "Vitamin D improves bone density."},
            {"_id": "d2", "title": "", "text": "Coffee raises alertness."},
            {"_id": "d3", "title": "Empty", "text": ""},
        ]
        zf.writestr(f"{name}/corpus.jsonl", "\n".join(json.dumps(d) for d in corpus) + "\n")
        queries = [{"_id": "q1", "text": "does vitamin d help bones"}, {"_id": "q9", "text": "x"}]
        zf.writestr(f"{name}/queries.jsonl", "\n".join(json.dumps(q) for q in queries))
        zf.writestr(f"{name}/qrels/test.tsv", "query-id\tcorpus-id\tscore\nq1\td1\t1\nbad\n")
        if extra:
            zf.writestr(extra, "x")
    return buffer.getvalue()


def test_fetch_and_load_beir(server, tmp_path, monkeypatch):
    blob = _beir_zip("scifact")
    srv = server({"/scifact.zip": blob})
    monkeypatch.setattr("hoprag.datasets.BEIR_URL", srv.url + "/{name}.zip")
    monkeypatch.setitem(
        datasets.BEIR_MD5,
        "scifact",
        hashlib.md5(blob).hexdigest(),
    )
    folder = fetch_beir(tmp_path, "scifact")
    data = load_beir(folder)
    assert data.name == "scifact"
    assert [d.doc_id for d in data.docs] == ["d1", "d2", "d3"]
    assert data.docs[2].body == " "
    assert data.queries == {"q1": "does vitamin d help bones"}
    assert data.qrels == {"q1": {"d1": 1}}
    assert fetch_beir(tmp_path, "scifact") == folder
    with pytest.raises(DatasetError, match="unsupported"):
        fetch_beir(tmp_path, "msmarco")
    with pytest.raises(DatasetError, match="hoprag data beir"):
        load_beir(tmp_path / "nothing")


def test_zip_slip_is_blocked(server, tmp_path, monkeypatch):
    blob = _beir_zip("nfcorpus", extra="../evil.txt")
    srv = server({"/nfcorpus.zip": blob})
    monkeypatch.setattr("hoprag.datasets.BEIR_URL", srv.url + "/{name}.zip")
    monkeypatch.setitem(
        datasets.BEIR_MD5,
        "nfcorpus",
        hashlib.md5(blob).hexdigest(),
    )
    with pytest.raises(DatasetError, match="unsafe path"):
        fetch_beir(tmp_path, "nfcorpus")
    assert not (tmp_path / "evil.txt").exists()
