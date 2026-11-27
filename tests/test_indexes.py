import math

import numpy as np
import pytest

from hoprag.bm25 import BM25Index, top_k
from hoprag.index import ChunkRecord, IndexNotFoundError, IndexSnapshot, current_version
from hoprag.vectors import VectorIndex, normalize_rows

DOCS = [
    ["apple", "banana", "apple"],
    ["banana", "cherry"],
    ["cherry", "cherry", "cherry", "date", "egg", "fig"],
    ["grape"],
]


def brute_force(query, docs, k1, b):
    n = len(docs)
    avg = sum(len(d) for d in docs) / n
    scores = []
    for doc in docs:
        total = 0.0
        for term in query:
            df = sum(term in d for d in docs)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            tf = doc.count(term)
            total += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avg))
        scores.append(total)
    return np.asarray(scores)


@pytest.mark.parametrize("k1, b", [(0.9, 0.4), (1.2, 0.75), (2.0, 0.0)])
def test_bm25_matches_formula(k1, b):
    index = BM25Index.build(DOCS, k1=k1, b=b)
    for query in (["apple"], ["cherry", "banana"], ["cherry", "cherry"], ["missing"]):
        assert np.allclose(index.scores(query), brute_force(query, DOCS, k1, b), atol=1e-5)


def test_bm25_search_orders_and_masks():
    index = BM25Index.build(DOCS)
    ids, scores = index.search(["cherry", "banana"], k=10)
    assert list(ids) == [1, 2, 0]
    assert list(scores) == sorted(scores, reverse=True)
    mask = np.array([True, False, True, True])
    ids, _ = index.search(["cherry", "banana"], k=10, mask=mask)
    assert list(ids) == [2, 0]
    ids, scores = index.search(["zebra"], k=5)
    assert ids.size == 0 and scores.size == 0


def test_bm25_roundtrip(tmp_path):
    index = BM25Index.build(DOCS, k1=1.1, b=0.3)
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path)
    assert loaded.k1 == 1.1 and loaded.b == 0.3
    assert np.allclose(loaded.scores(["cherry"]), index.scores(["cherry"]))


def test_top_k_breaks_ties_by_id():
    ids, scores = top_k(np.array([5, 3, 9, 1]), np.array([1.0, 2.0, 2.0, 0.5]), 3)
    assert list(ids) == [3, 9, 5]
    assert top_k(np.array([1]), np.array([1.0]), 0)[0].size == 0


def random_vectors(n=400, dim=48, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(8, dim))
    data = centers[rng.integers(0, 8, n)] + 0.3 * rng.normal(size=(n, dim))
    return normalize_rows(data)


def test_exact_search_returns_best_first():
    vectors = random_vectors()
    index = VectorIndex(vectors)
    ids, scores = index.search(vectors[17], k=5)
    assert ids[0] == 17
    assert np.isclose(scores[0], 1.0, atol=1e-5)
    assert list(scores) == sorted(scores, reverse=True)


@pytest.mark.parametrize("mode, min_overlap", [("int8", 0.95), ("binary", 0.7)])
def test_quantized_search_recovers_exact_results(mode, min_overlap):
    vectors = random_vectors()
    exact = VectorIndex(vectors)
    quant = VectorIndex(vectors, quantization=mode, rescore_factor=8)
    rng = np.random.default_rng(1)
    overlaps = []
    for _ in range(30):
        query = normalize_rows(rng.normal(size=(1, vectors.shape[1])))[0]
        a, _ = exact.search(query, 10)
        b, scores = quant.search(query, 10)
        overlaps.append(len(set(a) & set(b)) / 10)
        assert np.allclose(scores, vectors[b] @ query, atol=1e-5)
    assert np.mean(overlaps) >= min_overlap
    assert quant.memory_bytes() < exact.memory_bytes()


def test_vector_mask_and_empty_cases():
    vectors = random_vectors(n=20)
    index = VectorIndex(vectors, quantization="binary")
    mask = np.zeros(20, dtype=bool)
    mask[[3, 7]] = True
    ids, _ = index.search(vectors[0], 5, mask)
    assert set(ids) == {3, 7}
    assert index.search(vectors[0], 5, np.zeros(20, dtype=bool))[0].size == 0
    assert VectorIndex(np.zeros((0, 4), dtype=np.float32)).search(np.ones(4), 3)[0].size == 0


def record(i, doc, source, published, text="text"):
    return ChunkRecord(i, doc, 0, 0, len(text), text, 1, "", f"Title {doc}", source, "", published)


def test_snapshot_masks_and_roundtrip(tmp_path):
    chunks = [
        record(0, "a", "TechCrunch", "2023-10-01T10:00:00+00:00"),
        record(1, "b", "The Verge", "2023-10-02T10:00:00+00:00"),
        record(2, "c", "TechCrunch", "2023-10-02T23:00:00+00:00"),
        record(3, "d", "", ""),
    ]
    bm25 = BM25Index.build([["text"]] * 4)
    vectors = VectorIndex(random_vectors(n=4, dim=8))
    snap = IndexSnapshot(chunks, bm25, vectors, {"embedding": "x"})
    assert snap.sources == ["TechCrunch", "The Verge"]
    oct2 = snap.date_of[1]
    assert list(snap.mask(("TechCrunch",))) == [True, False, True, False]
    assert list(snap.mask(dates=(int(oct2),))) == [False, True, True, False]
    assert list(snap.mask(("TechCrunch",), (int(oct2),))) == [False, False, True, False]
    assert snap.mask() is None
    assert snap.dates_for("Nobody") == set()
    assert chunks[0].header() == "Title a\nTechCrunch | 2023-10-01"
    assert chunks[3].index_text() == "Title d\ntext"
    assert chunks[3].index_text(contextual=False) == "text"

    first = snap.save(tmp_path, keep_versions=1)
    loaded = IndexSnapshot.load(tmp_path)
    assert loaded.version == snap.version == current_version(tmp_path)
    assert loaded.chunks == chunks
    second = IndexSnapshot(chunks, bm25, vectors, {}).save(tmp_path, keep_versions=1)
    assert not first.exists() and second.exists()


def test_missing_index_has_a_clear_error(tmp_path):
    with pytest.raises(IndexNotFoundError, match="hoprag ingest"):
        IndexSnapshot.load(tmp_path)
    assert current_version(tmp_path) is None
