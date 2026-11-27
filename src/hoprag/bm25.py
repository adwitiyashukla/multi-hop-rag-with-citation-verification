from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse


class BM25Index:
    def __init__(
        self,
        weights: sparse.csc_matrix,
        vocab: dict[str, int],
        k1: float,
        b: float,
        avg_len: float,
    ) -> None:
        self.weights = weights
        self.vocab = vocab
        self.k1 = k1
        self.b = b
        self.avg_len = avg_len

    @property
    def size(self) -> int:
        return self.weights.shape[0]

    @classmethod
    def build(cls, docs: list[list[str]], k1: float = 0.9, b: float = 0.4) -> BM25Index:
        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        tfs: list[int] = []
        lengths = np.zeros(len(docs), dtype=np.float64)
        for row, tokens in enumerate(docs):
            lengths[row] = len(tokens)
            for term, tf in Counter(tokens).items():
                col = vocab.setdefault(term, len(vocab))
                rows.append(row)
                cols.append(col)
                tfs.append(tf)
        n_docs = len(docs)
        avg_len = float(lengths.mean()) if n_docs else 0.0
        tf = np.asarray(tfs, dtype=np.float64)
        row_idx = np.asarray(rows, dtype=np.int64)
        col_idx = np.asarray(cols, dtype=np.int64)
        df = np.bincount(col_idx, minlength=len(vocab)).astype(np.float64)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        norm = k1 * (1.0 - b + b * lengths[row_idx] / max(avg_len, 1e-9))
        values = idf[col_idx] * tf * (k1 + 1.0) / (tf + norm)
        weights = sparse.csc_matrix(
            (values.astype(np.float32), (row_idx, col_idx)), shape=(n_docs, len(vocab))
        )
        return cls(weights, vocab, k1, b, avg_len)

    def scores(self, query: list[str]) -> np.ndarray:
        counts = Counter(t for t in query if t in self.vocab)
        if not counts:
            return np.zeros(self.size, dtype=np.float32)
        cols = [self.vocab[t] for t in counts]
        qtf = np.asarray([counts[t] for t in counts], dtype=np.float32)
        return np.asarray(self.weights[:, cols] @ qtf).ravel()

    def search(
        self, query: list[str], k: int, mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = self.scores(query)
        if mask is not None:
            scores = np.where(mask, scores, 0.0)
        candidates = np.flatnonzero(scores > 0)
        if candidates.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        return top_k(candidates, scores[candidates], k)

    def save(self, directory: Path) -> None:
        sparse.save_npz(directory / "bm25.npz", self.weights)
        meta = {"k1": self.k1, "b": self.b, "avg_len": self.avg_len, "vocab": self.vocab}
        (directory / "bm25.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> BM25Index:
        weights = sparse.load_npz(directory / "bm25.npz").tocsc()
        meta = json.loads((directory / "bm25.json").read_text(encoding="utf-8"))
        return cls(weights, meta["vocab"], meta["k1"], meta["b"], meta["avg_len"])


def top_k(ids: np.ndarray, scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    if k <= 0 or ids.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    if ids.size > k:
        part = np.argpartition(-scores, k - 1)[:k]
        ids, scores = ids[part], scores[part]
    order = np.lexsort((ids, -scores))
    return ids[order].astype(np.int64), scores[order].astype(np.float32)
