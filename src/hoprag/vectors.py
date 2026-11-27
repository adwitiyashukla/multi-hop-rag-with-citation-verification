from __future__ import annotations

from pathlib import Path

import numpy as np

from hoprag.bm25 import top_k


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class VectorIndex:
    def __init__(
        self, vectors: np.ndarray, quantization: str = "none", rescore_factor: int = 4
    ) -> None:
        self.vectors = vectors
        self.quantization = quantization
        self.rescore_factor = rescore_factor
        self.codes: np.ndarray | None = None
        self.scales: np.ndarray | None = None
        if quantization == "int8":
            self.scales = np.maximum(np.abs(vectors).max(axis=0), 1e-12).astype(np.float32) / 127.0
            self.codes = np.clip(np.rint(vectors / self.scales), -127, 127).astype(np.int8)
        elif quantization == "binary":
            self.codes = np.packbits(vectors > 0, axis=1)

    @property
    def size(self) -> int:
        return int(self.vectors.shape[0])

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0

    def memory_bytes(self) -> int:
        if self.codes is None:
            return int(self.vectors.nbytes)
        extra = self.scales.nbytes if self.scales is not None else 0
        return int(self.codes.nbytes + extra)

    def _coarse(self, query: np.ndarray, rows: np.ndarray | None) -> np.ndarray:
        if self.quantization == "int8":
            codes = self.codes if rows is None else self.codes[rows]
            return codes.astype(np.float32) @ (query * self.scales)
        if self.quantization == "binary":
            codes = self.codes if rows is None else self.codes[rows]
            qbits = np.packbits(query > 0)
            distance = np.bitwise_count(np.bitwise_xor(codes, qbits)).sum(axis=1)
            return -distance.astype(np.float32)
        vectors = self.vectors if rows is None else self.vectors[rows]
        return vectors @ query

    def search(
        self, query: np.ndarray, k: int, mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.size == 0 or k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        query = np.asarray(query, dtype=np.float32).ravel()
        rows = None if mask is None else np.flatnonzero(mask)
        if rows is not None and rows.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        ids = np.arange(self.size) if rows is None else rows
        coarse = self._coarse(query, rows)
        if self.quantization == "none":
            return top_k(ids, coarse, k)
        shortlist, _ = top_k(ids, coarse, k * self.rescore_factor)
        exact = np.asarray(self.vectors[shortlist], dtype=np.float32) @ query
        return top_k(shortlist, exact, k)

    def similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (
            np.asarray(self.vectors[a], dtype=np.float32)
            @ np.asarray(self.vectors[b], dtype=np.float32).T
        )

    def save(self, directory: Path) -> None:
        np.save(directory / "vectors.npy", np.asarray(self.vectors, dtype=np.float32))

    @classmethod
    def load(
        cls, directory: Path, quantization: str = "none", rescore_factor: int = 4
    ) -> VectorIndex:
        mmap = "r" if quantization != "none" else None
        vectors = np.load(directory / "vectors.npy", mmap_mode=mmap)
        return cls(vectors, quantization, rescore_factor)
