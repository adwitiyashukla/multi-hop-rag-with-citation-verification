from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from hoprag.bm25 import BM25Index
from hoprag.text import parse_date
from hoprag.vectors import VectorIndex


class IndexNotFoundError(FileNotFoundError):
    pass


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: int
    doc_id: str
    ord: int
    start: int
    end: int
    text: str
    tokens: int
    section: str
    title: str
    source: str
    url: str
    published_at: str
    flagged: bool = False

    @property
    def date(self) -> str:
        value = parse_date(self.published_at)
        return value.isoformat() if value else ""

    def header(self) -> str:
        parts = [self.title]
        meta = " | ".join(p for p in (self.source, self.date) if p)
        if meta:
            parts.append(meta)
        if self.section and self.section != self.title:
            parts.append(self.section)
        return "\n".join(p for p in parts if p)

    def index_text(self, contextual: bool = True) -> str:
        if not contextual:
            return self.text
        header = self.header()
        return f"{header}\n{self.text}" if header else self.text


class IndexSnapshot:
    def __init__(
        self,
        chunks: list[ChunkRecord],
        bm25: BM25Index,
        vectors: VectorIndex,
        meta: dict,
    ) -> None:
        self.chunks = chunks
        self.bm25 = bm25
        self.vectors = vectors
        self.meta = meta
        self.version: str = meta.get("version", "")
        self.sources = sorted({c.source for c in chunks if c.source})
        source_ids = {name: i for i, name in enumerate(self.sources)}
        self.source_of = np.asarray([source_ids.get(c.source, -1) for c in chunks], dtype=np.int32)
        self.date_of = np.asarray(
            [d.toordinal() if (d := parse_date(c.published_at)) else -1 for c in chunks],
            dtype=np.int32,
        )
        self.doc_ids = sorted({c.doc_id for c in chunks})
        doc_index = {d: i for i, d in enumerate(self.doc_ids)}
        self.doc_of = np.asarray([doc_index[c.doc_id] for c in chunks], dtype=np.int32)

    def __len__(self) -> int:
        return len(self.chunks)

    def mask(self, sources: tuple[str, ...] = (), dates: tuple[int, ...] = ()) -> np.ndarray | None:
        if not sources and not dates:
            return None
        mask = np.ones(len(self.chunks), dtype=bool)
        if sources:
            wanted = [self.sources.index(s) for s in sources if s in self.sources]
            mask &= np.isin(self.source_of, wanted)
        if dates:
            mask &= np.isin(self.date_of, list(dates))
        return mask

    def dates_for(self, source: str) -> set[int]:
        if source not in self.sources:
            return set()
        sid = self.sources.index(source)
        return set(self.date_of[self.source_of == sid].tolist())

    def save(self, index_dir: Path, keep_versions: int = 2) -> Path:
        index_dir.mkdir(parents=True, exist_ok=True)
        version = self.meta.get("version") or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.meta["version"] = version
        self.version = version
        tmp = index_dir / f".tmp-{uuid.uuid4().hex}"
        tmp.mkdir()
        with (tmp / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps(asdict(chunk), ensure_ascii=True) + "\n")
        self.bm25.save(tmp)
        self.vectors.save(tmp)
        (tmp / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        final = index_dir / version
        os.replace(tmp, final)
        pointer = index_dir / f".CURRENT-{uuid.uuid4().hex}"
        pointer.write_text(version, encoding="utf-8")
        os.replace(pointer, index_dir / "CURRENT")
        versions = sorted(
            (p for p in index_dir.iterdir() if p.is_dir() and not p.name.startswith(".")),
            key=lambda p: p.stat().st_mtime,
        )
        for old in versions[:-keep_versions]:
            if old.name != version:
                shutil.rmtree(old, ignore_errors=True)
        return final

    @classmethod
    def load(
        cls, index_dir: Path, quantization: str = "none", rescore_factor: int = 4
    ) -> IndexSnapshot:
        pointer = index_dir / "CURRENT"
        if not pointer.is_file():
            raise IndexNotFoundError(f"no index in {index_dir}; run `hoprag ingest` first")
        directory = index_dir / pointer.read_text(encoding="utf-8").strip()
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        with (directory / "chunks.jsonl").open(encoding="utf-8") as fh:
            chunks = [ChunkRecord(**json.loads(line)) for line in fh if line.strip()]
        bm25 = BM25Index.load(directory)
        vectors = VectorIndex.load(directory, quantization, rescore_factor)
        return cls(chunks, bm25, vectors, meta)


def current_version(index_dir: Path) -> str | None:
    pointer = index_dir / "CURRENT"
    return pointer.read_text(encoding="utf-8").strip() if pointer.is_file() else None
