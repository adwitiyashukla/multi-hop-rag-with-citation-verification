from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from hoprag.chunking import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    source TEXT NOT NULL,
    url TEXT NOT NULL,
    author TEXT NOT NULL,
    category TEXT NOT NULL,
    published_at TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ord INTEGER NOT NULL,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    text TEXT NOT NULL,
    tokens INTEGER NOT NULL,
    section TEXT NOT NULL,
    flagged INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS embeddings (
    key TEXT PRIMARY KEY,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    body: str
    source: str = ""
    url: str = ""
    author: str = ""
    category: str = ""
    published_at: str = ""

    def content_hash(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, ensure_ascii=True).encode()
        return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class ChunkRow:
    chunk_id: int
    doc_id: str
    ord: int
    start: int
    end: int
    text: str
    tokens: int
    section: str
    flagged: bool
    title: str
    source: str
    url: str
    published_at: str


class DocStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> DocStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def hashes(self) -> dict[str, str]:
        with self._lock:
            rows = self._db.execute("SELECT doc_id, content_hash FROM documents").fetchall()
        return dict(rows)

    def upsert(self, doc: Document, chunks: list[Chunk], flags: list[bool]) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._lock, self._db:
            self._db.execute("DELETE FROM documents WHERE doc_id = ?", (doc.doc_id,))
            self._db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    doc.doc_id,
                    doc.title,
                    doc.body,
                    doc.source,
                    doc.url,
                    doc.author,
                    doc.category,
                    doc.published_at,
                    doc.content_hash(),
                    now,
                ),
            )
            self._db.executemany(
                "INSERT INTO chunks (doc_id, ord, start, end, text, tokens, section, flagged) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (doc.doc_id, c.ord, c.start, c.end, c.text, c.tokens, c.section, int(flag))
                    for c, flag in zip(chunks, flags, strict=True)
                ],
            )

    def delete(self, doc_ids: Iterable[str]) -> int:
        ids = list(doc_ids)
        with self._lock, self._db:
            for doc_id in ids:
                self._db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return len(ids)

    def count(self) -> tuple[int, int]:
        with self._lock:
            docs = self._db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = self._db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return docs, chunks

    def chunks(self) -> Iterator[ChunkRow]:
        query = (
            "SELECT c.chunk_id, c.doc_id, c.ord, c.start, c.end, c.text, c.tokens, c.section, "
            "c.flagged, d.title, d.source, d.url, d.published_at "
            "FROM chunks c JOIN documents d ON d.doc_id = c.doc_id ORDER BY c.chunk_id"
        )
        with self._lock:
            rows = self._db.execute(query).fetchall()
        for row in rows:
            yield ChunkRow(*row[:8], bool(row[8]), *row[9:])

    def document(self, doc_id: str) -> Document | None:
        with self._lock:
            row = self._db.execute(
                "SELECT doc_id, title, body, source, url, author, category, published_at "
                "FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        return Document(*row) if row else None

    def get_vectors(self, keys: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                marks = ",".join("?" * len(part))
                rows = self._db.execute(
                    f"SELECT key, vector FROM embeddings WHERE key IN ({marks})", part
                ).fetchall()
                for key, blob in rows:
                    found[key] = np.frombuffer(blob, dtype=np.float32)
        return found

    def put_vectors(self, items: dict[str, np.ndarray]) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?)",
                [(k, np.asarray(v, dtype=np.float32).tobytes()) for k, v in items.items()],
            )

    def prune_vectors(self, keep: set[str]) -> int:
        with self._lock:
            keys = [row[0] for row in self._db.execute("SELECT key FROM embeddings")]
            stale = [k for k in keys if k not in keep]
            with self._db:
                self._db.executemany("DELETE FROM embeddings WHERE key = ?", [(k,) for k in stale])
        return len(stale)

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))
