from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from hoprag.bm25 import BM25Index
from hoprag.chunking import Chunker
from hoprag.config import Config
from hoprag.guard import injection_hits
from hoprag.index import ChunkRecord, IndexSnapshot, current_version
from hoprag.models import ModelHub
from hoprag.store import DocStore, Document
from hoprag.text import terms
from hoprag.vectors import VectorIndex

log = logging.getLogger(__name__)

TEXT_FIELDS = ("body", "text", "content")
ID_FIELDS = ("doc_id", "id", "_id")


class IngestError(ValueError):
    pass


@dataclass
class IngestReport:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    documents: int = 0
    chunks: int = 0
    flagged: int = 0
    embedded: int = 0
    version: str = ""
    seconds: float = 0.0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class _HTMLText(HTMLParser):
    BLOCKS = {
        "p",
        "div",
        "br",
        "li",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "tr",
        "section",
        "article",
    }
    SKIP = {"script", "style", "noscript", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._in_title:
            self.title += data
            return
        self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        paragraphs = [" ".join(p.split()) for p in raw.split("\n\n")]
        return "\n\n".join(p for p in paragraphs if p)


def _stable_id(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:16]


def document_from_record(record: dict, fallback_title: str = "") -> Document:
    if not isinstance(record, dict):
        raise IngestError("each JSON record must be an object")
    body = next((record[f] for f in TEXT_FIELDS if isinstance(record.get(f), str)), None)
    if body is None or not body.strip():
        raise IngestError("JSON record has no body, text or content field")
    title = str(record.get("title") or fallback_title or body.strip().split("\n", 1)[0][:80])
    url = str(record.get("url") or "")
    doc_id = next((str(record[f]) for f in ID_FIELDS if record.get(f) not in (None, "")), None)
    source = str(record.get("source") or "")
    if doc_id is None:
        if url:
            doc_id = _stable_id(url)
        elif record.get("title"):
            doc_id = _stable_id(source, title)
        else:
            doc_id = _stable_id(body)
    return Document(
        doc_id=doc_id,
        title=title,
        body=body,
        source=source,
        url=url,
        author=str(record.get("author") or ""),
        category=str(record.get("category") or ""),
        published_at=str(record.get("published_at") or record.get("date") or ""),
    )


def parse_file(path: Path, doc_id: str) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix in (".json", ".jsonl"):
        text = path.read_text(encoding="utf-8-sig")
        if suffix == ".jsonl":
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data = json.loads(text)
            records = data if isinstance(data, list) else [data]
        return [document_from_record(r) for r in records]
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        body = "\n\n".join(p for p in pages if p)
        meta_title = reader.metadata.title if reader.metadata else None
        title = str(meta_title or path.stem)
    elif suffix in (".html", ".htm"):
        parser = _HTMLText()
        parser.feed(path.read_text(encoding="utf-8-sig", errors="replace"))
        body = parser.text()
        title = " ".join(parser.title.split()) or path.stem
    else:
        body = path.read_text(encoding="utf-8-sig", errors="replace")
        title = path.stem
        if suffix in (".md", ".markdown"):
            for line in body.splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                    break
    if not body.strip():
        return []
    return [Document(doc_id=doc_id, title=title, body=body)]


def load_path(path: Path, cfg: Config) -> list[Document]:
    path = path.expanduser().resolve()
    if not path.exists():
        raise IngestError(f"path not found: {path}")
    allowed = {e.lower() for e in cfg.ingest.extensions}
    limit = cfg.ingest.max_file_mb * 1024 * 1024
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    root = path.parent if path.is_file() else path
    docs: list[Document] = []
    for file in files:
        if file.suffix.lower() not in allowed:
            continue
        if file.stat().st_size > limit:
            log.warning("skipping %s: larger than %s MB", file, cfg.ingest.max_file_mb)
            continue
        docs.extend(parse_file(file, file.relative_to(root).as_posix()))
    return docs


def _is_markdown(doc: Document) -> bool:
    return doc.doc_id.lower().endswith((".md", ".markdown"))


def _embedding_key(model_key: str, text: str) -> str:
    return hashlib.sha256(f"{model_key}\x00{text}".encode()).hexdigest()


class Ingestor:
    def __init__(self, cfg: Config, hub: ModelHub | None = None) -> None:
        self.cfg = cfg
        self.hub = hub or ModelHub(cfg)
        c = cfg.chunking
        self.chunker = Chunker(c.max_tokens, c.min_tokens, c.overlap_sentences, c.paragraph_break)
        self.md_chunker = Chunker(
            c.max_tokens, c.min_tokens, c.overlap_sentences, c.paragraph_break, markdown=True
        )

    def _settings_key(self) -> str:
        return self.cfg.fingerprint("chunking") + ":" + self.hub.embedding_key()

    def _chunk(self, doc: Document, store: DocStore) -> None:
        chunker = self.md_chunker if _is_markdown(doc) else self.chunker
        chunks = chunker.split(doc.body)
        store.upsert(doc, chunks, [bool(injection_hits(c.text)) for c in chunks])

    def ingest(
        self,
        docs: Iterable[Document],
        prune: bool = False,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> IngestReport:
        started = time.perf_counter()
        report = IngestReport()
        seen = {doc.doc_id: doc for doc in docs}
        with DocStore(self.cfg.store_path) as store:
            known = store.hashes()
            chunk_key = self.cfg.fingerprint("chunking")
            rechunk = bool(known) and store.get_meta("chunking") != chunk_key
            for i, doc in enumerate(seen.values(), start=1):
                old = known.get(doc.doc_id)
                if old == doc.content_hash() and not rechunk:
                    report.unchanged += 1
                    continue
                self._chunk(doc, store)
                if old is None:
                    report.added += 1
                else:
                    report.updated += 1
                if progress and (i % 50 == 0 or i == len(seen)):
                    progress("chunk", i, len(seen))
            stale = [d for d in known if d not in seen]
            if prune:
                report.removed = store.delete(stale)
            elif rechunk:
                for doc_id in stale:
                    existing = store.document(doc_id)
                    if existing is not None:
                        self._chunk(existing, store)
            store.set_meta("chunking", chunk_key)
            settings = self._settings_key()
            changed = report.added + report.updated + report.removed
            version = current_version(self.cfg.index_dir)
            if not changed and store.get_meta("index_settings") == settings and version:
                report.version = version
                report.documents, report.chunks = store.count()
                report.seconds = round(time.perf_counter() - started, 2)
                return report
            snapshot, embedded = self.build(store, progress)
            store.set_meta("index_settings", settings)
            report.embedded = embedded
            report.version = snapshot.version
            report.documents = len(snapshot.doc_ids)
            report.chunks = len(snapshot)
            report.flagged = sum(c.flagged for c in snapshot.chunks)
        report.seconds = round(time.perf_counter() - started, 2)
        return report

    def build(
        self, store: DocStore, progress: Callable[[str, int, int], None] | None = None
    ) -> tuple[IndexSnapshot, int]:
        records = [ChunkRecord(**asdict(row)) for row in store.chunks()]
        contextual = self.cfg.chunking.contextual_header
        texts = [r.index_text(contextual) for r in records]
        model_key = self.hub.embedding_key()
        keys = [_embedding_key(model_key, t) for t in texts]
        cached = store.get_vectors(keys)
        todo = [i for i, k in enumerate(keys) if k not in cached]
        if todo:
            embedder = self.hub.embedder
            done = 0

            def tick(n: int) -> None:
                nonlocal done
                done += n
                if progress:
                    progress("embed", done, len(todo))

            for start in range(0, len(todo), 256):
                part = todo[start : start + 256]
                vectors = embedder.embed_documents([texts[i] for i in part], progress=tick)
                fresh = {keys[i]: vectors[j] for j, i in enumerate(part)}
                store.put_vectors(fresh)
                cached.update(fresh)
        if records:
            matrix = np.stack([cached[k] for k in keys]).astype(np.float32)
        else:
            matrix = np.zeros((0, 0), dtype=np.float32)
        store.prune_vectors(set(keys))
        bm25 = BM25Index.build([terms(t) for t in texts], k1=self.cfg.bm25.k1, b=self.cfg.bm25.b)
        settings = self.cfg.to_dict()
        meta = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "documents": len({r.doc_id for r in records}),
            "chunks": len(records),
            "embedding": model_key,
            "dim": int(matrix.shape[1]),
            "chunking": settings["chunking"],
            "bm25": settings["bm25"],
        }
        snapshot = IndexSnapshot(records, bm25, VectorIndex(matrix), meta)
        snapshot.save(self.cfg.index_dir, self.cfg.ingest.keep_versions)
        return snapshot, len(todo)
