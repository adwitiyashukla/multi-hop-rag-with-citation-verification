from __future__ import annotations

import csv
import hashlib
import json
import os
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from hoprag.store import Document

MULTIHOP_COMMIT = "89d5b19bcc8f42b666a20ebda009fafdfe9fe810"
MULTIHOP_FILES = {
    "corpus.json": "20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f",
    "MultiHopRAG.json": "03cfb4926461f868684903aadc8024447bdda5bb3f6804741424cce338515bff",
}
MULTIHOP_URLS = (
    "https://media.githubusercontent.com/media/yixuantt/MultiHop-RAG/{commit}/dataset/{name}",
    "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/{name}",
)
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
BEIR_MD5 = {
    "scifact": "5f7d1de60b170fc8027bb7898e2efca1",
    "nfcorpus": "a89dba18a62ef92f7d323ec890a0d38d",
}
NULL_TYPE = "null_query"
QUESTION_TYPES = ("inference_query", "comparison_query", "temporal_query", "null_query")


class DatasetError(RuntimeError):
    pass


@dataclass(frozen=True)
class Evidence:
    doc_id: str
    fact: str
    source: str
    title: str
    published_at: str


@dataclass(frozen=True)
class Query:
    qid: str
    text: str
    answer: str
    qtype: str
    evidence: tuple[Evidence, ...] = field(default_factory=tuple)

    @property
    def answerable(self) -> bool:
        return self.qtype != NULL_TYPE

    @property
    def gold_docs(self) -> set[str]:
        return {e.doc_id for e in self.evidence}


def _digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(urls: list[str], dest: Path, checksum: str, algorithm: str = "sha256") -> Path:
    if dest.is_file() and _digest(dest, algorithm) == checksum:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        for attempt in range(3):
            tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.part")
            try:
                with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as fh:
                        for block in response.iter_bytes(1 << 16):
                            fh.write(block)
                actual = _digest(tmp, algorithm)
                if actual != checksum:
                    raise DatasetError(f"checksum mismatch for {url}: {actual}")
                os.replace(tmp, dest)
                return dest
            except (httpx.HTTPError, DatasetError, OSError) as exc:
                errors.append(f"{url}: {exc}")
                if isinstance(exc, DatasetError):
                    break
                time.sleep(1.5 * (attempt + 1))
            finally:
                tmp.unlink(missing_ok=True)
    raise DatasetError("download failed:\n  " + "\n  ".join(errors))


def multihop_doc_id(url: str) -> str:
    return "mh-" + hashlib.sha1(url.encode()).hexdigest()[:12]


def fetch_multihop(root: Path) -> Path:
    folder = root / "multihop"
    for name, sha in MULTIHOP_FILES.items():
        urls = [u.format(commit=MULTIHOP_COMMIT, name=name) for u in MULTIHOP_URLS]
        download(urls, folder / name, sha)
    return folder


def load_multihop(folder: Path) -> tuple[list[Document], list[Query]]:
    corpus_path = folder / "corpus.json"
    queries_path = folder / "MultiHopRAG.json"
    if not corpus_path.is_file() or not queries_path.is_file():
        raise DatasetError(f"MultiHop-RAG files missing in {folder}; run `hoprag data multihop`")
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    docs = [
        Document(
            doc_id=multihop_doc_id(item["url"]),
            title=item["title"],
            body=item["body"],
            source=item.get("source") or "",
            url=item["url"],
            author=item.get("author") or "",
            category=item.get("category") or "",
            published_at=item.get("published_at") or "",
        )
        for item in corpus
    ]
    raw = json.loads(queries_path.read_text(encoding="utf-8"))
    queries = []
    for i, item in enumerate(raw):
        evidence = tuple(
            Evidence(
                doc_id=multihop_doc_id(e["url"]),
                fact=e["fact"],
                source=e.get("source", ""),
                title=e.get("title", ""),
                published_at=e.get("published_at", ""),
            )
            for e in item["evidence_list"]
        )
        queries.append(
            Query(f"mh-{i:04d}", item["query"], item["answer"], item["question_type"], evidence)
        )
    return docs, queries


@dataclass
class BeirData:
    name: str
    docs: list[Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def fetch_beir(root: Path, name: str) -> Path:
    if name not in BEIR_MD5:
        raise DatasetError(f"unsupported BEIR dataset {name!r}")
    folder = root / "beir"
    archive = download([BEIR_URL.format(name=name)], folder / f"{name}.zip", BEIR_MD5[name], "md5")
    target = folder / name
    if not (target / "corpus.jsonl").is_file():
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                resolved = (folder / member).resolve()
                if not resolved.is_relative_to(folder.resolve()):
                    raise DatasetError(f"unsafe path in archive: {member}")
            zf.extractall(folder)
    return target


def load_beir(folder: Path, split: str = "test") -> BeirData:
    if not (folder / "corpus.jsonl").is_file():
        raise DatasetError(f"BEIR files missing in {folder}; run `hoprag data beir`")
    docs = []
    with (folder / "corpus.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            docs.append(
                Document(
                    doc_id=str(item["_id"]), title=item.get("title") or "", body=item["text"] or " "
                )
            )
    qrels: dict[str, dict[str, int]] = {}
    with (folder / "qrels" / f"{split}.tsv").open(encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            qrels.setdefault(row[0], {})[row[1]] = int(row[2])
    queries = {}
    with (folder / "queries.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            if str(item["_id"]) in qrels:
                queries[str(item["_id"])] = item["text"]
    return BeirData(folder.name, docs, queries, qrels)
