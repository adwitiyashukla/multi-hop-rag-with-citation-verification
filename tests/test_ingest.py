import json
from dataclasses import replace

import pytest

from hoprag.index import IndexSnapshot
from hoprag.ingest import IngestError, Ingestor, document_from_record, load_path, parse_file
from hoprag.store import DocStore, Document


def make_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 144]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n" % len(stream) + stream + b"\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def test_first_ingest_builds_an_index(cfg, docs):
    report = Ingestor(cfg).ingest(docs)
    assert report.added == len(docs)
    assert report.embedded == report.chunks > 0
    assert report.flagged == 1
    snap = IndexSnapshot.load(cfg.index_dir)
    assert snap.version == report.version
    assert len(snap.doc_ids) == len(docs)
    assert snap.meta["embedding"] == "hash-256"
    flagged = [c.doc_id for c in snap.chunks if c.flagged]
    assert flagged == ["guardian-storm"]


def test_second_ingest_is_a_no_op(cfg, docs):
    first = Ingestor(cfg).ingest(docs)
    second = Ingestor(cfg).ingest(docs)
    assert second.unchanged == len(docs)
    assert second.added == second.updated == second.embedded == 0
    assert second.version == first.version


def test_changed_document_only_embeds_new_text(cfg, docs):
    Ingestor(cfg).ingest(docs)
    edited = [
        replace(d, body=d.body + " A new closing sentence appears.")
        if d.doc_id == "tc-uber-q3"
        else d
        for d in docs
    ]
    report = Ingestor(cfg).ingest(edited)
    assert report.updated == 1 and report.unchanged == len(docs) - 1
    assert 0 < report.embedded <= 2
    snap = IndexSnapshot.load(cfg.index_dir)
    text = " ".join(c.text for c in snap.chunks if c.doc_id == "tc-uber-q3")
    assert "new closing sentence" in text


def test_prune_removes_missing_documents(cfg, docs):
    Ingestor(cfg).ingest(docs)
    report = Ingestor(cfg).ingest(docs[:3], prune=True)
    assert report.removed == len(docs) - 3
    snap = IndexSnapshot.load(cfg.index_dir)
    assert set(snap.doc_ids) == {d.doc_id for d in docs[:3]}
    with DocStore(cfg.store_path) as store:
        assert store.count()[0] == 3


def test_partial_batch_without_prune_keeps_old_documents(cfg, docs):
    Ingestor(cfg).ingest(docs[:4])
    report = Ingestor(cfg).ingest(docs[4:])
    assert report.added == len(docs) - 4
    assert len(IndexSnapshot.load(cfg.index_dir).doc_ids) == len(docs)


def test_chunking_change_rechunks_everything(cfg, docs):
    Ingestor(cfg).ingest(docs)
    before = len(IndexSnapshot.load(cfg.index_dir))
    smaller = cfg.override({"chunking.max_tokens": 20, "chunking.min_tokens": 4})
    report = Ingestor(smaller).ingest(docs[:2])
    snap = IndexSnapshot.load(cfg.index_dir)
    assert report.updated == 2
    assert len(snap.doc_ids) == len(docs)
    assert len(snap) > before


def test_embedding_change_reembeds_without_rechunking(cfg, docs):
    Ingestor(cfg).ingest(docs)
    other = cfg.override({"embedding.hash_dim": 128})
    report = Ingestor(other).ingest(docs)
    assert report.unchanged == len(docs)
    assert report.embedded == report.chunks
    assert IndexSnapshot.load(cfg.index_dir).vectors.dim == 128


def test_contextual_header_changes_index_text(cfg, docs):
    Ingestor(cfg).ingest(docs)
    plain = cfg.override({"chunking.contextual_header": False})
    report = Ingestor(plain).ingest(docs)
    assert report.embedded == report.chunks


def test_json_records(tmp_path):
    record = {"title": "T", "text": "Body text.", "url": "https://x", "date": "2023-01-02"}
    doc = document_from_record(record)
    assert doc.body == "Body text." and doc.published_at == "2023-01-02"
    assert doc.doc_id == document_from_record(dict(record, title="Other")).doc_id
    assert document_from_record({"id": 7, "content": "c"}).doc_id == "7"
    with pytest.raises(IngestError):
        document_from_record({"title": "no body"})
    with pytest.raises(IngestError):
        document_from_record(["not", "a", "dict"])
    path = tmp_path / "items.jsonl"
    path.write_text(json.dumps(record) + "\n\n" + json.dumps({"body": "second"}) + "\n")
    assert len(parse_file(path, "items.jsonl")) == 2


def test_file_loaders(cfg, tmp_path):
    folder = tmp_path / "docs"
    (folder / "sub").mkdir(parents=True)
    (folder / "guide.md").write_text("# Setup Guide\n\n## Install\n\nRun the installer.\n")
    (folder / "notes.txt").write_text("Plain notes about the launch.")
    (folder / "page.html").write_text(
        "<html><head><title>Status Page</title><style>p{}</style></head>"
        "<body><p>All systems &amp; services are up.</p><script>var x=1;</script>"
        "<div>Second block</div></body></html>"
    )
    (folder / "sub" / "report.pdf").write_bytes(make_pdf("Quarterly revenue grew fast."))
    (folder / "data.json").write_text(json.dumps([{"title": "J", "body": "json body"}]))
    (folder / "image.png").write_bytes(b"\x89PNG")
    (folder / "empty.txt").write_text("   ")
    docs = {d.doc_id: d for d in load_path(folder, cfg)}
    assert set(docs) >= {"guide.md", "notes.txt", "page.html", "sub/report.pdf"}
    assert "empty.txt" not in docs
    assert docs["guide.md"].title == "Setup Guide"
    assert docs["page.html"].title == "Status Page"
    assert docs["page.html"].body == "All systems & services are up.\n\nSecond block"
    assert "Quarterly revenue grew fast." in docs["sub/report.pdf"].body
    assert any(d.title == "J" for d in docs.values())
    single = load_path(folder / "notes.txt", cfg)
    assert [d.doc_id for d in single] == ["notes.txt"]
    with pytest.raises(IngestError):
        load_path(tmp_path / "missing", cfg)


def test_windows_text_files(cfg, tmp_path):
    bom = b"\xef\xbb\xbf"
    (tmp_path / "notes.md").write_bytes(bom + b"# Notes\r\n\r\nLine one.\r\nLine two.\r\n")
    (tmp_path / "rows.json").write_bytes(bom + b'[{"title": "Row", "body": "row body"}]')
    docs = {d.doc_id: d for d in load_path(tmp_path, cfg)}
    assert docs["notes.md"].title == "Notes"
    assert "\r" not in docs["notes.md"].body
    assert any(d.title == "Row" for d in docs.values())


def test_markdown_sections_reach_the_index(cfg, tmp_path):
    folder = tmp_path / "md"
    folder.mkdir()
    (folder / "api.md").write_text(
        "# API\n\n## Auth\n\nSend the key in the x-api-key header.\n\n## Limits\n\nTwo at a time."
    )
    Ingestor(cfg).ingest(load_path(folder, cfg))
    snap = IndexSnapshot.load(cfg.index_dir)
    sections = [c.section for c in snap.chunks]
    assert "API > Auth" in sections
    auth = next(c for c in snap.chunks if c.section == "API > Auth")
    assert auth.header() == "API\nAPI > Auth"


def test_oversized_and_unknown_files_are_skipped(cfg, tmp_path):
    small = cfg.override({"ingest.max_file_mb": 1, "ingest.extensions": [".txt"]})
    (tmp_path / "big.txt").write_text("x " * 600_000)
    (tmp_path / "ok.txt").write_text("fine")
    (tmp_path / "skip.md").write_text("# not allowed")
    assert [d.doc_id for d in load_path(tmp_path, small)] == ["ok.txt"]


def test_empty_ingest_builds_an_empty_index(cfg):
    report = Ingestor(cfg).ingest([])
    assert report.chunks == 0
    snap = IndexSnapshot.load(cfg.index_dir)
    assert len(snap) == 0
    assert snap.vectors.search([0.0] * 4, 3)[0].size == 0


def test_store_roundtrip(tmp_path):
    with DocStore(tmp_path / "s.sqlite") as store:
        doc = Document("d1", "Title", "Body", source="S", published_at="2023-01-01")
        store.upsert(doc, [], [])
        assert store.document("d1") == doc
        assert store.document("nope") is None
        assert store.hashes() == {"d1": doc.content_hash()}
        store.set_meta("k", "v")
        assert store.get_meta("k") == "v" and store.get_meta("x") is None
        store.put_vectors({"a": [1.0, 2.0]})
        assert list(store.get_vectors(["a", "b"])["a"]) == [1.0, 2.0]
        assert store.prune_vectors({"b"}) == 1
        assert store.delete(["d1"]) == 1
        assert store.count() == (0, 0)
