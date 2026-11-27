from datetime import date

import pytest

from hoprag.chunking import Chunker
from hoprag.text import (
    estimate_tokens,
    find_dates,
    fold,
    is_yes_no_question,
    paragraph_spans,
    parse_date,
    sentence_spans,
    split_sentences,
    terms,
)


def test_yes_no_questions_are_recognized():
    assert is_yes_no_question("Did Uber report revenue in the third quarter?")
    assert is_yes_no_question("Does the Verge article agree with the TechCrunch one?")
    assert is_yes_no_question("After the report by Fortune, was the Wired coverage consistent?")
    assert not is_yes_no_question("Which company did both articles name?")
    assert not is_yes_no_question("Who is the founder, and did he testify?")
    assert not is_yes_no_question("")


def test_sentences_respect_abbreviations_and_decimals():
    text = (
        "Dr. Smith met Mr. Jones in the U.S. on Friday. Revenue rose 3.5 percent. "
        "J. K. Rowling agreed, e.g. in a note. Was it true? Yes!"
    )
    assert split_sentences(text) == [
        "Dr. Smith met Mr. Jones in the U.S. on Friday.",
        "Revenue rose 3.5 percent.",
        "J. K. Rowling agreed, e.g. in a note.",
        "Was it true?",
        "Yes!",
    ]


def test_sentences_split_on_newlines_and_keep_quotes():
    text = 'He said "we won." Then he left.\nNext line without period\n\nLast one.'
    assert split_sentences(text) == [
        'He said "we won."',
        "Then he left.",
        "Next line without period",
        "Last one.",
    ]


def test_sentence_spans_point_into_the_text():
    text = "  First one.  Second one.  "
    spans = sentence_spans(text)
    assert [text[a:b] for a, b in spans] == ["First one.", "Second one."]


def test_paragraph_spans_skip_blank_parts():
    text = "one\n\n\n two \n  \nthree\n"
    assert [text[a:b] for a, b in paragraph_spans(text)] == ["one", "two", "three"]


def test_terms_fold_stem_and_drop_stopwords():
    assert fold("Caf\u00e9 D\u00e9j\u00e0") == "cafe deja"
    assert terms("The runners were running quickly in 2023, weren't they?") == [
        "runner",
        "run",
        "quick",
        "2023",
        "weren",
    ]
    assert terms("a an the of") == []


def test_estimate_tokens_is_close_to_word_count():
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") == 3
    assert 20 <= estimate_tokens("The quick brown fox jumps over the lazy dog, twice. " * 2) <= 30


def test_find_dates_in_common_formats():
    text = (
        "Published on October 13, 2023 and again on 7th November 2023, "
        "then 2023-12-01, but not on February 30, 2023 or Sept. 3rd, 2023."
    )
    found = [d for d, _, _ in find_dates(text)]
    assert found == [
        date(2023, 10, 13),
        date(2023, 11, 7),
        date(2023, 12, 1),
        date(2023, 9, 3),
    ]


def test_parse_date_handles_timestamps():
    assert parse_date("2023-10-01T14:00:29+00:00") == date(2023, 10, 1)
    assert parse_date("Oct 5, 2023") == date(2023, 10, 5)
    assert parse_date("") is None
    assert parse_date("no date here") is None


def _body(paragraphs: int, sentences: int) -> str:
    return "\n\n".join(
        " ".join(
            f"Paragraph {p} sentence {s} talks about topic number {p * s}."
            for s in range(sentences)
        )
        for p in range(paragraphs)
    )


def test_chunks_cover_the_whole_text_and_respect_limits():
    body = _body(6, 7)
    chunker = Chunker(max_tokens=40, min_tokens=10, overlap_sentences=1)
    chunks = chunker.split(body)
    assert len(chunks) > 3
    for chunk in chunks:
        assert body[chunk.start : chunk.end] == chunk.text
        assert chunk.tokens <= 40 * 1.25
    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.start, chunk.end))
    for a, b in sentence_spans(body):
        assert set(range(a, b)) <= covered


def test_overlap_repeats_one_sentence():
    body = _body(1, 12)
    chunks = Chunker(max_tokens=40, min_tokens=5, overlap_sentences=1).split(body)
    for left, right in zip(chunks, chunks[1:], strict=False):
        last_sentence = split_sentences(left.text)[-1]
        assert right.text.startswith(last_sentence)
    no_overlap = Chunker(max_tokens=40, min_tokens=5, overlap_sentences=0).split(body)
    for left, right in zip(no_overlap, no_overlap[1:], strict=False):
        assert right.start >= left.end


def test_paragraph_boundaries_are_preferred():
    body = _body(4, 3)
    chunks = Chunker(max_tokens=60, min_tokens=5, overlap_sentences=0, paragraph_break=0.4).split(
        body
    )
    for chunk in chunks:
        assert "\n\n" not in chunk.text


def test_long_sentence_is_split_by_words():
    body = " ".join(f"word{i}" for i in range(300)) + "."
    chunks = Chunker(max_tokens=50, min_tokens=5, overlap_sentences=0).split(body)
    assert len(chunks) >= 5
    assert "".join(c.text + " " for c in chunks).split() == body.split()


def test_markdown_headings_become_sections():
    body = (
        "# Guide\n\nIntro text here.\n\n## Install\n\nRun pip install.\n\n"
        "## Usage\n\nCall the tool."
    )
    chunks = Chunker(max_tokens=200, min_tokens=1, markdown=True).split(body)
    sections = [c.section for c in chunks]
    assert sections == ["Guide", "Guide > Install", "Guide > Usage"]
    assert chunks[1].text.startswith("## Install")


def test_short_tail_is_merged():
    body = _body(1, 5) + " Tiny end."
    chunks = Chunker(max_tokens=60, min_tokens=20, overlap_sentences=0).split(body)
    assert chunks[-1].text.endswith("Tiny end.")
    assert chunks[-1].tokens >= 20


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_empty_text_has_no_chunks(text):
    assert Chunker().split(text) == []
