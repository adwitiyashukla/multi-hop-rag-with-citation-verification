from __future__ import annotations

import re
from dataclasses import dataclass

from hoprag.text import estimate_tokens, paragraph_spans, sentence_spans, word_spans

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass(frozen=True)
class Chunk:
    ord: int
    start: int
    end: int
    text: str
    tokens: int
    section: str = ""


@dataclass(frozen=True)
class _Piece:
    start: int
    end: int
    tokens: int
    para: int
    section: str
    heading: bool


class Chunker:
    def __init__(
        self,
        max_tokens: int = 256,
        min_tokens: int = 48,
        overlap_sentences: int = 1,
        paragraph_break: float = 0.6,
        markdown: bool = False,
    ) -> None:
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.overlap = overlap_sentences
        self.paragraph_break = paragraph_break
        self.markdown = markdown

    def _long_sentence(self, text: str, start: int, end: int, para: int, section: str):
        words = word_spans(text, start, end)
        if not words:
            yield _Piece(start, end, estimate_tokens(text[start:end]), para, section, False)
            return
        step = max(1, int(self.max_tokens / 1.35))
        begin = start
        for i in range(step, len(words), step):
            cut = words[i][0]
            yield _Piece(begin, cut, estimate_tokens(text[begin:cut]), para, section, False)
            begin = cut
        yield _Piece(begin, end, estimate_tokens(text[begin:end]), para, section, False)

    def _pieces(self, text: str) -> list[_Piece]:
        pieces: list[_Piece] = []
        headings: list[tuple[int, str]] = []
        for para, (p_start, p_end) in enumerate(paragraph_spans(text)):
            for s_start, s_end in sentence_spans(text, p_start, p_end):
                sentence = text[s_start:s_end]
                heading = _HEADING.match(sentence) if self.markdown else None
                if heading:
                    level = len(heading.group(1))
                    headings = [h for h in headings if h[0] < level] + [(level, heading.group(2))]
                section = " > ".join(h[1] for h in headings)
                tokens = estimate_tokens(sentence)
                if tokens > self.max_tokens and not heading:
                    pieces.extend(self._long_sentence(text, s_start, s_end, para, section))
                else:
                    pieces.append(_Piece(s_start, s_end, tokens, para, section, bool(heading)))
        return pieces

    def split(self, text: str) -> list[Chunk]:
        pieces = self._pieces(text)
        groups: list[list[_Piece]] = []
        current: list[_Piece] = []
        used = 0
        for piece in pieces:
            if current:
                over = used + piece.tokens > self.max_tokens
                new_para = piece.para != current[-1].para
                soft = new_para and used >= self.paragraph_break * self.max_tokens
                hard = piece.heading or piece.section != current[-1].section
                if over or soft or hard:
                    groups.append(current)
                    carry = [] if hard else self._carry(current)
                    if carry and sum(p.tokens for p in carry) + piece.tokens > self.max_tokens:
                        carry = []
                    current = carry
                    used = sum(p.tokens for p in current)
            current.append(piece)
            used += piece.tokens
        if current:
            groups.append(current)
        groups = self._merge_tail(groups)
        chunks = []
        for i, group in enumerate(groups):
            start, end = group[0].start, group[-1].end
            body = text[start:end]
            chunks.append(Chunk(i, start, end, body, estimate_tokens(body), group[0].section))
        return chunks

    def _carry(self, group: list[_Piece]) -> list[_Piece]:
        if self.overlap <= 0 or len(group) <= self.overlap:
            return []
        carry = group[-self.overlap :]
        if sum(p.tokens for p in carry) > self.max_tokens // 2:
            return []
        return list(carry)

    def _merge_tail(self, groups: list[list[_Piece]]) -> list[list[_Piece]]:
        if len(groups) < 2:
            return groups
        tail = groups[-1]
        prev = groups[-2]
        tail_tokens = sum(p.tokens for p in tail)
        if tail_tokens >= self.min_tokens or tail[0].section != prev[-1].section:
            return groups
        extra = [p for p in tail if p.start >= prev[-1].end]
        total = sum(p.tokens for p in prev) + sum(p.tokens for p in extra)
        if total > int(self.max_tokens * 1.25):
            return groups
        return groups[:-2] + [prev + extra]
