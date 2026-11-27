from __future__ import annotations

import math
import re
import threading
import unicodedata
from datetime import date
from functools import lru_cache

import snowballstemmer

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had
    has have having he her here hers herself him himself his how i if in into is it its itself just
    me more most my myself no nor not now of off on once only or other our ours ourselves out over
    own same she should so some such than that the their theirs them themselves then there these
    they this those through to too under until up very was we were what when where which while who
    whom why will with would you your yours yourself yourselves s t d ll m o re ve y also may might
    must shall per via
    """.split()
)

NEGATIONS = frozenset({"no", "not", "nor", "never", "none", "without", "neither"})

MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

ABBREVIATIONS = frozenset(
    """
    mr mrs ms dr prof sr jr st vs etc inc ltd co corp no fig gen gov sen rep rev lt col sgt capt
    approx est dept univ ave mt ft jan feb mar apr jun jul aug sep sept oct nov dec e.g i.e u.s
    u.k a.m p.m ph.d
    """.split()
)

AUXILIARIES = frozenset(
    "is are was were do does did has have had can could will would should might may must".split()
)
QUESTION_WORDS = frozenset("who what which where when why how whose whom".split())
_CLAUSE_AUX = re.compile(
    r",\s*(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would|should)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[a-z0-9]+")
_EST_WORD = re.compile(r"[A-Za-z]+")
_EST_NUM = re.compile(r"\d+")
_EST_PUNCT = re.compile(r"[^\sA-Za-z\d]")
_BOUNDARY = re.compile(r"[.!?]+[\"'\u201d\u2019)\]]*(?=\s)")
_PARA = re.compile(r"\n[ \t]*\n+")
_MONTH_ALT = "|".join(sorted(MONTHS, key=len, reverse=True))
_DATE_MDY = re.compile(
    rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.IGNORECASE
)
_DATE_DMY = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_ALT})\.?,?\s+(\d{{4}})\b", re.IGNORECASE
)
_DATE_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")

_local = threading.local()


def _stemmer() -> snowballstemmer.stemmer:
    stemmer = getattr(_local, "stemmer", None)
    if stemmer is None:
        stemmer = snowballstemmer.stemmer("english")
        _local.stemmer = stemmer
    return stemmer


@lru_cache(maxsize=262144)
def _stem_cached(word: str) -> str:
    return _stemmer().stemWord(word)


def stem(word: str) -> str:
    return word if word.isdigit() else _stem_cached(word)


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower()


def words(text: str) -> list[str]:
    return _WORD.findall(fold(text))


def is_yes_no_question(question: str) -> bool:
    opener = (words(question)[:1] or [""])[0]
    if opener in QUESTION_WORDS:
        return False
    return opener in AUXILIARIES or bool(_CLAUSE_AUX.search(question))


def terms(text: str) -> list[str]:
    out = []
    for word in _WORD.findall(fold(text)):
        if word in STOPWORDS or (len(word) == 1 and not word.isdigit()):
            continue
        out.append(stem(word))
    return out


def word_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    end = len(text) if end is None else end
    return [(m.start(), m.end()) for m in _EST_WORD.finditer(text, start, end)]


def estimate_tokens(text: str) -> int:
    n_words = len(_EST_WORD.findall(text))
    n_nums = len(_EST_NUM.findall(text))
    n_punct = len(_EST_PUNCT.findall(text))
    return int(math.ceil(1.05 * n_words + n_nums + 1.2 * n_punct))


def paragraph_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    start = 0
    for match in _PARA.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return [s for s in (_trim(text, a, b) for a, b in spans) if s is not None]


def _trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if end > start else None


def _is_abbreviation(text: str, dot: int) -> bool:
    j = dot
    while j > 0 and not text[j - 1].isspace():
        j -= 1
    token = text[j:dot].lower().strip("\"'(\u201c\u2018")
    if not token:
        return False
    if len(token) == 1 and token.isalpha():
        return True
    return token in ABBREVIATIONS


def _split_line(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans = []
    cursor = start
    for match in _BOUNDARY.finditer(text, start, end):
        cut = match.end()
        nxt = cut
        while nxt < end and text[nxt].isspace():
            nxt += 1
        if nxt >= end:
            break
        single_dot = text[match.start()] == "." and match.end() - match.start() == 1
        if single_dot and _is_abbreviation(text, match.start()):
            continue
        if text[nxt].islower():
            continue
        trimmed = _trim(text, cursor, cut)
        if trimmed:
            spans.append(trimmed)
        cursor = nxt
    trimmed = _trim(text, cursor, end)
    if trimmed:
        spans.append(trimmed)
    return spans


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    end = len(text) if end is None else end
    spans = []
    line_start = start
    while line_start < end:
        newline = text.find("\n", line_start, end)
        line_end = end if newline == -1 else newline
        spans.extend(_split_line(text, line_start, line_end))
        line_start = line_end + 1
    return spans


def split_sentences(text: str) -> list[str]:
    return [text[a:b] for a, b in sentence_spans(text)]


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def find_dates(text: str) -> list[tuple[date, int, int]]:
    found = []
    for match in _DATE_MDY.finditer(text):
        month = MONTHS[match.group(1).lower()]
        value = _safe_date(int(match.group(3)), month, int(match.group(2)))
        if value:
            found.append((value, match.start(), match.end()))
    for match in _DATE_DMY.finditer(text):
        month = MONTHS[match.group(2).lower()]
        value = _safe_date(int(match.group(3)), month, int(match.group(1)))
        if value:
            found.append((value, match.start(), match.end()))
    for match in _DATE_ISO.finditer(text):
        value = _safe_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if value:
            found.append((value, match.start(), match.end()))
    found.sort(key=lambda item: item[1])
    result = []
    last_end = -1
    for item in found:
        if item[1] >= last_end:
            result.append(item)
            last_end = item[2]
    return result


def parse_date(value: str) -> date | None:
    if not value:
        return None
    match = _DATE_ISO.search(value)
    if match:
        return _safe_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    dates = find_dates(value)
    return dates[0][0] if dates else None


def normalize_space(text: str) -> str:
    return " ".join(text.split())
