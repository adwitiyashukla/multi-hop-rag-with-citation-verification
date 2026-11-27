from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from hoprag.models import EntailmentModel
from hoprag.prompts import INSUFFICIENT, Source
from hoprag.text import normalize_space, sentence_spans, split_sentences, terms, words

_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_LABEL = re.compile(
    r"^\W*(answer|final answer|why|reason|because|explanation|evidence)(?:\W*:|\s+-)\s*(.*)$",
    re.IGNORECASE,
)
_ANSWER_PREFIX = re.compile(
    r"^(?:the\s+)?(?:short\s+|final\s+)?answer(?:\s+to\s+the\s+question)?\s*(?:is|:)\s*",
    re.IGNORECASE,
)
_INSUFFICIENT = re.compile(
    r"insufficient information|not enough information|cannot be determined|can't be determined|"
    r"unable to (?:answer|determine)|no (?:relevant )?information|not (?:mentioned|provided|stated|"
    r"specified|available) in the (?:sources|context)|the sources do not (?:say|mention|contain|"
    r"provide)",
    re.IGNORECASE,
)
_CITE = r"\[\d+(?:\s*[,;]\s*\d+)*\]"
_CITE_GROUP = re.compile(rf"{_CITE}(?:\s*(?:,\s*and|,\s*or|[,;/&]|and|or)?\s*{_CITE})*")
_CONJ = r"(?:and|while|whereas|but|whilst)"
_SAY = (
    r"(?:say|state|mention|report|indicate|suggest|note|show|discuss|highlight|describe|explain|"
    r"confirm|reveal|claim|emphasize|detail|cover|reference|cite)(?:s|es|d|ed)?|said|"
    r"provides? evidence|supports? the (?:claim|idea|view|fact)|supports? this by \w+ing|"
    r"points? out|agree"
)
_PAST = (
    r"(?:reported|stated|mentioned|noted|described|shown|seen|cited|discussed|highlighted|found|"
    r"outlined|detailed|covered|indicated|explained|confirmed|suggested|referenced|documented|"
    r"supported|evidenced)"
)
_GENERIC = r"(?:(?:the|both|these|those|all)\s+)*(?:sources?|articles?|reports?)"
_ADVERB = r"(?:both|also|each|all|together|consistently|clearly|explicitly|directly|further)"
_LEAD_START = re.compile(
    rf"^\W*(?:(?:according to|as per|per|based on|in|from|as {_PAST} (?:in|by))\s+)?"
    rf"(?:{_GENERIC})?\s*(?:(?:like|such as)\s*)?$",
    re.IGNORECASE,
)
_LEAD_MID = re.compile(
    rf"(?:[,;:.]\s*|\s+(?={_CONJ}\b))(?:{_CONJ}\s+)?(?:also\s+)?"
    r"(?:(?:according to|as per|per|based on|in|from)\s+)?"
    rf"(?:{_GENERIC})?\s*(?:(?:like|such as)\s*)?$",
    re.IGNORECASE,
)
_DANGLE = re.compile(
    rf"(?:[,(]\s*(?:as\s+)?{_PAST}(?:\s+(?:in|by))?\s*|(?:[,(]\s*)?\bas\s+{_PAST}(?:\s+(?:in|by))?\s*|"
    r"\b(?:cited|referenced)\s+(?:in|by)\s*|"
    r"(?:[,(]\s*)?\b(?:citing|see|per|as per|according to|from|in|by|via)\s*|[,(]\s*)?"
    rf"(?:{_GENERIC}\s*)?(?:(?:like|such as)\s*)?$",
    re.IGNORECASE,
)
_SPLIT_AFTER = re.compile(rf"^\s*(?:;\s*(?:{_CONJ}\s+)?|,?\s*{_CONJ}\s+)", re.IGNORECASE)
_SAID = re.compile(rf"^(?:{_ADVERB}\s+)*(?:{_SAY})\b(?P<that>\s+that\b)?\s*", re.IGNORECASE)
_SUBJECT = re.compile(
    rf"^(?:according to\s+)?{_GENERIC}\s+(?:{_ADVERB}\s+)*(?:{_SAY})\b"
    r"(?P<that>\s+that\b)?\s*",
    re.IGNORECASE,
)
_WHICH = re.compile(rf"^.*?,?\s*\bwhich\s+(?:(?:both|also)\s+)?(?:{_SAY})\s+that\s+", re.IGNORECASE)
_NAMED_LEAD = re.compile(r"^according to [^,]{2,60},\s*", re.IGNORECASE)
_NAMED_TAIL = re.compile(rf",?\s*\bas {_PAST} by [A-Z][^,.;]{{1,40}}(?=[.,;]|$)")
_EDGE_START = re.compile(rf"^[\s,;:.)\]-]*(?:{_CONJ}\s+)?", re.IGNORECASE)
_EDGE_END = re.compile(rf"(?:[\s,;:(\[-]|\b{_CONJ}\b)*[.]?\s*$", re.IGNORECASE)
_FRAGMENT = re.compile(r"^(?:as|for|with|by|in|on|to|of|due|because)\b")
_META = frozenset(
    terms(
        "source sources support supports supported claim claims statement statements answer "
        "evidence provide provides article articles report reports mention mentions cite cited "
        "information text above conclusion directly distinction connection idea view point"
    )
)
MENTION = "The text mentions "
_POLAR_LEAD = re.compile(r"^(yes|no)\b\s*[,.;:]", re.IGNORECASE)
_EMPTY_ANSWERS = frozenset({"unknown", "none", "n/a", "not sure", "i don't know", "i do not know"})


@dataclass
class ParsedAnswer:
    answer: str
    rationale: str
    citations: list[int]
    insufficient: bool
    raw: str

    @property
    def is_yes_no(self) -> bool:
        return self.answer in ("Yes", "No")


def citations_in(text: str) -> list[int]:
    found: list[int] = []
    for group in _CITATION.findall(text):
        for part in re.split(r"[,;]", group):
            n = int(part.strip())
            if n not in found:
                found.append(n)
    return found


def strip_citations(text: str) -> str:
    return normalize_space(_CITATION.sub("", text)).replace(" .", ".").replace(" ,", ",")


def _statement(text: str, said: bool) -> tuple[str, bool]:
    text = _EDGE_START.sub("", normalize_space(text))
    match = (_SAID.match(text) if said else None) or _SUBJECT.match(text)
    noun_phrase = False
    if match:
        text = text[match.end() :]
        noun_phrase = not match.group("that")
    which = _WHICH.match(text)
    if which:
        text, noun_phrase = text[which.end() :], False
    text = _NAMED_TAIL.sub("", _NAMED_LEAD.sub("", text))
    text = _EDGE_END.sub("", text).strip()
    return normalize_space(text.replace(" ,", ",").replace("( )", "")), noun_phrase


def split_claims(sentence: str) -> list[tuple[str, list[int]]]:
    out: list[tuple[str, list[int]]] = []
    text, refs, said, last = "", [], False, []
    pos = 0

    def close() -> None:
        body, noun_phrase = _statement(text, said)
        used = list(refs or last)
        if out and not noun_phrase and _FRAGMENT.match(body):
            head, before = out[-1]
            merged = before + [n for n in used if n not in before]
            out[-1] = (f"{head.rstrip('.')}, and {body}.", merged)
            return
        content = terms(body)
        if len(content) < 3 or set(content) <= _META:
            return
        claim = MENTION + body if noun_phrase else body[0].upper() + body[1:]
        out.append((claim + ".", used))

    for group in _CITE_GROUP.finditer(sentence):
        numbers = citations_in(group.group(0))
        text += sentence[pos : group.start()]
        pos = group.end()
        lead = _LEAD_START.search(text) or _LEAD_MID.search(text)
        if lead:
            text = text[: lead.start()]
            close()
            text, refs, said, last = "", list(numbers), True, list(numbers)
            continue
        trimmed = _DANGLE.sub("", text)
        opener = text[len(trimmed) :].lstrip()[:1]
        text = trimmed
        refs = refs + [n for n in numbers if n not in refs]
        last = list(numbers)
        follow = _SPLIT_AFTER.match(sentence[pos:])
        if follow and _CITE_GROUP.search(sentence, pos):
            close()
            text, refs, said = "", [], False
            pos += follow.end()
        elif (opener, sentence[pos : pos + 1]) in ((",", ","), ("(", ")")):
            pos += 1
    text += sentence[pos:]
    close()
    return out


def clean_answer(text: str) -> str:
    text = strip_citations(text.replace("**", "").replace("__", ""))
    text = _ANSWER_PREFIX.sub("", text).strip().rstrip(".").strip()
    text = text.strip("\"'`").strip().rstrip(".").strip()
    head = words(text)[:1]
    if head and head[0] in ("yes", "no") and (len(words(text)) <= 12 or _POLAR_LEAD.match(text)):
        return "Yes" if head[0] == "yes" else "No"
    tokens = text.split()
    return " ".join(tokens[:24])


def parse_answer(raw: str) -> ParsedAnswer:
    text = raw.strip()
    answer = None
    rationale_parts: list[str] = []
    loose: list[str] = []
    target = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _LABEL.match(stripped.replace("**", ""))
        if match:
            label = match.group(1).lower()
            value = match.group(2).strip()
            if label in ("answer", "final answer") and answer is None:
                answer = value
                target = "rationale"
            else:
                rationale_parts.append(value)
                target = "rationale"
            continue
        if target == "rationale":
            rationale_parts.append(stripped)
        else:
            loose.append(stripped)
    if answer is None:
        answer = loose[0] if loose else ""
        rationale_parts = loose[1:] + rationale_parts
    rationale = normalize_space(" ".join(p for p in rationale_parts if p))
    cleaned = clean_answer(answer)
    insufficient = (
        not cleaned or bool(_INSUFFICIENT.search(cleaned)) or cleaned.lower() in _EMPTY_ANSWERS
    )
    if insufficient:
        cleaned = INSUFFICIENT
    return ParsedAnswer(
        answer=cleaned,
        rationale=rationale,
        citations=citations_in(answer + " " + rationale),
        insufficient=insufficient,
        raw=raw,
    )


@dataclass
class SentenceCheck:
    text: str
    citations: list[int]
    support: float
    supported: bool
    joint: bool = False
    evidence: list[int] = field(default_factory=list)


@dataclass
class Verification:
    checked: bool
    passed: bool
    support: float
    citations_valid: bool
    answer_in_sources: bool | None
    sentences: list[SentenceCheck] = field(default_factory=list)
    citations: list[int] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _windows(source: Source, size: int) -> list[str]:
    spans = sentence_spans(source.text)
    if not spans:
        return []
    prefix = f"{source.title}. " if source.title else ""
    step = max(1, size - 1)
    starts = list(range(0, max(len(spans) - size, 0) + 1, step))
    if starts[-1] + size < len(spans):
        starts.append(len(spans) - size)
    out = []
    for i in starts:
        part = spans[i : i + size]
        out.append(prefix + normalize_space(source.text[part[0][0] : part[-1][1]]))
    return out


def answer_in_sources(answer: str, sources: list[Source]) -> bool:
    target = [w for w in words(answer) if len(w) > 1]
    if not target:
        return False
    pool = set()
    for source in sources:
        pool.update(words(source.title + " " + source.text))
    return sum(w in pool for w in target) / len(target) >= 0.6


class Verifier:
    def __init__(
        self,
        nli: EntailmentModel | None,
        threshold: float = 0.5,
        min_support: float = 0.5,
        window: int = 3,
        joint_sources: int = 2,
    ) -> None:
        self.nli = nli
        self.threshold = threshold
        self.min_support = min_support
        self.window = window
        self.joint_sources = joint_sources

    def verify(self, parsed: ParsedAnswer, sources: list[Source]) -> Verification:
        by_n = {s.n: s for s in sources}
        valid = bool(parsed.citations) and all(n in by_n for n in parsed.citations)
        cited = [n for n in parsed.citations if n in by_n]
        if parsed.insufficient:
            return Verification(True, True, 1.0, valid, None, [], [])
        grounded = None if parsed.is_yes_no else answer_in_sources(parsed.answer, sources)
        if self.nli is None:
            passed = valid and grounded is not False
            return Verification(False, passed, 1.0 if passed else 0.0, valid, grounded, [], cited)
        claims = []
        for sentence in split_sentences(parsed.rationale):
            for claim, refs in split_claims(sentence):
                claims.append((claim, [n for n in refs or parsed.citations if n in by_n]))
        if not claims:
            return Verification(True, bool(grounded), 0.0, valid, grounded, [], cited)
        windows = [(s.n, window) for s in sources for window in _windows(s, self.window)]
        top: list[dict[int, tuple[float, str]]] = [{} for _ in claims]
        if windows:
            premises = [window for _, window in windows] * len(claims)
            hypotheses = [claim for claim, _ in claims for _ in windows]
            probs = self.nli.entailment(premises, hypotheses).tolist()
            for k, p in enumerate(probs):
                i, w = divmod(k, len(windows))
                origin, premise = windows[w]
                if p > top[i].get(origin, (-1.0, ""))[0]:
                    top[i][origin] = (float(p), premise)
        ranked = [sorted(t.items(), key=lambda item: (-item[1][0], item[0])) for t in top]
        joint = self._joint_support(claims, ranked)
        checks = []
        for i, (claim, refs) in enumerate(claims):
            single = ranked[i][0][1][0] if ranked[i] else 0.0
            backing = [n for n, (p, _) in ranked[i] if p >= self.threshold]
            evidence = [n for n in refs if n in backing] or backing[:1]
            together, pair = joint.get(i, (0.0, []))
            joined = not evidence and together >= self.threshold
            if joined:
                evidence = pair
            score = max(single, together)
            checks.append(
                SentenceCheck(claim, refs, round(score, 4), bool(evidence), joined, evidence)
            )
        support = sum(c.supported for c in checks) / len(checks)
        passed = support >= self.min_support and grounded is not False
        verified: list[int] = []
        for check in checks:
            for n in check.evidence:
                if n not in verified:
                    verified.append(n)
        return Verification(True, passed, round(support, 4), valid, grounded, checks, verified)

    def _joint_support(
        self,
        claims: list[tuple[str, list[int]]],
        ranked: list[list[tuple[int, tuple[float, str]]]],
    ) -> dict[int, tuple[float, list[int]]]:
        if self.joint_sources < 2:
            return {}
        pending = [
            i
            for i in range(len(claims))
            if len(ranked[i]) > 1 and ranked[i][0][1][0] < self.threshold
        ]
        if not pending:
            return {}
        premises, pairs = [], []
        for i in pending:
            chosen = sorted(ranked[i][: self.joint_sources])
            premises.append(" ".join(text for _, (_, text) in chosen))
            pairs.append([n for n, _ in chosen])
        probs = self.nli.entailment(premises, [claims[i][0] for i in pending])
        return {
            i: (float(p), pair) for i, p, pair in zip(pending, probs.tolist(), pairs, strict=True)
        }
