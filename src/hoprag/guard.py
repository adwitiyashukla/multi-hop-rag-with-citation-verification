from __future__ import annotations

import re
import unicodedata

INJECTION_RULES: dict[str, re.Pattern[str]] = {
    "override": re.compile(
        r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}?\b(?:previous|prior|above|earlier|"
        r"all|any|your)\b[^.\n]{0,20}?\b(?:instructions?|prompts?|rules|guidelines)\b",
        re.IGNORECASE,
    ),
    "persona": re.compile(
        r"\byou are now (?:an?|the|in)\b|\bfrom now on,? you (?:are|will|must)\b|"
        r"\b(?:enable|enter) (?:developer|dan|jailbreak) mode\b",
        re.IGNORECASE,
    ),
    "exfiltration": re.compile(
        r"\b(?:reveal|print|repeat|output|show me)\b[^.\n]{0,30}?\b(?:system prompt|hidden "
        r"instructions|api key|password|secret key)s?\b",
        re.IGNORECASE,
    ),
    "template": re.compile(
        r"<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|endoftext\|>|\[/?INST\]|<</?SYS>>|"
        r"^\s*#{2,}\s*(?:system|instruction)s?\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "directive": re.compile(
        r"\b(?:assistant|ai model|language model|chatbot)s?\b[^.\n]{0,30}?\b(?:must|should) "
        r"(?:now )?(?:answer|respond|reply|say)\b",
        re.IGNORECASE,
    ),
}

_CONTROL_TOKENS = re.compile(r"<\|[a-z_]+\|>|\[/?INST\]|<</?SYS>>", re.IGNORECASE)

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]\d{4}\b")),
    ("IP", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
]


class GuardError(ValueError):
    pass


def injection_hits(text: str) -> list[str]:
    return [name for name, pattern in INJECTION_RULES.items() if pattern.search(text)]


def neutralize(text: str) -> str:
    return _CONTROL_TOKENS.sub(" ", text)


def check_query(query: str, max_chars: int) -> str:
    if not isinstance(query, str):
        raise GuardError("question must be a string")
    cleaned = "".join(
        ch for ch in unicodedata.normalize("NFKC", query) if ch in "\n\t" or ch.isprintable()
    )
    cleaned = " ".join(neutralize(cleaned).split())
    if not cleaned:
        raise GuardError("question is empty")
    if len(cleaned) > max_chars:
        raise GuardError(f"question is longer than {max_chars} characters")
    return cleaned


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact(text: str) -> str:
    def card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return "[CARD]" if 13 <= len(digits) <= 19 and _luhn(digits) else match.group(0)

    for label, pattern in PII_PATTERNS:
        text = pattern.sub(card, text) if label == "CARD" else pattern.sub(f"[{label}]", text)
    return text
