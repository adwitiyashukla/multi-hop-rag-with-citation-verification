from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from hoprag.text import STOPWORDS, find_dates

_SPLITTERS = re.compile(r"\s+\|\s+|\s+-\s+|:\s+")
_TOKEN = re.compile(r"[A-Za-z0-9&.']+")


@dataclass(frozen=True)
class Route:
    sources: tuple[str, ...] = ()
    dates: tuple[int, ...] = ()
    weight: int = 1
    label: str = "global"

    @property
    def is_global(self) -> bool:
        return not self.sources and not self.dates


@dataclass(frozen=True)
class Mention:
    sources: tuple[str, ...]
    start: int
    end: int
    exact: bool


def _variants(token: str) -> list[str]:
    options = {token, token.upper(), token[:1].upper() + token[1:].lower()}
    if token.lower() in STOPWORDS:
        options.add(token.lower())
    return sorted(options, key=len, reverse=True)


def _alias_pattern(tokens: list[str]) -> str:
    parts = ["(?:" + "|".join(re.escape(v) for v in _variants(t)) + ")" for t in tokens]
    return r"(?<![A-Za-z0-9])" + r"[\W_]+".join(parts) + r"(?![A-Za-z0-9])"


@dataclass
class SourceMatcher:
    sources: list[str]
    aliases: dict[str, set[str]] = field(default_factory=dict)
    exact: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        for source in self.sources:
            self._add(source, source, exact=True)
            tokens = _TOKEN.findall(source)
            if tokens and tokens[0].lower() == "the" and len(tokens) >= 3:
                self._add(" ".join(tokens[1:]), source)
            head = _SPLITTERS.split(source, maxsplit=1)[0]
            if head != source:
                self._add(head, source)
                head_tokens = _TOKEN.findall(head)
                if head_tokens and head_tokens[0].lower() == "the" and len(head_tokens) >= 3:
                    self._add(" ".join(head_tokens[1:]), source)
                if len(head_tokens) >= 2 and head_tokens[0].isupper() and len(head_tokens[0]) >= 2:
                    self._add(head_tokens[0], source)
            if tokens and tokens[0].lower() == "the" and len(tokens) == 2 and len(tokens[1]) >= 5:
                self._add(tokens[1], source)
        ordered = sorted(self.aliases, key=lambda a: (-len(a), a))
        self._patterns = [
            (alias, re.compile(_alias_pattern(_TOKEN.findall(alias)))) for alias in ordered
        ]

    def _add(self, alias: str, source: str, exact: bool = False) -> None:
        alias = " ".join(_TOKEN.findall(alias))
        if not alias:
            return
        self.aliases.setdefault(alias, set()).add(source)
        if exact:
            self.exact.add(alias)

    def find(self, query: str) -> list[Mention]:
        taken = [False] * len(query)
        found: list[Mention] = []
        for alias, pattern in self._patterns:
            for match in pattern.finditer(query):
                if any(taken[match.start() : match.end()]):
                    continue
                for i in range(match.start(), match.end()):
                    taken[i] = True
                sources = tuple(sorted(self.aliases[alias]))
                found.append(Mention(sources, match.start(), match.end(), alias in self.exact))
        found.sort(key=lambda m: m.start)
        return found


def plan_routes(
    query: str,
    matcher: SourceMatcher | None,
    available_dates: dict[str, set[int]],
    use_dates: bool = True,
    global_route: bool = True,
    max_routes: int = 4,
) -> list[Route]:
    mentions = matcher.find(query) if matcher else []
    dates = find_dates(query) if use_dates else []
    assigned: dict[int, list[int]] = {}
    loose: list[int] = []
    for value, start, _ in dates:
        before = [i for i, m in enumerate(mentions) if m.end <= start]
        after = [i for i, m in enumerate(mentions) if m.start >= start]
        owner = before[-1] if before else (after[0] if after else None)
        if owner is None:
            loose.append(value.toordinal())
        else:
            assigned.setdefault(owner, []).append(value.toordinal())
    routes: dict[tuple, Route] = {}
    for i, mention in enumerate(mentions):
        wanted = assigned.get(i, [])
        date_sets = [_nearby(mention.sources, d, available_dates) for d in wanted] or [()]
        for date_set in date_sets:
            key = (mention.sources, date_set)
            label = " or ".join(mention.sources)
            if date_set:
                label += " @ " + _dates_label(date_set)
            if key in routes:
                old = routes[key]
                routes[key] = Route(old.sources, old.dates, old.weight + 1, old.label)
            else:
                routes[key] = Route(mention.sources, date_set, 1, label)
    for ordinal in loose:
        everything = set().union(*available_dates.values()) if available_dates else set()
        near = tuple(sorted(d for d in (ordinal - 1, ordinal, ordinal + 1) if d in everything))
        if near:
            routes.setdefault(((), near), Route((), near, 1, "date " + _dates_label(near)))
    planned = list(routes.values())[:max_routes]
    if global_route or not planned:
        planned.append(Route())
    return planned


def _dates_label(ordinals: tuple[int, ...]) -> str:
    return ",".join(date.fromordinal(d).isoformat() for d in ordinals)


def _nearby(
    sources: tuple[str, ...], ordinal: int, available: dict[str, set[int]]
) -> tuple[int, ...]:
    pool: set[int] = set()
    for source in sources:
        pool |= available.get(source, set())
    for window in ((ordinal,), (ordinal - 1, ordinal, ordinal + 1)):
        hits = tuple(sorted(d for d in window if d in pool))
        if hits:
            return hits
    return ()
