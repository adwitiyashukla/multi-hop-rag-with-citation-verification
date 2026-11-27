from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from hoprag.text import NEGATIONS, find_dates, fold, words

POLARITY = frozenset(
    """
    before after earlier later first last increase increased decrease decreased higher lower more
    less rise fall up down same different consistent inconsistent change changed both either
    """.split()
)


def signature(query: str, route_labels: list[str]) -> str:
    tokens = words(query)
    flags = sorted({t for t in tokens if t in NEGATIONS or t in POLARITY})
    numbers = sorted({t for t in tokens if t.isdigit()})
    dates = sorted({d.isoformat() for d, _, _ in find_dates(query)})
    return "|".join(
        [",".join(sorted(route_labels)), ",".join(flags), ",".join(numbers), ",".join(dates)]
    )


@dataclass
class _Entry:
    vector: np.ndarray
    signature: str
    namespace: str
    value: dict[str, Any]
    created: float


class SemanticCache:
    def __init__(
        self,
        max_entries: int = 512,
        threshold: float = 0.97,
        ttl: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_entries = max_entries
        self.threshold = threshold
        self.ttl = ttl
        self.clock = clock
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    def _expired(self, entry: _Entry, now: float) -> bool:
        return self.ttl > 0 and now - entry.created > self.ttl

    def get(
        self, query: str, vector: np.ndarray, sig: str, namespace: str
    ) -> dict[str, Any] | None:
        key = fold(" ".join(query.split()))
        now = self.clock()
        with self._lock:
            for stale in [k for k, e in self._entries.items() if self._expired(e, now)]:
                del self._entries[stale]
            exact = self._entries.get(key)
            if exact is not None and exact.namespace == namespace:
                self._entries.move_to_end(key)
                self.hits += 1
                return exact.value
            best_key, best_score = None, -1.0
            for k, entry in self._entries.items():
                if entry.namespace != namespace or entry.signature != sig:
                    continue
                score = float(entry.vector @ vector)
                if score > best_score:
                    best_key, best_score = k, score
            if best_key is not None and best_score >= self.threshold:
                self._entries.move_to_end(best_key)
                self.hits += 1
                return self._entries[best_key].value
            self.misses += 1
            return None

    def put(
        self, query: str, vector: np.ndarray, sig: str, namespace: str, value: dict[str, Any]
    ) -> None:
        key = fold(" ".join(query.split()))
        with self._lock:
            self._entries[key] = _Entry(
                np.asarray(vector, dtype=np.float32), sig, namespace, value, self.clock()
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
