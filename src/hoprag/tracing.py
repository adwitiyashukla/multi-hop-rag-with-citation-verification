from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any


class Trace:
    def __init__(
        self,
        request_id: str | None = None,
        observer: Callable[[str, float], None] | None = None,
    ) -> None:
        self.request_id = request_id or uuid.uuid4().hex[:12]
        self.observer = observer
        self.spans: list[dict[str, Any]] = []
        self.started = time.perf_counter()

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[dict[str, Any]]:
        record: dict[str, Any] = {"name": name, **attrs}
        start = time.perf_counter()
        try:
            yield record
        finally:
            elapsed = time.perf_counter() - start
            record["ms"] = round(elapsed * 1000.0, 2)
            self.spans.append(record)
            if self.observer:
                self.observer(name, elapsed)

    def stage_ms(self, name: str) -> float:
        return round(sum(s["ms"] for s in self.spans if s["name"] == name), 2)

    def total_ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000.0, 2)

    def to_list(self) -> list[dict[str, Any]]:
        return [dict(s) for s in self.spans]
