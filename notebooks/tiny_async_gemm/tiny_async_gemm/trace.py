"""Trace storage for the tiny async GEMM model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Span:
    """A half-open interval on the abstract cycle timeline."""

    kind: str
    label: str
    start: int
    end: int
    meta: dict[str, Any] = field(default_factory=dict)


class Trace:
    """Ordered collection of engine activity and agent wait intervals."""

    def __init__(self) -> None:
        self.spans: list[Span] = []

    def add_span(
        self,
        kind: str,
        label: str,
        start: int,
        end: int,
        **meta: Any,
    ) -> Span:
        span = Span(kind=kind, label=label, start=int(start), end=int(end), meta=meta)
        self.spans.append(span)
        return span

    def of_kind(self, kind: str) -> list[Span]:
        return [span for span in self.spans if span.kind == kind]

    def busy_ticks(self, kind: str) -> int:
        """Return occupied resource ticks for an engine kind.

        Load spans cover the interval from issue to completion. Only the
        interval reserved on the shared transfer bus counts as bus-busy time;
        the latency tail is deliberately excluded.
        """
        if kind == "load":
            return sum(
                int(span.meta.get("bus_end", span.end))
                - int(span.meta.get("bus_start", span.start))
                for span in self.spans
                if span.kind == "load"
            )
        return sum(
            span.end - span.start
            for span in self.spans
            if span.kind == kind and kind in {"compute", "epilogue"}
        )
