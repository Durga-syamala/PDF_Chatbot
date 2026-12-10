"""Source-preview steps: one step per (citation, page) in document order, so the
previous/next buttons walk through the cited pages. Each step highlights only its own
citation on its own page."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence

from pdfi.models import Citation, PageHighlight


@dataclass(frozen=True)
class SourceStep:
    citation: int                 # index into the citations sequence
    page: int
    label: str                    # e.g. "Page 14 table row"
    position: int                 # 1-based position among steps
    total: int
    highlights: tuple[PageHighlight, ...]   # only this citation's rectangles on this page

    @property
    def caption(self) -> str:
        return f"{self.label} \u00b7 source {self.position} of {self.total}"


def build_steps(citations: Sequence[Citation]) -> tuple[SourceStep, ...]:
    raw = []
    for i, c in sorted(enumerate(citations), key=lambda ic: (ic[1].range.start, ic[0])):
        for h in sorted(c.highlights, key=lambda h: h.page):
            raw.append((i, h.page, c.label, (h,)))
    n = len(raw)
    return tuple(SourceStep(i, p, label, k + 1, n, hl) for k, (i, p, label, hl) in enumerate(raw))


def first_step_of(steps: Sequence[SourceStep], citation: int) -> int | None:
    """Index of the first step of a citation (where its 'View Source' button opens)."""
    return next((k for k, s in enumerate(steps) if s.citation == citation), None)


def neighbors(steps: Sequence[SourceStep], current: int) -> tuple[int | None, int | None]:
    """(previous step index, next step index); None at the ends."""
    return (current - 1 if current > 0 else None,
            current + 1 if current + 1 < len(steps) else None)
