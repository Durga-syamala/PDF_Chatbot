"""Progress event shared by every long-running stage (extract, embed, ...)."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class ProgressEvent:
    stage: str
    page: int        # units done so far: pages for "extract", chunks for "embed"
    total: int

    @property
    def percent(self) -> int:
        return round(100 * self.page / self.total) if self.total else 100

    def __str__(self) -> str:
        unit = "chunk" if self.stage == "embed" else "page"
        return f"{self.stage}: {unit} {self.page} of {self.total}, {self.percent}%"
