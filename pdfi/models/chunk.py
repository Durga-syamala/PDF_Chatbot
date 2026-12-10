"""Chunks and citations are word-index ranges, never strings."""
from __future__ import annotations
from dataclasses import dataclass

from .geometry import BBox


@dataclass(frozen=True)
class WordRange:
    """Half-open range [start, end) into the document's global word list."""
    start: int
    end: int

    def __post_init__(self) -> None:
        if not (0 <= self.start < self.end):
            raise ValueError(f"invalid word range {self.start}:{self.end}")

    def __len__(self) -> int:
        return self.end - self.start

    def contains(self, other: "WordRange") -> bool:
        return self.start <= other.start and other.end <= self.end


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    range: WordRange
    page_start: int
    page_end: int
    kind: str = "text"                       # "text" | "table_row"
    sentences: tuple[WordRange, ...] = ()    # contiguous partition of `range` (a table row is one)
    header: str = ""                         # table_row only: header-row text, context for retrieval/LLM
    table: int = -1                          # table_row only: index of the table in tables.jsonl
    row: int = -1                            # table_row only: row index inside that table
    uid: str = ""                            # content identity (stable across re-chunking of unchanged text)


@dataclass(frozen=True)
class PageHighlight:
    """Highlight rectangles (PDF points, top-left origin) on one page: one per text line,
    or a single rectangle for a table row."""
    page: int
    rects: tuple[BBox, ...]


@dataclass(frozen=True)
class Citation:
    """The exact supporting sentence(s) or table row, as a word range plus where to draw it."""
    chunk_id: str
    range: WordRange                       # exact words to highlight
    kind: str                              # "sentence" | "table_row"
    pages: tuple[int, ...]                 # original 1-based pages the range touches
    highlights: tuple[PageHighlight, ...]
    text: str                              # verbatim document words of the range
    label: str                             # "Page 12" / "Page 14 table row" / "Page 3–4"
    table: int = -1
    row: int = -1
