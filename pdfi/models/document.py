"""Document-level contracts. The word is the atomic unit."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal

from .geometry import BBox

Source = Literal["native", "ocr", "table"]


@dataclass(frozen=True)
class Word:
    text: str
    bbox: BBox          # PDF points, top-left origin
    page: int           # original 1-based page number
    block: int
    line: int
    word_no: int        # index within the page
    source: Source
    conf: float = 100.0  # 0-100; native text = 100


@dataclass
class Table:
    page: int
    bbox: BBox
    rows: list[list[str]]
    # word-index ranges (global doc index) for each row, for exact row highlight
    row_word_ranges: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class DocumentStats:
    pages: int = 0
    tables: int = 0
    images: int = 0


@dataclass
class DocumentMeta:
    sha256: str
    filename: str
    stats: DocumentStats = field(default_factory=DocumentStats)
