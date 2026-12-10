"""Native (embedded) text extraction, one page at a time.

Coordinates: PDF points, top-left origin, in the *displayed* (rotated) page
space. PyMuPDF reports words in unrotated space; rotation is applied here,
once, so every later stage (OCR, tables, highlights, preview) shares one space.
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterator

import pymupdf

from pdfi.models import BBox, Word


def to_display_bbox(page: "pymupdf.Page", x0: float, y0: float, x1: float, y1: float) -> BBox:
    """Unrotated page space -> displayed (rotated) page space."""
    if page.rotation:
        r = pymupdf.Rect(x0, y0, x1, y1) * page.rotation_matrix
        r.normalize()
        return BBox(r.x0, r.y0, r.x1, r.y1)
    return BBox(x0, y0, x1, y1)


def page_native_words(page: "pymupdf.Page", page_no: int) -> list[Word]:
    """Words of one page (1-based page_no) in reading order (block, line, word)."""
    raw = page.get_text("words", sort=False)
    raw.sort(key=lambda w: (w[5], w[6], w[7]))
    out: list[Word] = []
    for x0, y0, x1, y1, text, block, line, _wn in raw:
        text = text.strip()
        if not text:
            continue
        out.append(Word(text=text, bbox=to_display_bbox(page, x0, y0, x1, y1), page=page_no,
                        block=block, line=line, word_no=len(out), source="native", conf=100.0))
    return out


def iter_pages(pdf_path: Path, start_page: int = 1) -> Iterator[tuple[int, "pymupdf.Page"]]:
    """Yield (1-based page number, page) from start_page. Pages are released as the
    iterator advances (low RAM)."""
    with pymupdf.open(pdf_path) as doc:
        for idx in range(start_page - 1, doc.page_count):
            page = doc.load_page(idx)
            yield idx + 1, page
            page = None


def iter_native_words(pdf_path: Path) -> Iterator[tuple[int, list[Word]]]:
    for page_no, page in iter_pages(pdf_path):
        yield page_no, page_native_words(page, page_no)
