"""Page preview with exact highlights, drawn on an in-memory image.

The PDF is never modified and no highlighted PDF is produced: a page is rendered to PNG
bytes and the citation rectangles (PDF points, displayed-page space) are composited on top.
One page at a time; the pixmap is released immediately.
"""
from __future__ import annotations
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pymupdf
from PIL import Image, ImageDraw

from pdfi.models import PageHighlight
from pdfi.utils import InvalidPdfError, PdfiError

DEFAULT_DPI = 110
MAX_SIDE_PX = 1600
FILL = (255, 226, 0, 96)         # translucent yellow: the text underneath stays readable
OUTLINE = (255, 150, 0, 230)


@dataclass(frozen=True)
class PagePreview:
    png: bytes
    page: int
    width: int                    # pixels
    height: int
    scale: float                  # pixels per PDF point
    rects_px: tuple[tuple[int, int, int, int], ...] = ()    # drawn rectangles, for tests / UI scrolling


def _draw(img: Image.Image, rects_pt: Sequence[tuple[float, float, float, float]], sx: float, sy: float,
          pad_pt: float) -> tuple[Image.Image, tuple]:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    drawn = []
    for x0, y0, x1, y1 in rects_pt:
        box = (max(0, round((x0 - pad_pt) * sx)), max(0, round((y0 - pad_pt) * sy)),
               min(img.width - 1, round((x1 + pad_pt) * sx)), min(img.height - 1, round((y1 + pad_pt) * sy)))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        d.rectangle(box, fill=FILL, outline=OUTLINE, width=1)
        drawn.append(box)
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"), tuple(drawn)


def render_page_preview(pdf_path: Path, page_no: int, highlights: Sequence[PageHighlight] = (),
                        dpi: float = DEFAULT_DPI, pad_pt: float = 1.0,
                        max_side_px: int = MAX_SIDE_PX) -> PagePreview:
    """PNG preview of 1-based `page_no`; draws only the rectangles that belong to that page."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise InvalidPdfError(type(e).__name__) from None
    with doc:
        if not 1 <= page_no <= doc.page_count:
            raise PdfiError(f"Page {page_no} does not exist; this PDF has {doc.page_count} pages.")
        page = doc.load_page(page_no - 1)
        zoom = min(dpi, max_side_px * 72.0 / max(page.rect.width, page.rect.height)) / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        sx, sy = pix.width / page.rect.width, pix.height / page.rect.height
        pix = None
    rects = [r.as_tuple() for h in highlights if h.page == page_no for r in h.rects]
    drawn: tuple = ()
    if rects:
        img, drawn = _draw(img, rects, sx, sy, pad_pt)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return PagePreview(buf.getvalue(), page_no, img.width, img.height, sx, drawn)
