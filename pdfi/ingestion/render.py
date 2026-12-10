"""Blocks -> a clean, paginated PDF (PyMuPDF Story). Headings are larger, lists are bulleted and tables
have ruled borders, so the existing PDF pipeline (words, tables, chunks, citations, highlighting)
processes DOCX/HTML/Markdown exactly like a native PDF."""
from __future__ import annotations
import html
import io

import pymupdf

from pdfi.utils import PdfiError

from .blocks import Block

CSS = """
body { font-family: sans-serif; font-size: 11pt; line-height: 1.35; }
h1 { font-size: 20pt; margin-top: 14pt; } h2 { font-size: 16pt; margin-top: 12pt; }
h3 { font-size: 14pt; } h4, h5, h6 { font-size: 12pt; }
p { margin-top: 3pt; margin-bottom: 3pt; } p.li { margin-left: 12pt; margin-top: 1pt; margin-bottom: 1pt; }
table { border-collapse: collapse; margin-top: 6pt; margin-bottom: 6pt; }
td, th { border: 1px solid #000000; padding: 4px; font-size: 10pt; }
"""
MAX_BLOCKS = 200_000


def blocks_to_html(blocks: list[Block]) -> str:
    out: list[str] = []
    for b in blocks:
        if b.kind == "heading":
            n = min(max(b.level, 1), 6)
            out.append(f"<h{n}>{html.escape(b.text)}</h{n}>")
        elif b.kind == "li":                       # plain "- " marker: bullet glyphs extract as garbage
            out.append(f"<p class=\"li\">- {html.escape(b.text)}</p>")
        elif b.kind == "table":
            width = max(len(r) for r in b.rows)
            rows = []
            for ri, r in enumerate(b.rows):
                cells = list(r) + [""] * (width - len(r))
                tag = "th" if ri == 0 else "td"
                rows.append("<tr>" + "".join(f"<{tag}>{html.escape(c) or '&#160;'}</{tag}>" for c in cells) + "</tr>")
            out.append("<table>" + "".join(rows) + "</table>")
        else:
            out.append(f"<p>{html.escape(b.text)}</p>")
    return "".join(out)


def render_pdf(blocks: list[Block], title: str = "") -> bytes:
    if not blocks:
        raise PdfiError("That file has no readable text.")
    if len(blocks) > MAX_BLOCKS:
        raise PdfiError("That file is too large to process.")
    story = pymupdf.Story(html=blocks_to_html(blocks), user_css=CSS)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    mediabox = pymupdf.paper_rect("letter")
    where = mediabox + (54, 54, -54, -54)
    more, guard = 1, 0
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
        guard += 1
        if guard > 2000:
            raise PdfiError("That file is too long to process.")
    writer.close()
    return buf.getvalue()
