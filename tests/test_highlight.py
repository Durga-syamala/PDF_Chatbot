import hashlib
import io
import os
import numpy as np
import pymupdf
import pytest
from PIL import Image

from pdfi.citations import build_citations
from pdfi.highlight import build_steps, first_step_of, neighbors, render_page_preview
from pdfi.models import BBox, Citation, PageHighlight, WordRange
from pdfi.qa import validate_quote
from pdfi.utils import InvalidPdfError, PdfiError
from tests.conftest import SCAN_RECT
from tests.test_citations import ingest


def arr(preview):
    return np.asarray(Image.open(io.BytesIO(preview.png)).convert("RGB")).astype(int)


def changed(a, b):
    return np.any(a != b, axis=2)


def box_mask(shape, boxes, grow=0):
    m = np.zeros(shape[:2], dtype=bool)
    for x0, y0, x1, y1 in boxes:
        m[max(0, y0 - grow):y1 + grow + 1, max(0, x0 - grow):x1 + grow + 1] = True
    return m


def center_px(w, scale):
    return int((w.bbox.x0 + w.bbox.x1) / 2 * scale), int((w.bbox.y0 + w.bbox.y1) / 2 * scale)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------- exactness of the drawing ----------------
def test_no_highlights_is_plain_render(wrapped_pdf):
    a, b = render_page_preview(wrapped_pdf, 1), render_page_preview(wrapped_pdf, 1, ())
    assert a.png == b.png and a.rects_px == () and (a.width, a.height) == arr(a).shape[1::-1]
    assert abs(a.width - 612 * 110 / 72) <= 1 and a.scale == pytest.approx(110 / 72, rel=0.01)


def test_only_the_cited_sentence_is_highlighted(wrapped_pdf, settings, tmp_path):
    words, chunks, _ = ingest(wrapped_pdf, settings, tmp_path)
    q = "The third sentence goes on and on for quite a while so that it must wrap across several lines"
    cit = build_citations([validate_quote(q, chunks[0], words)], chunks, words).citations[0]
    plain = render_page_preview(wrapped_pdf, 1)
    hl = render_page_preview(wrapped_pdf, 1, cit.highlights)
    a, b = arr(plain), arr(hl)
    diff = changed(a, b)
    assert len(hl.rects_px) == len(cit.highlights[0].rects) >= 3
    assert not diff[~box_mask(diff.shape, hl.rects_px, grow=1)].any()          # nothing changes outside the rects
    for x0, y0, x1, y1 in hl.rects_px:                                          # and the rects really are painted
        inner = diff[y0 + 1:y1, x0 + 1:x1]
        assert inner.mean() > 0.95
        assert b[y0 + 1:y1, x0 + 1:x1].min() <= 120 and a[y0 + 1:y1, x0 + 1:x1].min() <= 120   # text still dark/readable
    for i, w in enumerate(words):                                               # every word outside the citation is untouched
        if cit.range.start <= i < cit.range.end:
            continue
        cx, cy = center_px(w, hl.scale)
        assert (a[cy, cx] == b[cy, cx]).all(), w.text
    # the highlight sits on this sentence's words (translucent yellow lowers the blue channel)
    for w in words[cit.range.start:cit.range.end]:
        cx, cy = center_px(w, hl.scale)
        assert b[cy, cx][2] <= a[cy, cx][2]


def test_table_row_only(make_table_pdf, settings, tmp_path):
    pdf = make_table_pdf()
    words, chunks, _ = ingest(pdf, settings, tmp_path)
    row = next(c for c in chunks if c.kind == "table_row" and c.row == 2)
    cit = build_citations([validate_quote("Banana 12 0.75", row, words)], chunks, words).citations[0]
    plain, hl = render_page_preview(pdf, 1), render_page_preview(pdf, 1, cit.highlights)
    a, b = arr(plain), arr(hl)
    diff = changed(a, b)
    assert len(hl.rects_px) == 1 and not diff[~box_mask(diff.shape, hl.rects_px, grow=1)].any()
    for i, w in enumerate(words):
        cx, cy = center_px(w, hl.scale)
        in_row = row.range.start <= i < row.range.end
        assert (a[cy, cx] != b[cy, cx]).any() == in_row, (w.text, in_row)       # other rows / header / body text untouched


@pytest.mark.parametrize("rot", [90, 180, 270])
def test_rotated_page(wrapped_pdf, settings, tmp_path, rot):
    p = tmp_path / f"rot{rot}.pdf"
    with pymupdf.open(wrapped_pdf) as d:
        d[0].set_rotation(rot)
        d.save(p)
    words, chunks, _ = ingest(p, settings, tmp_path, f"r{rot}")
    cit = build_citations([validate_quote("Second sentence is short", chunks[0], words)], chunks, words).citations[0]
    plain, hl = render_page_preview(p, 1), render_page_preview(p, 1, cit.highlights)
    assert (hl.width > hl.height) == (rot in (90, 270))
    a, b = arr(plain), arr(hl)
    diff = changed(a, b)
    assert diff.any() and not diff[~box_mask(diff.shape, hl.rects_px, grow=1)].any()
    for i, w in enumerate(words):
        cx, cy = center_px(w, hl.scale)
        assert (a[cy, cx] != b[cy, cx]).any() == (cit.range.start <= i < cit.range.end), w.text


def test_ocr_scan(scanned_pdf, settings, tmp_path):
    words, chunks, _ = ingest(scanned_pdf, settings, tmp_path)
    cit = build_citations([validate_quote("Invoice Total 1234", chunks[0], words)], chunks, words).citations[0]
    plain, hl = render_page_preview(scanned_pdf, 1), render_page_preview(scanned_pdf, 1, cit.highlights)
    diff = changed(arr(plain), arr(hl))
    ys, xs = np.nonzero(diff)
    s, (x0, y0, x1, y1) = hl.scale, SCAN_RECT
    assert xs.min() >= (x0 - 6) * s and xs.max() <= (x1 + 6) * s and ys.min() >= (y0 - 6) * s and ys.max() <= (y1 + 6) * s


def test_only_rectangles_of_the_requested_page_are_drawn(wrapped_pdf):
    other_page = (PageHighlight(2, (BBox(72, 72, 200, 100),)),)
    assert render_page_preview(wrapped_pdf, 1, other_page).png == render_page_preview(wrapped_pdf, 1).png


# ---------------- steps / navigation ----------------
@pytest.fixture
def two_page_pdf(tmp_path):
    p = tmp_path / "two.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 700), "Intro sentence is here. This sentence starts at the bottom and", fontsize=11)
    doc.new_page().insert_text((72, 72), "continues at the top of next page. Final one.", fontsize=11)
    doc.save(p); doc.close()
    return p


def test_cross_page_citation_steps_and_navigation(two_page_pdf, settings, tmp_path):
    words, chunks, _ = ingest(two_page_pdf, settings, tmp_path)
    q = "This sentence starts at the bottom and continues at the top"
    cs = build_citations([validate_quote(q, chunks[0], words)], chunks, words)
    cit = cs.citations[0]
    assert cit.pages == (1, 2)
    steps = build_steps(cs.citations)
    assert [(s.page, s.position, s.total) for s in steps] == [(1, 1, 2), (2, 2, 2)]
    assert steps[0].caption == "Page 1\u20132 \u00b7 source 1 of 2"
    assert all(len(s.highlights) == 1 and s.highlights[0].page == s.page for s in steps)
    assert neighbors(steps, 0) == (None, 1) and neighbors(steps, 1) == (0, None)
    assert first_step_of(steps, 0) == 0 and first_step_of(steps, 5) is None
    for s in steps:                                           # each step paints only its own page's rects
        pv, plain = render_page_preview(two_page_pdf, s.page, s.highlights), render_page_preview(two_page_pdf, s.page)
        diff = changed(arr(plain), arr(pv))
        assert diff.any() and not diff[~box_mask(diff.shape, pv.rects_px, grow=1)].any()


def test_steps_follow_document_order_for_several_citations():
    def cit(start, page, label):
        return Citation("c", WordRange(start, start + 3), "sentence", (page,),
                        (PageHighlight(page, (BBox(0, 0, 10, 10),)),), "t", label)
    cites = [cit(50, 14, "Page 14"), cit(5, 12, "Page 12"), cit(30, 12, "Page 12")]
    steps = build_steps(cites)
    assert [(s.citation, s.page) for s in steps] == [(1, 12), (2, 12), (0, 14)]
    assert [s.position for s in steps] == [1, 2, 3] and all(s.total == 3 for s in steps)
    assert first_step_of(steps, 0) == 2
    assert build_steps([]) == () and neighbors((), 0) == (None, None)


# ---------------- safety: never modifies / exports the PDF ----------------
def test_pdf_untouched_nothing_written_and_file_released(wrapped_pdf, settings, tmp_path):
    words, chunks, _ = ingest(wrapped_pdf, settings, tmp_path)
    cit = build_citations([validate_quote("Second sentence is short", chunks[0], words)], chunks, words).citations[0]
    before, listing = sha(wrapped_pdf), sorted(os.listdir(wrapped_pdf.parent))
    pv = render_page_preview(wrapped_pdf, 1, cit.highlights)
    assert pv.png[:8] == b"\x89PNG\r\n\x1a\n"
    assert sha(wrapped_pdf) == before and sorted(os.listdir(wrapped_pdf.parent)) == listing
    os.remove(wrapped_pdf)                                    # would fail on Windows if the file were still open
    assert not wrapped_pdf.exists()


def test_errors_are_friendly(wrapped_pdf, tmp_path):
    for bad in (0, 2, 99):
        with pytest.raises(PdfiError, match="does not exist"):
            render_page_preview(wrapped_pdf, bad)
    with pytest.raises(InvalidPdfError):
        render_page_preview(tmp_path / "missing.pdf", 1)
    junk = tmp_path / "junk.pdf"
    junk.write_text("nope")
    with pytest.raises(InvalidPdfError):
        render_page_preview(junk, 1)


def test_size_is_capped(wrapped_pdf):
    pv = render_page_preview(wrapped_pdf, 1, dpi=1000)
    assert max(pv.width, pv.height) <= 1601
