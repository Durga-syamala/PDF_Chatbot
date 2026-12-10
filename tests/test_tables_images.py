import pymupdf
import pytest
from pdfi.extraction import (extract_document, load_words, load_tables, WORDS_FILE, TABLES_FILE)
from tests.conftest import TABLE_ROWS, ink_in


def run(pdf, settings, tmp_path, name="d"):
    d = tmp_path / name
    res = extract_document(pdf, d, settings)
    return res, load_words(d / WORDS_FILE), load_tables(d / TABLES_FILE), d


def test_table_rows_are_exact_word_ranges(make_table_pdf, settings, tmp_path):
    res, words, tables, _ = run(make_table_pdf(), settings, tmp_path)
    assert res.tables == 1 and len(tables) == 1
    t = tables[0]
    assert t.page == 1 and t.rows == TABLE_ROWS
    prev_end = None
    for r, (row, (s, e)) in enumerate(zip(TABLE_ROWS, t.row_word_ranges)):
        assert " ".join(w.text for w in words[s:e]) == " ".join(row)
        assert all(w.source == "table" and w.line == r for w in words[s:e])
        assert prev_end is None or s == prev_end          # rows are consecutive, no gaps
        prev_end = e
    texts = [w.text for w in words]
    s0, eN = t.row_word_ranges[0][0], t.row_word_ranges[-1][1]
    assert texts.index("fruit.") < s0 and eN <= texts.index("End")
    assert [w.source for i, w in enumerate(words) if not (s0 <= i < eN)] == ["native"] * (len(words) - (eN - s0))
    assert [w.word_no for w in words] == list(range(len(words)))   # page-local numbering


def test_table_word_boxes_sit_on_the_table(make_table_pdf, settings, tmp_path):
    pdf = make_table_pdf()
    _, words, tables, _ = run(pdf, settings, tmp_path)
    t = tables[0]
    with pymupdf.open(pdf) as d:
        for s, e in t.row_word_ranges:
            for w in words[s:e]:
                assert t.bbox.x0 - 1 <= w.bbox.x0 and w.bbox.x1 <= t.bbox.x1 + 1
                assert t.bbox.y0 - 1 <= w.bbox.y0 and w.bbox.y1 <= t.bbox.y1 + 1
                assert ink_in(d[0], w.bbox)


@pytest.mark.parametrize("rot", [90, 180, 270])
def test_rotated_table(make_table_pdf, settings, tmp_path, rot):
    pdf = make_table_pdf(rotation=rot)
    _, words, tables, _ = run(pdf, settings, tmp_path)
    assert len(tables) == 1
    # The fixture rotates the *display* of an upright table, so shown rows may be the
    # original columns. What must hold: every cell is present and each row range
    # contains exactly that row's words.
    cells = sorted(c for row in tables[0].rows for c in row if c)
    assert cells == sorted(c for row in TABLE_ROWS for c in row)
    for row, (s, e) in zip(tables[0].rows, tables[0].row_word_ranges):
        assert " ".join(w.text for w in words[s:e]) == " ".join(c for c in row if c)
    with pymupdf.open(pdf) as d:
        page = d[0]
        tb = tables[0].bbox
        assert page.rect.x0 <= tb.x0 and tb.x1 <= page.rect.x1 + 0.01
        for s, e in tables[0].row_word_ranges:
            for w in words[s:e]:
                assert ink_in(page, w.bbox)


def test_no_table_on_plain_pdf(sample_pdf, settings, tmp_path):
    res, words, tables, _ = run(sample_pdf, settings, tmp_path)
    assert res.tables == 0 and tables == [] and all(w.source == "native" for w in words)


def test_image_counting(make_table_pdf, scanned_pdf, settings, tmp_path):
    assert run(make_table_pdf(image_px=(100, 100)), settings, tmp_path, "a")[0].images == 1
    assert run(make_table_pdf(image_px=(10, 10)), settings, tmp_path, "b")[0].images == 0   # tiny ignored
    assert run(make_table_pdf(), settings, tmp_path, "c")[0].images == 0
    assert run(scanned_pdf, settings, tmp_path, "d")[0].images == 0                          # scan page != image


def test_stats_object(make_table_pdf, settings, tmp_path):
    res, *_ = run(make_table_pdf(pages=2, image_px=(60, 60)), settings, tmp_path)
    st = res.stats
    assert (st.pages, st.tables, st.images) == (2, 2, 2)
    assert not hasattr(st, "ocr_pages")


def test_resume_keeps_tables_identical(make_table_pdf, settings, tmp_path):
    pdf = make_table_pdf(pages=3)
    clean, *_ = run(pdf, settings, tmp_path, "clean")
    d = tmp_path / "broken"

    def boom(e):
        if e.page == 1:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        extract_document(pdf, d, settings, boom)
    with open(d / TABLES_FILE, "ab") as f:
        f.write(b'{"page": 2, "bb')                      # half-written
    res = extract_document(pdf, d, settings)
    assert res.resumed_from == 1 and res.tables == clean.tables == 3
    for name in (WORDS_FILE, TABLES_FILE):
        assert (d / name).read_bytes() == (tmp_path / "clean" / name).read_bytes()
    words, tables = load_words(d / WORDS_FILE), load_tables(d / TABLES_FILE)
    for t in tables:                                      # global offsets point at the right page
        s, e = t.row_word_ranges[0]
        assert {w.page for w in words[s:e]} == {t.page}
