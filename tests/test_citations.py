import logging
import pymupdf
import pytest

from pdfi.config import Settings
from pdfi.citations import (SUMMARY_PREFIX, build_citations, citation_from_dict, citation_set_from_dicts,
                            citation_to_dict, citations_for_result, verify_citation)
from pdfi.extraction import extract_document, load_words, load_tables, WORDS_FILE, TABLES_FILE
from pdfi.indexing import build_chunks
from pdfi.models import BBox, Chunk, Word, WordRange
from pdfi.qa import REFUSAL, Answerer, QAResult, ValidatedEvidence, validate_quote
from pdfi.retrieval import build_retriever
from tests.conftest import SCAN_RECT, ink_in
from tests.fakes import FakeEmbedder, ScriptedLLM, js


def W(text, page=1, block=0, line=0, x=0.0, y=0.0):
    return Word(text, BBox(x, y, x + 10, y + 10), page, block, line, 0, "native")


def ev(chunk, a, b):
    return ValidatedEvidence(chunk.chunk_id, WordRange(a, b), "", "exact", 1.0)


def para(lines):
    """words for sentences laid out one per line; returns words, chunks"""
    words = []
    for ln, sentence in enumerate(lines):
        for k, t in enumerate(sentence.split()):
            words.append(W(t, line=ln, x=k * 12, y=ln * 14))
    return words, build_chunks(words, [], 180, 30)


S = ["Alpha one two three.", "Beta four five six seven.", "Gamma eight nine ten.",
     "Delta eleven twelve.", "Epsilon thirteen fourteen fifteen."]


def test_quote_fragment_maps_to_whole_sentence():
    words, chunks = para(S[:3])
    c = chunks[0]
    cs = build_citations([ev(c, 6, 8)], chunks, words)          # "four five"? words 5..9 are sentence 2
    cit = cs.citations[0]
    assert cit.kind == "sentence" and cit.text == "Beta four five six seven."
    assert (cit.range.start, cit.range.end) == (4, 9)
    assert cs.pages == (1,) and cit.label == "Page 1" and cs.summary == "Evidence found on: Page 1"


def test_quote_spanning_two_sentences_maps_to_both():
    words, chunks = para(S[:3])
    cit = build_citations([ev(chunks[0], 2, 6)], chunks, words).citations[0]
    assert cit.text == "Alpha one two three. Beta four five six seven."


def test_quote_touching_too_many_sentences_falls_back_to_exact_words():
    words, chunks = para(S)
    cit = build_citations([ev(chunks[0], 1, len(words) - 1)], chunks, words).citations[0]
    assert (cit.range.start, cit.range.end) == (1, len(words) - 1)     # never a whole paragraph


def test_per_line_rectangles_and_geometry():
    words, chunks = para(S[:3])
    cit = build_citations([ev(chunks[0], 4, 9)], chunks, words).citations[0]
    (h,) = cit.highlights
    assert h.page == 1 and len(h.rects) == 1                        # sentence 2 sits on one line
    r = h.rects[0]
    assert r.as_tuple() == (0, 14, 4 * 12 + 10, 24)                  # union of exactly sentence 2's words
    both = build_citations([ev(chunks[0], 2, 6)], chunks, words).citations[0]
    assert [len(x.rects) for x in both.highlights] == [2]            # two lines -> two rects


def test_overlapping_and_touching_text_ranges_merge():
    words, chunks = para(S[:3])
    c = chunks[0]
    one = build_citations([ev(c, 5, 8), ev(c, 4, 6)], chunks, words)        # same sentence twice
    assert len(one.citations) == 1 and one.citations[0].text == "Beta four five six seven."
    adj = build_citations([ev(c, 0, 3), ev(c, 5, 8)], chunks, words)        # adjacent sentences 1 and 2
    assert len(adj.citations) == 1 and adj.citations[0].text.startswith("Alpha") and adj.citations[0].text.endswith("seven.")
    apart = build_citations([ev(c, 0, 3), ev(c, 10, 13)], chunks, words)    # sentences 1 and 3
    assert len(apart.citations) == 2


def test_cross_page_sentence():
    ws = [W(t, page=1, line=0, x=i * 12) for i, t in enumerate("This sentence starts here and".split())]
    ws += [W(t, page=2, block=0, line=0, x=i * 12) for i, t in enumerate("continues on the next page.".split())]
    chunks = build_chunks(ws, [], 180, 30)
    cs = build_citations([ev(chunks[0], 0, 3)], chunks, ws)
    c = cs.citations[0]
    assert c.pages == (1, 2) and c.label == "Page 1\u20132" and [h.page for h in c.highlights] == [1, 2]
    assert cs.pages == (1, 2) and len(cs.links) == 1 and cs.links[0].page == 1


def table_doc():
    """page 12: three sentences; page 14: a sentence and a 2-row table."""
    ws, texts = [], ["Alpha one two three.", "Beta four five six.", "Gamma seven eight nine."]
    for ln, t in enumerate(texts):
        ws += [W(x, page=12, block=ln, line=0, x=k * 12) for k, x in enumerate(t.split())]
    ws += [W(x, page=14, block=0, line=0, x=k * 12) for k, x in enumerate("Delta ten eleven twelve.".split())]
    row0, row1 = len(ws), len(ws) + 3
    ws += [Word(x, BBox(k * 12, 100, k * 12 + 10, 110), 14, 5, 0, 0, "table") for k, x in enumerate("Apple 3 1.50".split())]
    ws += [Word(x, BBox(k * 12, 112, k * 12 + 10, 122), 14, 5, 1, 0, "table") for k, x in enumerate("Pear 7 2.25".split())]
    chunks = build_chunks(ws, [], 180, 30)       # text chunks only; rows added by hand
    from pdfi.models import Table
    tb = Table(14, BBox(0, 100, 40, 122), [["Apple", "3", "1.50"], ["Pear", "7", "2.25"]],
               [(row0, row0 + 3), (row0 + 3, row0 + 6)])
    chunks = build_chunks(ws, [tb], 180, 30)
    return ws, chunks, tb


def test_page_labels_and_summary_like_the_spec():
    ws, chunks, tb = table_doc()
    txt = chunks[0]                                  # words 0-15: p12 S1 0-3, S2 4-7, S3 8-11; p14 "Delta ..." 12-15
    assert txt.kind == "text" and (txt.page_start, txt.page_end) == (12, 14)
    r0 = next(c for c in chunks if c.kind == "table_row" and c.row == 0)
    row = ev(r0, r0.range.start, r0.range.start + 3)
    s1, s3, delta = ev(txt, 0, 4), ev(txt, 8, 12), ev(txt, 12, 16)

    spec = build_citations([s1, row], chunks, ws)
    assert spec.summary == "Evidence found on: Page 12, Page 14 table row"          # the example from the brief
    two_on_p12 = build_citations([s1, s3, row], chunks, ws)
    assert len(two_on_p12.citations) == 3 and [l.label for l in two_on_p12.links] == ["Page 12", "Page 14 table row"]
    both14 = build_citations([delta, row], chunks, ws)
    assert both14.summary == SUMMARY_PREFIX + "Page 14, Page 14 table row"
    assert both14.pages == (14,)
    joined = build_citations([s3, delta], chunks, ws)                                  # touching sentences, across pages
    assert len(joined.citations) == 1 and joined.summary == "Evidence found on: Page 12–14"


def test_table_row_citation_is_the_whole_row_and_rows_stay_separate():
    ws, chunks, tb = table_doc()
    rows = [c for c in chunks if c.kind == "table_row"]
    cs = build_citations([ev(rows[1], rows[1].range.start, rows[1].range.start + 3)], chunks, ws)
    c = cs.citations[0]
    assert c.kind == "table_row" and c.text == "Pear 7 2.25" and (c.table, c.row) == (0, 1)
    assert c.range == rows[1].range and len(c.highlights[0].rects) == 1
    assert c.highlights[0].rects[0].as_tuple() == (0, 112, 34, 122)         # one rect = the row
    partial = build_citations([ev(rows[1], rows[1].range.start, rows[1].range.start + 1)], chunks, ws)
    assert partial.citations[0].text == "Pear 7 2.25"                         # even a one-cell quote -> whole row
    two = build_citations([ev(r, r.range.start, r.range.start + 3) for r in rows[:2]] +
                          [ev(rows[1], rows[1].range.start, rows[1].range.start + 3)], chunks, ws)
    assert [c.text for c in two.citations] == ["Apple 3 1.50", "Pear 7 2.25"]   # adjacent rows not merged, dup dropped


def test_invalid_evidence_is_skipped_never_invented(caplog):
    words, chunks = para(S[:3])
    log = logging.getLogger("t")
    with caplog.at_level(logging.WARNING, logger="t"):
        cs = build_citations([ev(chunks[0], 0, 99999),                      # outside the chunk
                              ValidatedEvidence("c99999", WordRange(0, 3), "", "exact", 1.0)],   # unknown chunk
                             chunks, words, log)
    assert cs.citations == () and cs.summary == "" and cs.links == () and cs.pages == ()
    assert caplog.text.count("citation skipped") == 2


def test_refused_answer_has_no_citations():
    words, chunks = para(S[:3])
    e = [ev(chunks[0], 0, 3)]
    refused = QAResult("q", REFUSAL, True, "number_mismatch", e)
    assert citations_for_result(refused, chunks, words).citations == ()
    ok = QAResult("q", "a", False, "ok", e)
    assert len(citations_for_result(ok, chunks, words).citations) == 1


def test_serialization_roundtrip_and_tamper_detection():
    words, chunks = para(S[:3])
    cs = build_citations([ev(chunks[0], 5, 8)], chunks, words)
    d = citation_to_dict(cs.citations[0])
    assert citation_from_dict(d) == cs.citations[0] and verify_citation(cs.citations[0], words)
    restored = citation_set_from_dicts([d], words)
    assert restored.citations == cs.citations and restored.summary == cs.summary
    assert citation_set_from_dicts([dict(d, text="Beta four five six EIGHT.")], words).citations == ()
    assert citation_set_from_dicts([dict(d, range=[4, 9999])], words).citations == ()
    assert citation_set_from_dicts([{"junk": 1}], words).citations == ()
    other = [W("Different", line=0)] * len(words)
    assert citation_set_from_dicts([d], other).citations == ()               # document changed


# ---------------- geometry against real rendered PDFs ----------------
def ingest(pdf, settings, tmp_path, name="d"):
    d = tmp_path / name
    extract_document(pdf, d, settings)
    words, tables = load_words(d / WORDS_FILE), load_tables(d / TABLES_FILE)
    return words, build_chunks(words, tables, 180, 30), d


def test_wrapped_sentence_gets_one_rect_per_line_on_real_ink(wrapped_pdf, settings, tmp_path):
    words, chunks, _ = ingest(wrapped_pdf, settings, tmp_path)
    c = chunks[0]
    q = "The third sentence goes on and on for quite a while so that it must wrap across several lines"
    evd = validate_quote(q, c, words)
    cit = build_citations([evd], chunks, words).citations[0]
    assert cit.text.startswith("The third sentence") and cit.text.endswith("until now.")
    lines = {(w.block, w.line) for w in words[cit.range.start:cit.range.end]}
    (h,) = cit.highlights
    assert len(h.rects) == len(lines) >= 3
    with pymupdf.open(wrapped_pdf) as d:
        for r in h.rects:
            assert r.x1 > r.x0 and r.y1 > r.y0 and ink_in(d[0], r)
    # exactness: no word OUTSIDE the cited range has its centre inside any highlight rectangle
    for i, w in enumerate(words):
        if cit.range.start <= i < cit.range.end:
            continue
        cx, cy = (w.bbox.x0 + w.bbox.x1) / 2, (w.bbox.y0 + w.bbox.y1) / 2
        assert not any(r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1 for r in h.rects), w.text


def test_end_to_end_table_row_citation(make_table_pdf, settings, tmp_path):
    pdf = make_table_pdf()
    words, chunks, d = ingest(pdf, settings, tmp_path)
    s = Settings(embed_batch=4)
    r = build_retriever(words, chunks, d, FakeEmbedder(), s)
    row = next(c for c in chunks if c.kind == "table_row" and c.row == 2)
    llm = ScriptedLLM(js([(row.chunk_id, "Banana 12 0.75")], "Banana: 12 units at 0.75."))
    res = Answerer(words, r, llm, s).answer("banana price")
    cs = citations_for_result(res, chunks, words)
    assert not res.refused and cs.summary == "Evidence found on: Page 1 table row"
    cit = cs.citations[0]
    assert cit.text == "Banana 12 0.75" and cit.range == row.range
    rect = cit.highlights[0].rects[0]
    union = words[row.range.start].bbox
    for w in words[row.range.start:row.range.end]:
        union = union.union(w.bbox)
    assert rect == union
    with pymupdf.open(pdf) as doc:
        assert ink_in(doc[0], rect)


@pytest.mark.parametrize("rot", [90, 180, 270])
def test_rotated_page_citation_lands_on_ink(make_table_pdf, wrapped_pdf, settings, tmp_path, rot):
    p = tmp_path / f"rot{rot}.pdf"
    with pymupdf.open(wrapped_pdf) as d:
        d[0].set_rotation(rot)
        d.save(p)
    words, chunks, _ = ingest(p, settings, tmp_path, f"r{rot}")
    evd = validate_quote("Second sentence is short", chunks[0], words)
    cit = build_citations([evd], chunks, words).citations[0]
    assert cit.text == "Second sentence is short."
    with pymupdf.open(p) as d:
        page = d[0]
        for r in cit.highlights[0].rects:
            assert page.rect.x0 <= r.x0 and r.x1 <= page.rect.x1 + 0.01 and ink_in(page, r)


def test_ocr_citation_lands_on_scanned_text(scanned_pdf, settings, tmp_path):
    words, chunks, _ = ingest(scanned_pdf, settings, tmp_path)
    evd = validate_quote("Invoice Total 1234", chunks[0], words)
    cit = build_citations([evd], chunks, words).citations[0]
    x0, y0, x1, y1 = SCAN_RECT
    r = cit.highlights[0].rects[0]
    assert x0 - 5 <= r.x0 and r.x1 <= x1 + 5 and y0 - 5 <= r.y0 and r.y1 <= y1 + 5
    with pymupdf.open(scanned_pdf) as d:
        assert ink_in(d[0], r)
