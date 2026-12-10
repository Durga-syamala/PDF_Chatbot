import pytest
from pdfi.extraction import extract_document, load_words, load_tables, WORDS_FILE, TABLES_FILE
from pdfi.indexing import (split_sentences, build_chunks, chunk_text, retrieval_text,
                           save_chunks, load_chunks)
from pdfi.models import BBox, Word

B = BBox(0, 0, 1, 1)


def mk(text, page=1, block=0, line=0, source="native"):
    return Word(text, B, page, block, line, 0, source)


def words_of(sentence_text, **kw):
    return [mk(t, **kw) for t in sentence_text.split()]


def spans_text(words, spans):
    return [" ".join(w.text for w in words[s.start:s.end]) for s in spans]


def test_sentence_split_basic_and_abbreviations():
    w = words_of("Dr. Smith went home. He slept. Was it late? Yes! J. K. Rowling wrote it.")
    assert spans_text(w, split_sentences(w, 0, len(w))) == [
        "Dr. Smith went home.", "He slept.", "Was it late?", "Yes!", "J. K. Rowling wrote it."]


def test_sentence_split_numbers_and_lowercase():
    w = words_of("The cost is 3.50 dollars. It was approx. five units. It rose in 2020. Next.")
    assert spans_text(w, split_sentences(w, 0, len(w))) == [
        "The cost is 3.50 dollars.", "It was approx. five units.", "It rose in 2020.", "Next."]


def test_sentence_split_list_marker_and_etc():
    w = [mk("Items:", line=0), mk("1.", line=1), mk("Apples", line=1), mk("etc."), mk("Then", line=2), mk("more.", line=2)]
    assert spans_text(w, split_sentences(w, 0, len(w))) == ["Items: 1. Apples etc.", "Then more."]


def test_label_letters_end_sentences_but_name_initials_do_not():
    w = words_of("Services are described in Schedule A. Invoices are payable in thirty days. See Plan B. Fees apply.")
    assert spans_text(w, split_sentences(w, 0, len(w))) == [
        "Services are described in Schedule A.", "Invoices are payable in thirty days.", "See Plan B.", "Fees apply."]
    w = words_of("It was written by John F. Kennedy. J. K. Rowling agreed.")
    assert spans_text(w, split_sentences(w, 0, len(w))) == ["It was written by John F. Kennedy.", "J. K. Rowling agreed."]


def test_block_change_is_boundary():
    w = words_of("Introduction", block=0) + words_of("This is the body text.", block=1)
    assert spans_text(w, split_sentences(w, 0, len(w))) == ["Introduction", "This is the body text."]


def test_long_unpunctuated_span_is_hard_split():
    w = [mk(f"w{i}", line=i // 10) for i in range(200)]
    spans = split_sentences(w, 0, 200)
    assert len(spans) >= 3 and all(len(s) <= 80 for s in spans)
    assert spans[0].start == 0 and spans[-1].end == 200
    assert all(a.end == b.start for a, b in zip(spans, spans[1:]))


def corpus(n_sent=20, per=10, pages=1):
    words = []
    for s in range(n_sent):
        page = 1 + s * pages // n_sent
        toks = [f"s{s}w{i}" for i in range(per - 1)] + [f"s{s}end."]
        words += [mk(t, page=page, line=s) for t in toks]
        words[-per].__class__  # no-op, keeps linter quiet
    # capitalise sentence starts so boundaries are recognised
    return [Word(w.text.capitalize() if i % per == 0 else w.text, B, w.page, 0, w.line, 0, "native")
            for i, w in enumerate(words)]


def test_packing_whole_sentences_with_overlap_and_full_coverage():
    w = corpus(20, 10)
    chunks = build_chunks(w, [], chunk_words=50, chunk_overlap=10)
    assert len(chunks) > 3
    covered = set()
    for c in chunks:
        assert len(c.range) <= 50 and c.kind == "text"
        assert c.sentences[0].start == c.range.start and c.sentences[-1].end == c.range.end
        assert all(a.end == b.start for a, b in zip(c.sentences, c.sentences[1:]))
        covered |= set(range(c.range.start, c.range.end))
    assert covered == set(range(len(w)))                         # nothing lost
    for a, b in zip(chunks, chunks[1:]):
        assert a.range.start < b.range.start                    # always progresses
        assert 0 <= a.range.end - b.range.start <= 10           # overlap within limit, whole sentences
        assert b.range.start in {s.start for s in a.sentences}


def test_ids_stable_and_deterministic():
    w = corpus(20, 10)
    a, b = build_chunks(w, [], 50, 10), build_chunks(w, [], 50, 10)
    assert a == b and [c.chunk_id for c in a] == [f"c{i:05d}" for i in range(len(a))]


def test_page_span():
    w = corpus(20, 10, pages=2)
    chunks = build_chunks(w, [], 50, 10)
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 2
    assert any(c.page_start == 1 and c.page_end == 2 for c in chunks)
    for c in chunks:
        assert c.page_start == w[c.range.start].page and c.page_end == w[c.range.end - 1].page


def test_crumbs_dropped():
    w = words_of("Hello there friend. Nice to meet you.", block=0) + words_of("12", block=1)
    chunks = build_chunks(w, [], 180, 30)
    assert all(len(c.range) >= 3 for c in chunks) and chunk_text(w, chunks[-1]).endswith("you.")
    assert all("12" not in chunk_text(w, c).split() for c in chunks)     # page number kept out


def test_page_number_between_pages_splits_run_not_text():
    w = (words_of("Alpha beta gamma delta.", page=1, block=0) + words_of("7", page=1, block=1)
         + words_of("Epsilon zeta eta theta.", page=2, block=0))
    texts = [chunk_text(w, c) for c in build_chunks(w, [], 180, 30)]
    assert texts == ["Alpha beta gamma delta.", "Epsilon zeta eta theta."]


def test_oversized_sentence_still_progresses():
    w = [mk(f"w{i}", line=i // 10) for i in range(300)]
    chunks = build_chunks(w, [], 50, 10)
    assert chunks[-1].range.end == 300 and len(chunks) >= 4


def test_table_rows_and_text_do_not_mix(make_table_pdf, settings, tmp_path):
    d = tmp_path / "d"
    extract_document(make_table_pdf(), d, settings)
    words, tables = load_words(d / WORDS_FILE), load_tables(d / TABLES_FILE)
    chunks = build_chunks(words, tables, 180, 30)
    rows = [c for c in chunks if c.kind == "table_row"]
    texts = [c for c in chunks if c.kind == "text"]
    assert [(c.range.start, c.range.end) for c in rows] == tables[0].row_word_ranges
    assert [c.row for c in rows] == [0, 1, 2, 3] and all(c.table == 0 for c in rows)
    assert rows[0].header == "" and rows[2].header == "Item | Qty | Price"
    assert chunk_text(words, rows[2]) == "Banana 12 0.75"
    assert retrieval_text(words, rows[2]) == "Item | Qty | Price :: Banana 12 0.75"
    for c in texts:
        assert all(w.source != "table" for w in words[c.range.start:c.range.end])
    assert [chunk_text(words, c) for c in texts] == ["Price list for fruit.", "End of the list."]
    assert [c.chunk_id for c in chunks] == sorted(c.chunk_id for c in chunks)
    starts = [c.range.start for c in chunks]
    assert starts == sorted(starts)                              # document order


def test_persistence_and_staleness(tmp_path):
    w = corpus(20, 10)
    chunks = build_chunks(w, [], 50, 10)
    p = tmp_path / "chunks.json"
    save_chunks(p, chunks, 50, 10, len(w))
    assert load_chunks(p, 50, 10, len(w)) == chunks
    assert load_chunks(p, 60, 10, len(w)) is None               # params changed -> rebuild
    assert load_chunks(p, 50, 10, len(w) + 1) is None           # words changed -> rebuild
    p.write_text("{broken")
    assert load_chunks(p, 50, 10, len(w)) is None


def test_real_pdf_chunks_cover_all_words(sample_pdf, settings, tmp_path):
    d = tmp_path / "d"
    extract_document(sample_pdf, d, settings)
    words = load_words(d / WORDS_FILE)
    chunks = build_chunks(words, [], 180, 30)
    assert chunk_text(words, chunks[0]).startswith("Alpha beta gamma.")
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 3
