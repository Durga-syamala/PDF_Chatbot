import pymupdf
import pytest
from dataclasses import replace
from pdfi.extraction import (extract_document, load_words, validate_pdf, ProgressEvent,
                             WORDS_FILE, PROGRESS_FILE)
from pdfi.utils import (PasswordProtectedError, InvalidPdfError, PageLimitError, FileTooLargeError)


def test_progress_events_and_info(sample_pdf, settings, tmp_path):
    events = []
    res = extract_document(sample_pdf, tmp_path / "d", settings, events.append)
    assert [e.page for e in events] == [0, 1, 2, 3]
    assert str(events[-1]) == "extract: page 3 of 3, 100%"
    assert ProgressEvent("extract", 25, 42).percent == 60
    assert res.pages == 3 and res.words == 9
    assert res.page_ranges == {1: (0, 6), 2: (6, 6), 3: (6, 9)}
    assert res.page_info[1]["source"] == "native" and res.page_info[2]["source"] == "blank"


def test_scanned_pdf_uses_ocr(scanned_pdf, settings, tmp_path):
    res = extract_document(scanned_pdf, tmp_path / "d", settings)
    assert res.page_info[1]["source"] == "ocr"
    words = load_words(tmp_path / "d" / WORDS_FILE)
    assert "Invoice" in [w.text for w in words] and all(w.source == "ocr" for w in words)


def test_resume_after_interruption(sample_pdf, settings, tmp_path):
    clean = extract_document(sample_pdf, tmp_path / "clean", settings)
    d = tmp_path / "broken"

    def boom(e):
        if e.page == 2:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        extract_document(sample_pdf, d, settings, boom)
    with open(d / WORDS_FILE, "ab") as f:                 # simulate a half-written page 3
        f.write(b'{"t": "garb')
    res = extract_document(sample_pdf, d, settings)
    assert res.resumed_from == 2
    assert (d / WORDS_FILE).read_bytes() == (tmp_path / "clean" / WORDS_FILE).read_bytes()
    assert res.page_ranges == clean.page_ranges


def test_completed_doc_not_reprocessed(sample_pdf, settings, tmp_path):
    d = tmp_path / "d"
    extract_document(sample_pdf, d, settings)
    m = (d / WORDS_FILE).stat().st_mtime_ns
    res = extract_document(sample_pdf, d, settings)
    assert res.resumed_from == 3 and (d / WORDS_FILE).stat().st_mtime_ns == m


def test_log_file_written(sample_pdf, settings, tmp_path):
    extract_document(sample_pdf, tmp_path / "d", settings)
    log = (tmp_path / "d" / "processing.log").read_text()
    assert "page 1/3" in log and "extract done" in log


def test_password_protected(sample_pdf, settings, tmp_path):
    enc = tmp_path / "enc.pdf"
    with pymupdf.open(sample_pdf) as d:
        d.save(enc, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
    with pytest.raises(PasswordProtectedError, match="password"):
        validate_pdf(enc, settings)


def test_invalid_file(settings, tmp_path):
    bad = tmp_path / "x.pdf"
    bad.write_text("not a pdf")
    with pytest.raises(InvalidPdfError):
        validate_pdf(bad, settings)


def test_limits(sample_pdf, settings):
    with pytest.raises(PageLimitError):
        validate_pdf(sample_pdf, replace(settings, page_limit=2))
    with pytest.raises(FileTooLargeError):
        validate_pdf(sample_pdf, replace(settings, max_file_mb=0.0001))
    n, warns = validate_pdf(sample_pdf, replace(settings, page_warn=2))
    assert n == 3 and warns
    assert validate_pdf(sample_pdf, settings)[1] == []
