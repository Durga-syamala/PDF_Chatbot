"""Extraction pipeline: validate -> per page (native, OCR if needed, tables, images).

One page at a time, checkpoint after every page (resumable), progress callback.
Never imports Streamlit.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pdfplumber
import pymupdf

from pdfi.config import Settings, get_settings
from pdfi.models import DocumentStats, ProgressEvent
from pdfi.utils import (FileTooLargeError, InvalidPdfError, PageLimitError,
                        PasswordProtectedError, close_logger, doc_logger)

from .checkpoint import Checkpoint
from .images import count_page_images
from .native import iter_pages, page_native_words
from .ocr import ocr_page
from .store import WordWriter
from .tables import TableWriter, extract_page_tables, offset_table

WORDS_FILE = "words.jsonl"
TABLES_FILE = "tables.jsonl"
PROGRESS_FILE = "progress.json"


ProgressCallback = Callable[[ProgressEvent], None]


@dataclass
class ExtractionResult:
    pages: int
    words: int
    tables: int
    images: int
    page_ranges: dict[int, tuple[int, int]]      # page -> [start, end) global word indices
    page_info: dict[int, dict]
    warnings: list[str] = field(default_factory=list)
    resumed_from: int = 0                        # pages already done when this run started

    @property
    def stats(self) -> DocumentStats:
        return DocumentStats(pages=self.pages, tables=self.tables, images=self.images)


def validate_pdf(pdf_path: Path, s: Settings) -> tuple[int, list[str]]:
    """Return (page_count, warnings) or raise a friendly PdfiError."""
    size_mb = pdf_path.stat().st_size / 1024**2
    if size_mb > s.max_file_mb:
        raise FileTooLargeError(size_mb, s.max_file_mb)
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise InvalidPdfError(type(e).__name__) from None
    with doc:
        if doc.needs_pass:
            raise PasswordProtectedError()
        n = doc.page_count
    if n == 0:
        raise InvalidPdfError("no pages")
    if n > s.page_limit:
        raise PageLimitError(n, s.page_limit)
    warnings = []
    if n > s.page_warn:
        warnings.append(f"This PDF has {n} pages; processing may take a while.")
    return n, warnings


def _result(cp: Checkpoint, warnings: list[str], resumed_from: int) -> ExtractionResult:
    return ExtractionResult(
        pages=cp.total_pages, words=cp.words, tables=cp.tables, images=cp.images,
        page_ranges={p: (r[0], r[1]) for p, r in cp.page_ranges.items()},
        page_info=cp.page_info, warnings=warnings, resumed_from=resumed_from)


def extract_document(pdf_path: Path, doc_dir: Path, s: Settings | None = None,
                     progress: ProgressCallback | None = None) -> ExtractionResult:
    s = s or get_settings()
    total, warnings = validate_pdf(pdf_path, s)
    doc_dir.mkdir(parents=True, exist_ok=True)
    words_path, tables_path = doc_dir / WORDS_FILE, doc_dir / TABLES_FILE
    cp_path = doc_dir / PROGRESS_FILE
    emit = progress or (lambda e: None)

    cp = Checkpoint.load(cp_path)
    if cp.total_pages != total or not words_path.exists():
        cp = Checkpoint(total_pages=total)           # nothing usable to resume
    if cp.complete:
        return _result(cp, warnings, resumed_from=total)

    log = doc_logger(doc_dir)
    resumed_from = cp.pages_done
    resume = cp.pages_done > 0
    log.info("extract start: %s pages=%d resume_from=%d", pdf_path.name, total, resumed_from)
    emit(ProgressEvent("extract", cp.pages_done, total))
    try:
        with WordWriter(words_path, resume_offset=cp.offset if resume else None,
                        resume_count=cp.words) as writer, \
             TableWriter(tables_path, resume_offset=cp.tables_offset if resume else None) as twriter, \
             pdfplumber.open(pdf_path) as plumber:
            for page_no, page in iter_pages(pdf_path, start_page=cp.pages_done + 1):
                t0 = time.time()
                words = page_native_words(page, page_no)
                info = {"source": "native", "dpi": 0, "conf": 100.0, "tables": 0, "images": 0}
                if len(words) < s.ocr_min_native_words:
                    try:
                        ocr = ocr_page(page, page_no, s)
                    except Exception as e:      # OCR failure must not kill the whole upload
                        log.warning("page %d: OCR failed (%s); keeping native words", page_no, e)
                        warnings.append(f"OCR failed on page {page_no}.")
                        ocr = None
                    if ocr is not None and ocr.blank and not words:
                        info.update(source="blank", conf=0.0)
                    elif ocr is not None and len(ocr.words) > len(words):
                        words = ocr.words
                        info.update(source="ocr", dpi=ocr.dpi, conf=round(ocr.mean_conf, 1))

                page_tables = []
                if info["source"] == "native" and words:
                    pl = plumber.pages[page_no - 1]
                    try:
                        words, page_tables = extract_page_tables(pl, words, page_no)
                    except Exception as e:
                        log.warning("page %d: table extraction failed (%s)", page_no, e)
                    finally:
                        pl.flush_cache()
                    info["images"] = count_page_images(page)   # scans: the page image is not an "embedded image"
                info["tables"] = len(page_tables)

                start, end = writer.write(words)
                twriter.write([offset_table(t, start) for t in page_tables])
                cp.page_ranges[page_no] = [start, end]
                cp.page_info[page_no] = info
                cp.tables += len(page_tables)
                cp.images += info["images"]
                cp.pages_done, cp.words = page_no, writer.count
                cp.offset, cp.tables_offset = writer.offset, twriter.offset
                cp.save(cp_path)
                log.info("page %d/%d: %s words=%d tables=%d images=%d dpi=%s conf=%s %.1fs",
                         page_no, total, info["source"], end - start, info["tables"],
                         info["images"], info["dpi"], info["conf"], time.time() - t0)
                emit(ProgressEvent("extract", page_no, total))
        cp.complete = True
        cp.save(cp_path)
        log.info("extract done: words=%d tables=%d images=%d", cp.words, cp.tables, cp.images)
    finally:
        close_logger(log)
    return _result(cp, warnings, resumed_from)
