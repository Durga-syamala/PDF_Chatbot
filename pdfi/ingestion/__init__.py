"""Ingestion of non-PDF formats (DOCX, HTML, Markdown) into the PDF pipeline.

convert_to_pdf() parses and normalizes the source into format-neutral blocks, removes empty and repeated
content, and renders a clean PDF. Everything downstream (extraction, tables, chunking, retrieval,
citations, page highlighting) is the unchanged PDF path, so citations and highlights work identically."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import PurePath

from pdfi.utils import PdfiError

from .blocks import Block, ParsedDocument, clean_blocks, normalize_text
from .docx_reader import read_docx
from .html_reader import read_html
from .md_reader import read_markdown
from .render import render_pdf

FORMATS = {".pdf": "pdf", ".docx": "docx", ".html": "html", ".htm": "html", ".md": "markdown",
           ".markdown": "markdown"}
SUPPORTED_EXTENSIONS = tuple(e.lstrip(".") for e in FORMATS)
_READERS = {"docx": read_docx, "html": read_html, "markdown": read_markdown}


@dataclass(frozen=True)
class Converted:
    pdf: bytes
    fmt: str
    title: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)


def detect_format(filename: str) -> str:
    fmt = FORMATS.get(PurePath(filename).suffix.lower())
    if fmt is None:
        raise PdfiError("Unsupported file type. Upload a PDF, DOCX, HTML or Markdown file.")
    return fmt


def convert_to_pdf(filename: str, data: bytes) -> Converted:
    fmt = detect_format(filename)
    if fmt == "pdf":
        raise ValueError("PDF input needs no conversion")
    parsed = _READERS[fmt](data)
    blocks, removed = clean_blocks(parsed.blocks)
    warnings = list(parsed.warnings)
    if removed:
        warnings.append(f"{removed} empty or repeated block(s) were removed.")
    return Converted(render_pdf(blocks), fmt, normalize_text(parsed.title), tuple(warnings))


__all__ = ["Block", "ParsedDocument", "Converted", "FORMATS", "SUPPORTED_EXTENSIONS", "detect_format",
           "convert_to_pdf", "clean_blocks", "normalize_text", "read_docx", "read_html", "read_markdown",
           "render_pdf"]
