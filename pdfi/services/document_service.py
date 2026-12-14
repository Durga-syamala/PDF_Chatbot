"""The only entry point the UI uses: ingest, open, delete, list, ask, summarize, preview.

Per-document layout: data/documents/<sha256>/ {original.pdf, meta.json, words.jsonl, tables.jsonl,
chunks.json, embeddings.*, faiss.index, bm25.json, chat_history.jsonl, processing.log}.
A document is never reprocessed once meta.json says complete.
"""
from __future__ import annotations
import gc
import io
import json
import logging
import os
import shutil
import time

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterator

from PIL import Image

from pdfi.citations import citations_for_result, citation_to_dict
from pdfi.config import Settings, get_settings, validate_environment
from pdfi.extraction import extract_document, load_tables, load_words, validate_pdf
from pdfi.highlight import build_steps, first_step_of, neighbors, render_page_preview
from pdfi.indexing import (OllamaEmbedder, build_chunks, chunk_text, load_chunks, save_chunks, with_uids,
                           CHUNKS_FILE)
from pdfi.ingestion import convert_to_pdf, detect_format
from pdfi.models import ProgressEvent
from pdfi.qa import Answerer, Final, GroqLLM, OllamaLLM, Reset, Token, retrieval_context
from pdfi.retrieval import build_retriever
from pdfi.utils import PdfiError, close_logger, doc_logger, sha256_bytes
from pathlib import PurePath
from pdfi.evaluation.generator import generate_dataset
from pdfi.evaluation.storage import load_cached_dataset, save_cached_dataset
from pdfi.evaluation.runner import run_evaluation
from pdfi.evaluation.report import save_report
import hashlib

from . import history
from .types import (AnswerDone, AnswerPiece, AnswerReset, ChatMessage, DocumentInfo, Health, HealthItem,
                    OpenedDocument, SourceLink, SourcePreview)

META_FILE = "meta.json"
PDF_FILE = "original.pdf"
ProgressFn = Callable[[float, str], None]       # (fraction 0..1, "Extracting · 60%")

SUMMARY_SYSTEM = ("You summarize documents. Use ONLY the excerpts provided. Do not add facts, numbers or "
                  "names that are not in them. Write 3-5 short sentences of plain prose.")


@dataclass
class _Open:
    sha: str
    dir: Path
    pdf: Path
    info: DocumentInfo
    words: list
    chunks: list
    retriever: object
    answerer: Answerer
    llm: object
    log: logging.Logger
    messages: list[ChatMessage]
    warnings: tuple[str, ...] = ()


EXTRACT_SHARE = 0.85      # share of the bar for reading pages; the rest is internal indexing


def _progress_text(e: ProgressEvent) -> tuple[float, str]:
    """One combined, monotonic 0-99 % figure over the real work (pages read, then chunks indexed).
    Only "Extracting" is ever shown; 100 % is emitted separately, after the document is ready."""
    done = e.page / e.total if e.total else 1.0
    frac = EXTRACT_SHARE * done if e.stage != "embed" else EXTRACT_SHARE + (1 - EXTRACT_SHARE) * done
    pct = min(99, int(frac * 100))
    return pct / 100, f"Extracting · {pct}%"


class DocumentService:
    def __init__(self, settings: Settings | None = None, embedder=None, llm=None):
        self.s = settings or get_settings()
        self._embedder, self._llm = embedder, llm
        self._open: dict[str, _Open] = {}
        self.s.documents_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- health ----------------
    def health(self) -> Health:
        res = validate_environment(self.s)
        return Health(all(r.ok for r in res), tuple(HealthItem(r.name, r.ok, r.detail) for r in res))
    def set_llm_provider(self, provider: str) -> None:
        """Switch the LLM provider for all currently open documents."""
        provider = provider.strip().lower()

        if provider not in {"ollama", "groq"}:
            raise PdfiError(
                f"Unsupported LLM provider: {provider}. "
                "Choose 'ollama' or 'groq'."
            )

        new_settings = replace(self.s, llm_provider=provider)

        # Build the new provider before changing the current configuration.
        if provider == "ollama":
            new_llm = OllamaLLM(new_settings)

        else:
            if not new_settings.groq_api_key.strip():
                raise PdfiError(
                    "GROQ_API_KEY is missing. Add it to your .env file."
                )

            new_llm = GroqLLM(
                api_key=new_settings.groq_api_key,
                model=new_settings.groq_model,
                timeout=new_settings.http_timeout,
            )

        self.s = new_settings

        # Update every document already open in this service.
        for doc in self._open.values():
            doc.llm = new_llm
            doc.answerer.llm = new_llm
    # ---------------- registry ----------------
    def _read_meta(self, d: Path) -> dict | None:
        try:
            return json.loads((d / META_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _write_meta(self, d: Path, meta: dict) -> None:
        tmp = d / (META_FILE + ".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, d / META_FILE)

    @staticmethod
    def _info(meta: dict) -> DocumentInfo:
        return DocumentInfo(meta["sha256"], meta["filename"], meta.get("pages", 0), meta.get("tables", 0),
                            meta.get("images", 0), bool(meta.get("complete")), meta.get("created", 0.0),
                            meta.get("last_opened", meta.get("created", 0.0)),
                            meta.get("format", "pdf"), meta.get("title", ""))

    def list_documents(self) -> list[DocumentInfo]:
        out = []
        for d in self.s.documents_dir.iterdir():
            meta = self._read_meta(d) if d.is_dir() else None
            if meta and "sha256" in meta:
                out.append(self._info(meta))
        return sorted(out, key=lambda i: i.last_opened, reverse=True)

    # ---------------- ingest ----------------
    def ingest(self, filename: str, data: bytes, progress: ProgressFn | None = None) -> OpenedDocument:
        """Store and process an uploaded PDF, DOCX, HTML or Markdown file. The same bytes (same SHA-256)
        are never reprocessed. Non-PDF files are normalized and rendered to a PDF that goes through the
        unchanged PDF pipeline; the original upload is kept next to it as source.<ext>."""
        fmt = detect_format(filename)
        sha = sha256_bytes(data)
        d = self.s.doc_dir(sha)
        meta = self._read_meta(d)
        if meta and meta.get("complete"):
            doc = self._open_doc(sha)
            return OpenedDocument(doc.info, tuple(doc.messages), doc.warnings, reused=True)

        title, conv_warnings = "", ()
        pdf_bytes = data
        if fmt != "pdf":
            conv = convert_to_pdf(filename, data)           # raises a friendly PdfiError; nothing stored yet
            pdf_bytes, title, conv_warnings = conv.pdf, conv.title, conv.warnings
        d.mkdir(parents=True, exist_ok=True)
        pdf = d / PDF_FILE
        pdf.write_bytes(pdf_bytes)
        if fmt != "pdf":
            (d / f"source{PurePath(filename).suffix.lower()}").write_bytes(data)
        try:
            pages, warnings = validate_pdf(pdf, self.s)      # password / invalid / size / page limit
        except PdfiError:
            self._remove_dir(d)
            raise
        self._write_meta(d, {"sha256": sha, "filename": filename, "pages": pages, "complete": False,
                             "created": time.time(), "last_opened": time.time(),
                             "warnings": list(warnings) + list(conv_warnings), "schema": 2, "format": fmt,
                             "source_filename": filename, "title": title})
        doc = self._process(sha, progress)
        return OpenedDocument(doc.info, tuple(doc.messages), doc.warnings, reused=False)

    def _process(self, sha: str, progress: ProgressFn | None) -> _Open:
        d = self.s.doc_dir(sha)
        meta = self._read_meta(d) or {}
        emit = progress or (lambda f, t: None)
        cb = lambda e: emit(*_progress_text(e))
        log = doc_logger(d)
        try:
            res = extract_document(d / PDF_FILE, d, self.s, cb)
            words = load_words(d / "words.jsonl")
            tables = load_tables(d / "tables.jsonl")
            chunks = self._chunks(d, words, tables)
            retriever = build_retriever(words, chunks, d, self._get_embedder(), self.s, cb, log)
        except Exception:
            close_logger(log)
            raise
        meta.update(pages=res.pages, tables=res.tables, images=res.images, complete=True,
                    schema=2, format=meta.get("format", "pdf"), words=len(words), chunks=len(chunks),
                    content_hash=_content_hash(words),
                    warnings=list(dict.fromkeys(list(meta.get("warnings", [])) + res.warnings)))
        self._write_meta(d, meta)
        log.info("document ready: %s pages=%d chunks=%d", meta.get("filename"), res.pages, len(chunks))
        emit(1.0, "Extracting · 100%")                  # only after everything succeeded
        return self._register(sha, meta, words, chunks, retriever, log)

    # ---------------- open / delete ----------------
    def open_document(self, sha: str, progress: ProgressFn | None = None) -> OpenedDocument:
        """Restore a processed document (and its chat) without reprocessing it."""
        doc = self._open_doc(sha, progress)
        return OpenedDocument(doc.info, tuple(doc.messages), doc.warnings, reused=True)

    def _open_doc(self, sha: str, progress: ProgressFn | None = None) -> _Open:
        if sha in self._open:
            return self._open[sha]
        d = self.s.doc_dir(sha)
        meta = self._read_meta(d)
        if not meta:
            raise PdfiError("That PDF is no longer available.")
        if not meta.get("complete"):                     # interrupted upload: resume from checkpoint
            return self._process(sha, progress)
        log = doc_logger(d)
        try:
            words = load_words(d / "words.jsonl")
            chunks = self._chunks(d, words, load_tables(d / "tables.jsonl"))
            retriever = build_retriever(words, chunks, d, self._get_embedder(), self.s, None, log)
        except Exception:
            close_logger(log)
            raise
        meta["last_opened"] = time.time()
        self._write_meta(d, meta)
        return self._register(sha, meta, words, chunks, retriever, log)

    def _chunks(self, d: Path, words, tables) -> list:
        """Load or build the chunks and make sure each carries its content uid. Existing chunks.json
        files (without uids) stay valid: uids are derived on load and persisted on the next save."""
        s = self.s
        chunks = load_chunks(d / CHUNKS_FILE, s.chunk_words, s.chunk_overlap, len(words))
        if chunks is None:
            chunks = with_uids(words, build_chunks(words, tables, s.chunk_words, s.chunk_overlap))
            save_chunks(d / CHUNKS_FILE, chunks, s.chunk_words, s.chunk_overlap, len(words))
            return chunks
        return with_uids(words, chunks)

    def _create_llm(self):
        """Create the configured LLM provider."""
        if self._llm is not None:
            return self._llm

        provider = self.s.llm_provider

        if provider == "ollama":
            return OllamaLLM(self.s)

        if provider == "groq":
            return GroqLLM(
                api_key=self.s.groq_api_key,
                model=self.s.groq_model,
                timeout=self.s.http_timeout,
            )

        raise PdfiError(
            f"Unsupported LLM provider: {provider}. "
            "Choose 'ollama' or 'groq'."
        )

    def _register(self, sha, meta, words, chunks, retriever, log) -> _Open:
        d = self.s.doc_dir(sha)
        llm = self._create_llm()
        doc = _Open(sha=sha, dir=d, pdf=d / PDF_FILE, info=self._info(meta), words=words, chunks=chunks,
                    retriever=retriever, answerer=Answerer(words, retriever, llm, self.s, log), llm=llm,
                    log=log, messages=[], warnings=tuple(meta.get("warnings", [])))
        doc.messages = history.load(d, words, lambda m, cs: self._attach(m, cs))
        self._open[sha] = doc
        return doc
    

    def close_document(self, sha: str) -> None:
        doc = self._open.pop(sha, None)
        if doc:
            close_logger(doc.log)

    def delete_document(self, sha: str) -> None:
        self.close_document(sha)
        self._remove_dir(self.s.doc_dir(sha))

    def get_or_generate_evaluation_dataset(
        self,
        sha: str,
        max_questions: int = 20,
        force_regenerate: bool = False,
    ):
        """Load a cached evaluation dataset or generate and persist a new one."""
        doc = self._open_doc(sha)

        meta = self._read_meta(doc.dir) or {}
        content_hash = meta.get("content_hash") or _content_hash(doc.words)

        if not force_regenerate:
            cached = load_cached_dataset(self.s.data_dir, content_hash)
            if cached is not None:
                return cached

        cases = generate_dataset(
            chunks=doc.chunks,
            words=doc.words,
            llm=doc.llm,
            max_questions=max_questions,
        )

        if not cases:
            raise PdfiError(
                "No valid evaluation questions could be generated for this document."
            )

        save_cached_dataset(
            self.s.data_dir,
            content_hash,
            cases,
        )

        return cases
    def evaluate_document(
        self,
        sha: str,
        max_questions: int = 20,
        force_regenerate: bool = False,
        progress=None,
    ):
        """Evaluate one document and save its timestamped report."""

        doc = self._open_doc(sha)

        # Get generated or cached evaluation questions.
        cases = self.get_or_generate_evaluation_dataset(
            sha,
            max_questions=max_questions,
            force_regenerate=force_regenerate,
        )

        if not cases:
            raise PdfiError("No evaluation cases are available.")

        # Run existing retrieval and answer evaluation.
        results, summary = run_evaluation(
            cases=cases,
            retriever=doc.retriever,
            words=doc.words,
            answerer=doc.answerer,
            progress=progress,
        )

        # Keep reports separate from datasets.
        report_dir = self.s.data_dir / "evaluation" / "reports" / sha

        report_path = save_report(
            dir_=report_dir,
            summary=summary,
            results=results,
            name="evaluation",
        )

        return {
            "document_sha": sha,
            "cases": len(cases),
            "summary": summary,
            "results": results,
            "report_path": report_path,
        }

    @staticmethod
    def _remove_dir(d: Path) -> None:
        gc.collect()                                     # release memmaps before deleting (Windows)
        for attempt in range(3):
            try:
                shutil.rmtree(d)
                return
            except FileNotFoundError:
                return
            except OSError:
                if attempt == 2:
                    raise PdfiError("Could not delete that PDF because a file is still in use. Try again.")
                time.sleep(0.3)
                gc.collect()

    # ---------------- chat ----------------
    @staticmethod
    def _attach(m: ChatMessage, cset) -> None:
        m._set = cset
        m.summary = cset.summary
        m.links = tuple(SourceLink(l.label, _first_step(cset, l.citation)) for l in cset.links)

    def messages(self, sha: str) -> list[ChatMessage]:
        return self._open[sha].messages

    def clear_chat(self, sha: str) -> None:
        doc = self._open[sha]
        doc.messages.clear()
        history.clear(doc.dir)

    def ask(self, sha: str, question: str) -> Iterator[AnswerPiece | AnswerReset | AnswerDone]:
        """Stream one independently answered question. Yields pieces, then one AnswerDone; if the
        final answer is a refusal the UI must replace any text it already showed."""
        doc = self._open[sha]
        question = question.strip()
        user = ChatMessage("user", question)
        prev = next((m.text for m in reversed(doc.messages) if m.role == "user" and m.kind == "answer"), None)
        for ev in doc.answerer.stream(question, retrieval_context(question, prev)):
            if isinstance(ev, Token):
                yield AnswerPiece(ev.text)
            elif isinstance(ev, Reset):
                yield AnswerReset()
            elif isinstance(ev, Final):
                r = ev.result
                cset = citations_for_result(r, doc.chunks, doc.words, doc.log)
                msg = ChatMessage("assistant", r.answer, refused=r.refused, reason=r.reason,
                                  citations=[citation_to_dict(c) for c in cset.citations])
                if cset.citations:
                    self._attach(msg, cset)
                history.append(doc.dir, [user, msg])
                doc.messages += [user, msg]
                yield AnswerDone(msg)

    def summarize(self, sha: str) -> Iterator[AnswerPiece | AnswerDone]:
        """Grounded summary from up to 4 evenly spaced excerpts; no citations."""
        doc = self._open[sha]
        user = ChatMessage("user", "Summarize this document.", kind="summary")
        picks = _spread(doc.chunks, 4)
        if not picks:
            msg = ChatMessage("assistant", "This document has no readable text to summarize.", kind="summary")
            yield AnswerDone(msg)
            return
        excerpts = "\n\n".join(f"[Excerpt {i + 1}, page {c.page_start}]\n{chunk_text(doc.words, c)[:1400]}"
                               for i, c in enumerate(picks))
        messages = [{"role": "system", "content": SUMMARY_SYSTEM},
                    {"role": "user", "content": f"{excerpts}\n\nSummarize the document."}]
        parts: list[str] = []
        for piece in doc.llm.stream(messages, None):
            parts.append(piece)
            yield AnswerPiece(piece)
        text = "".join(parts).strip() or "I could not produce a summary."
        msg = ChatMessage("assistant", text, kind="summary")
        history.append(doc.dir, [user, msg])
        doc.messages += [user, msg]
        yield AnswerDone(msg)

    # ---------------- source preview ----------------
    def source_preview(self, sha: str, msg: ChatMessage, index: int, zoom: bool = True) -> SourcePreview:
        doc = self._open[sha]
        cset = msg._set
        steps = build_steps(cset.citations)
        index = max(0, min(index, len(steps) - 1))
        step = steps[index]
        pv = render_page_preview(doc.pdf, step.page, step.highlights)
        png = pv.png
        if zoom and pv.rects_px:
            png = _crop_to(png, pv.rects_px)
        prev_i, next_i = neighbors(steps, index)
        return SourcePreview(png, step.caption, step.page, index, len(steps), prev_i, next_i,
                             bool(pv.rects_px), cset.citations[step.citation].text)

    # ---------------- internals ----------------
    def _get_embedder(self):
        if self._embedder is None:
            self._embedder = OllamaEmbedder(self.s)
        return self._embedder


def _content_hash(words) -> str:
    """Hash of the document's extracted text (not the file bytes): equal text, equal hash."""
    h = hashlib.sha256()
    for w in words:
        h.update(w.text.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _first_step(cset, citation_idx: int) -> int:
    k = first_step_of(build_steps(cset.citations), citation_idx)
    return k or 0


def _spread(chunks: list, n: int) -> list:
    if len(chunks) <= n:
        return list(chunks)
    return [chunks[round(i * (len(chunks) - 1) / (n - 1))] for i in range(n)]


def _crop_to(png: bytes, rects_px, margin: int = 90) -> bytes:
    img = Image.open(io.BytesIO(png))
    x0 = max(0, int(min(r[0] for r in rects_px)) - margin)
    y0 = max(0, int(min(r[1] for r in rects_px)) - margin)
    x1 = min(img.width, int(max(r[2] for r in rects_px)) + margin)
    y1 = min(img.height, int(max(r[3] for r in rects_px)) + margin)
    out = io.BytesIO()
    img.crop((x0, y0, x1, y1)).save(out, format="PNG")
    return out.getvalue()
