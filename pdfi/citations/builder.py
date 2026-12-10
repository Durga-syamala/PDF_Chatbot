"""Citations: validated evidence -> the exact supporting sentence(s) or table row.

Nothing here reads LLM text. Input is a ValidatedEvidence (a word span proven to be in a
retrieved chunk); output is a word range plus highlight rectangles computed from the
document's own word boxes.

Mapping rules
* table_row chunk -> the whole row (its range), one rectangle per page.
* text chunk      -> the sentence(s) the quote touches (spans stored with the chunk).
  A quote touching more than MAX_SENTENCES sentences falls back to exactly the quoted words,
  so a citation is never a paragraph.
* touching/overlapping text ranges are merged; table rows are never merged.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Sequence

from pdfi.models import BBox, Chunk, Citation, PageHighlight, Word, WordRange
from pdfi.qa import QAResult, ValidatedEvidence

MAX_SENTENCES = 3
SUMMARY_PREFIX = "Evidence found on: "


@dataclass(frozen=True)
class SourceLink:
    """One 'View Source' button."""
    label: str
    page: int              # first page of the citation: where the preview opens
    citation: int          # index into CitationSet.citations


@dataclass(frozen=True)
class CitationSet:
    citations: tuple[Citation, ...] = ()
    pages: tuple[int, ...] = ()            # sorted cited pages (previous/next navigation)
    links: tuple[SourceLink, ...] = ()
    summary: str = ""                      # "Evidence found on: Page 12, Page 14 table row"


def _page_label(pages: Sequence[int], kind: str) -> str:
    base = f"Page {pages[0]}" if len(pages) == 1 else f"Page {pages[0]}\u2013{pages[-1]}"
    return base + (" table row" if kind == "table_row" else "")


def _union(rects: list[BBox]) -> BBox:
    out = rects[0]
    for r in rects[1:]:
        out = out.union(r)
    return out


def _highlights(words: Sequence[Word], rng: WordRange, kind: str) -> tuple[PageHighlight, ...]:
    """Rectangles per page: one per text line (words grouped by block+line), or one per row."""
    per_page: dict[int, dict[tuple, BBox]] = {}
    for i in range(rng.start, rng.end):
        w = words[i]
        key = ("row",) if kind == "table_row" else (w.block, w.line)
        lines = per_page.setdefault(w.page, {})
        lines[key] = lines[key].union(w.bbox) if key in lines else w.bbox
    return tuple(PageHighlight(p, tuple(lines.values())) for p, lines in sorted(per_page.items()))


def _sentence_range(chunk: Chunk, span: WordRange) -> WordRange:
    touched = [s for s in chunk.sentences if s.start < span.end and s.end > span.start]
    if not touched or len(touched) > MAX_SENTENCES:
        return span
    return WordRange(touched[0].start, touched[-1].end)


def make_citation(chunk: Chunk, rng: WordRange, kind: str, words: Sequence[Word]) -> Citation:
    pages = tuple(sorted({words[i].page for i in range(rng.start, rng.end)}))
    return Citation(chunk_id=chunk.chunk_id, range=rng, kind=kind, pages=pages,
                    highlights=_highlights(words, rng, kind),
                    text=" ".join(w.text for w in words[rng.start:rng.end]),
                    label=_page_label(pages, kind),
                    table=chunk.table if kind == "table_row" else -1,
                    row=chunk.row if kind == "table_row" else -1)


def build_citations(evidence: Sequence[ValidatedEvidence], chunks: Sequence[Chunk], words: Sequence[Word],
                    log: logging.Logger | None = None) -> CitationSet:
    by_id = {c.chunk_id: c for c in chunks}
    items: list[tuple[str, Chunk, WordRange]] = []
    for ev in evidence:
        chunk = by_id.get(ev.chunk_id)
        if chunk is None or not chunk.range.contains(ev.span) or ev.span.end > len(words):
            if log:
                log.warning("citation skipped: evidence %s %s not inside a known chunk", ev.chunk_id, ev.span)
            continue
        if chunk.kind == "table_row":
            items.append(("table_row", chunk, chunk.range))
        else:
            items.append(("sentence", chunk, _sentence_range(chunk, ev.span)))

    items.sort(key=lambda it: (it[2].start, it[2].end))
    merged: list[tuple[str, Chunk, WordRange]] = []
    for kind, chunk, rng in items:
        if merged:
            pk, pc, pr = merged[-1]
            if kind == "sentence" and pk == "sentence" and rng.start <= pr.end:
                merged[-1] = (pk, pc, WordRange(pr.start, max(pr.end, rng.end)))
                continue
            if kind == "table_row" and pk == "table_row" and rng == pr:
                continue
        merged.append((kind, chunk, rng))

    cites = tuple(make_citation(c, r, k, words) for k, c, r in merged)
    for c in cites:
        if log:
            log.info("citation chunk=%s kind=%s words=%d:%d pages=%s", c.chunk_id, c.kind,
                     c.range.start, c.range.end, c.pages)
    return _assemble(cites)


def _assemble(cites: Sequence[Citation]) -> CitationSet:
    pages = tuple(sorted({p for c in cites for p in c.pages}))
    # one label per (page, kind), text before table rows on the same page
    ordered = sorted(range(len(cites)), key=lambda i: (cites[i].pages[0], cites[i].kind == "table_row",
                                                       cites[i].range.start))
    seen: set[str] = set()
    links: list[SourceLink] = []
    for i in ordered:
        c = cites[i]
        if c.label not in seen:
            seen.add(c.label)
            links.append(SourceLink(c.label, c.pages[0], i))
    summary = SUMMARY_PREFIX + ", ".join(l.label for l in links) if links else ""
    return CitationSet(tuple(cites), pages, tuple(links), summary)


def citations_for_result(result: QAResult, chunks: Sequence[Chunk], words: Sequence[Word],
                         log: logging.Logger | None = None) -> CitationSet:
    """Citations for a finished answer. A refused answer has none (its evidence is only logged)."""
    if result.refused or not result.evidence:
        return CitationSet()
    return build_citations(result.evidence, chunks, words, log)


# ---- persistence (chat history) and re-verification ----
def citation_to_dict(c: Citation) -> dict:
    return {"chunk_id": c.chunk_id, "range": [c.range.start, c.range.end], "kind": c.kind,
            "pages": list(c.pages), "text": c.text, "label": c.label, "table": c.table, "row": c.row,
            "highlights": [{"page": h.page, "rects": [[round(v, 3) for v in r.as_tuple()] for r in h.rects]}
                           for h in c.highlights]}


def citation_from_dict(d: dict) -> Citation:
    return Citation(chunk_id=d["chunk_id"], range=WordRange(*d["range"]), kind=d["kind"],
                    pages=tuple(d["pages"]), text=d["text"], label=d["label"], table=d["table"], row=d["row"],
                    highlights=tuple(PageHighlight(h["page"], tuple(BBox(*r) for r in h["rects"]))
                                     for h in d["highlights"]))


def verify_citation(c: Citation, words: Sequence[Word]) -> bool:
    """True only if the citation still matches the document's words exactly (used when
    restoring saved chats, so a stale or tampered citation is never highlighted)."""
    if c.range.end > len(words):
        return False
    if c.text != " ".join(w.text for w in words[c.range.start:c.range.end]):
        return False
    return c.pages == tuple(sorted({words[i].page for i in range(c.range.start, c.range.end)}))


def citation_set_from_dicts(dicts: Sequence[dict], words: Sequence[Word]) -> CitationSet:
    cites = []
    for d in dicts:
        try:
            c = citation_from_dict(d)
        except (KeyError, TypeError, ValueError):
            continue
        if verify_citation(c, words):
            cites.append(c)
    return _assemble(cites)
