"""Chunking: sentence-aware text chunks + one chunk per table row.

* Text chunks pack whole sentences up to `chunk_words`, overlapping by whole
  sentences up to `chunk_overlap` words. They never include table words and never
  cross a table (the stream is cut at table boundaries so every range is contiguous).
* Each table row is its own chunk (kind="table_row"); the header row's text is
  attached as context metadata and is NOT part of the verbatim range.
* A chunk is only a word range plus metadata; text is always derived from words.
"""
from __future__ import annotations
import hashlib
import re
from dataclasses import replace
from typing import Sequence

from pdfi.models import Chunk, Table, Word, WordRange

from .sentences import PAGE_NO, split_sentences

MIN_TEXT_WORDS = 3          # drop chunks shorter than this


def _is_page_number(words: Sequence[Word], s: WordRange) -> bool:
    """A sentence that is just a bare number (page number / footer): kept out of chunks."""
    return len(s) == 1 and bool(PAGE_NO.fullmatch(words[s.start].text))


def chunk_text(words: Sequence[Word], chunk: Chunk) -> str:
    """Verbatim text of the chunk: its words, space-joined."""
    return " ".join(w.text for w in words[chunk.range.start:chunk.range.end])


def retrieval_text(words: Sequence[Word], chunk: Chunk) -> str:
    """Text used for embedding/BM25: table rows get their header as context."""
    text = chunk_text(words, chunk)
    return f"{chunk.header} :: {text}" if chunk.header else text


def with_uids(words: Sequence[Word], chunks: Sequence[Chunk]) -> list[Chunk]:
    """Chunks carrying a content-derived `uid` (sha256 of kind + header + verbatim text, 12 hex chars).
    Unchanged text keeps its uid when the document is re-chunked or re-ingested, which is what lets later
    phases re-embed only changed chunks. Identical texts get -2, -3 ... suffixes in document order."""
    seen: dict[str, int] = {}
    out = []
    for c in chunks:
        base = hashlib.sha256(f"{c.kind}\x00{c.header}\x00{chunk_text(words, c)}".encode("utf-8")).hexdigest()[:12]
        seen[base] = seen.get(base, 0) + 1
        uid = base if seen[base] == 1 else f"{base}-{seen[base]}"
        out.append(c if c.uid == uid else replace(c, uid=uid))
    return out


def _text_runs(words: Sequence[Word]) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, w in enumerate(words):
        if w.source == "table":
            if start is not None:
                runs.append((start, i))
                start = None
        elif start is None:
            start = i
    if start is not None:
        runs.append((start, len(words)))
    return runs


def _pack(sents: list[WordRange], target: int, overlap: int) -> list[list[WordRange]]:
    groups, i = [], 0
    while i < len(sents):
        j, total = i, 0
        while j < len(sents) and (j == i or total + len(sents[j]) <= target):
            total += len(sents[j])
            j += 1
        groups.append(sents[i:j])
        if j >= len(sents):
            break
        k, acc = j, 0
        while k - 1 > i and acc + len(sents[k - 1]) <= overlap:
            acc += len(sents[k - 1])
            k -= 1
        i = k
    return groups


def build_chunks(words: Sequence[Word], tables: Sequence[Table], chunk_words: int = 180,
                 chunk_overlap: int = 30) -> list[Chunk]:
    items: list[tuple[int, Chunk]] = []

    for a, b in _text_runs(words):
        sents = split_sentences(list(words), a, b)
        pieces, cur = [], []
        for sp in sents:                                  # bare page numbers split the run
            if _is_page_number(words, sp):
                pieces.append(cur)
                cur = []
            else:
                cur.append(sp)
        pieces.append(cur)
        groups = [g for piece in pieces if piece for g in _pack(piece, chunk_words, chunk_overlap)]
        for group in groups:
            s, e = group[0].start, group[-1].end
            if e - s < MIN_TEXT_WORDS:
                continue
            items.append((s, Chunk("", WordRange(s, e), words[s].page, words[e - 1].page,
                                   "text", tuple(group))))

    for ti, t in enumerate(tables):
        header = " | ".join(c for c in t.rows[0] if c) if t.rows else ""
        for ri, (s, e) in enumerate(t.row_word_ranges):
            if e <= s:
                continue
            r = WordRange(s, e)
            items.append((s, Chunk("", r, words[s].page, words[e - 1].page, "table_row", (r,),
                                   header=header if ri > 0 else "", table=ti, row=ri)))

    items.sort(key=lambda it: (it[0], it[1].range.end))
    return [Chunk(f"c{n:05d}", c.range, c.page_start, c.page_end, c.kind, c.sentences,
                  c.header, c.table, c.row) for n, (_, c) in enumerate(items)]
