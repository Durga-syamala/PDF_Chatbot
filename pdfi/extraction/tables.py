"""Table extraction (pdfplumber) with row-exact word ranges.

Words that fall inside a detected table cell are removed from the normal text
stream and re-emitted row by row (source="table", line=row number). Each row is
therefore one contiguous word-index range, so a table-row citation highlights
exactly that row. Only tables with ruled lines are detected (no scanned/OCR tables).
"""
from __future__ import annotations
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Iterator

from pdfi.models import BBox, Table, Word


MIN_ROWS = 2
MIN_COLS = 2


def _inside(b: BBox, cx: float, cy: float) -> bool:
    return b.x0 <= cx <= b.x1 and b.y0 <= cy <= b.y1


def extract_page_tables(plumber_page, words: list[Word],
                        page_no: int) -> tuple[list[Word], list[Table]]:
    """Return (page words with table words regrouped, tables).

    Table.row_word_ranges are *local* to the returned word list; the caller adds
    the page's global start offset (see offset_table).
    """
    def disp(b):
        # pdfplumber already reports displayed (rotated) top-left points; no conversion needed.
        return BBox(*b)

    specs = []   # (table bbox, [(row bbox, [cell bbox | None])])
    for t in plumber_page.find_tables():
        rows = [(disp(r.bbox), [disp(c) if c else None for c in r.cells]) for r in t.rows]
        ncols = max((len(c) for _, c in rows), default=0)
        if len(rows) >= MIN_ROWS and ncols >= MIN_COLS:
            specs.append((disp(t.bbox), rows, ncols))
    if not specs:
        return words, []

    assign: dict[int, tuple[int, int, int]] = {}
    for i, w in enumerate(words):
        cx, cy = (w.bbox.x0 + w.bbox.x1) / 2, (w.bbox.y0 + w.bbox.y1) / 2
        for ti, (tb, rows, _n) in enumerate(specs):
            if not _inside(tb, cx, cy):
                continue
            for ri, (rb, cells) in enumerate(rows):
                if _inside(rb, cx, cy):
                    ci = next((k for k, c in enumerate(cells) if c and c.x0 <= cx <= c.x1), None)
                    if ci is not None:
                        assign[i] = (ti, ri, ci)
                    break
            break

    by_table: dict[int, dict[int, dict[int, list[Word]]]] = {}
    first_index: dict[int, int] = {}
    for i in sorted(assign):
        ti, ri, ci = assign[i]
        first_index.setdefault(ti, i)
        by_table.setdefault(ti, {}).setdefault(ri, {}).setdefault(ci, []).append(words[i])

    out: list[Word] = []
    tables: dict[int, Table] = {}
    for i, w in enumerate(words):
        if i not in assign:
            out.append(w)
            continue
        ti = assign[i][0]
        if first_index[ti] != i:
            continue                                  # emitted with the table's first word
        tb, _rows, ncols = specs[ti]
        table = Table(page=page_no, bbox=tb, rows=[], row_word_ranges=[])
        row_no = 0
        for ri in sorted(by_table[ti]):
            start = len(out)
            cells_text = [""] * ncols
            for ci in sorted(by_table[ti][ri]):
                cw = by_table[ti][ri][ci]
                cells_text[ci] = " ".join(x.text for x in cw)
                out.extend(replace(x, source="table", line=row_no) for x in cw)
            table.rows.append(cells_text)
            table.row_word_ranges.append((start, len(out)))
            row_no += 1
        tables[ti] = table
    out = [replace(w, word_no=n) for n, w in enumerate(out)]
    return out, [tables[k] for k in sorted(tables)]


def offset_table(t: Table, base: int) -> Table:
    return replace(t, row_word_ranges=[(s + base, e + base) for s, e in t.row_word_ranges])


def table_to_dict(t: Table) -> dict:
    return {"page": t.page, "bbox": [round(v, 3) for v in t.bbox.as_tuple()],
            "rows": t.rows, "ranges": [list(r) for r in t.row_word_ranges]}


def table_from_dict(d: dict) -> Table:
    return Table(page=d["page"], bbox=BBox(*d["bbox"]), rows=d["rows"],
                 row_word_ranges=[tuple(r) for r in d["ranges"]])


class TableWriter:
    """tables.jsonl, one table per line; resumable like WordWriter."""
    def __init__(self, path: Path, resume_offset: int | None = None):
        if resume_offset is None or not path.exists():
            self._f = open(path, "wb")
        else:
            self._f = open(path, "r+b")
            self._f.truncate(resume_offset)
            self._f.seek(resume_offset)

    @property
    def offset(self) -> int:
        return self._f.tell()

    def write(self, tables: list[Table]) -> None:
        for t in tables:
            self._f.write((json.dumps(table_to_dict(t), ensure_ascii=False) + "\n").encode("utf-8"))
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        self._f.close()

    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def iter_tables(path: Path) -> Iterator[Table]:
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield table_from_dict(json.loads(line))


def load_tables(path: Path) -> list[Table]:
    return list(iter_tables(path))
