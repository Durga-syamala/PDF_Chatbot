"""chunks.json persistence, with the parameters used so stale chunks can be detected."""
from __future__ import annotations
import json
import os
from pathlib import Path

from pdfi.models import Chunk, WordRange

CHUNKS_FILE = "chunks.json"
VERSION = 1


def chunk_to_dict(c: Chunk) -> dict:
    return {"id": c.chunk_id, "r": [c.range.start, c.range.end], "p": [c.page_start, c.page_end],
            "k": c.kind, "s": [[s.start, s.end] for s in c.sentences],
            "h": c.header, "t": c.table, "row": c.row, "u": c.uid}


def chunk_from_dict(d: dict) -> Chunk:
    return Chunk(chunk_id=d["id"], range=WordRange(*d["r"]), page_start=d["p"][0], page_end=d["p"][1],
                 kind=d["k"], sentences=tuple(WordRange(*s) for s in d["s"]),
                 header=d["h"], table=d["t"], row=d["row"], uid=d.get("u", ""))


def save_chunks(path: Path, chunks: list[Chunk], chunk_words: int, chunk_overlap: int, n_words: int) -> None:
    doc = {"version": VERSION, "chunk_words": chunk_words, "chunk_overlap": chunk_overlap,
           "n_words": n_words, "chunks": [chunk_to_dict(c) for c in chunks]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_chunks(path: Path, chunk_words: int, chunk_overlap: int, n_words: int) -> list[Chunk] | None:
    """Chunks if the file exists and was built with the same parameters; else None (rebuild)."""
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if (d["version"], d["chunk_words"], d["chunk_overlap"], d["n_words"]) != \
                (VERSION, chunk_words, chunk_overlap, n_words):
            return None
        return [chunk_from_dict(c) for c in d["chunks"]]
    except (ValueError, KeyError, OSError):
        return None
