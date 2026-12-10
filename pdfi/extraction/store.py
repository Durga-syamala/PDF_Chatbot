"""words.jsonl persistence. Line i of the file == global word index i."""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Iterable, Iterator

from pdfi.models import BBox, Word


def word_to_dict(w: Word) -> dict:
    return {"t": w.text, "b": [round(v, 3) for v in w.bbox.as_tuple()], "p": w.page,
            "bl": w.block, "ln": w.line, "n": w.word_no, "s": w.source, "c": w.conf}


def word_from_dict(d: dict) -> Word:
    return Word(text=d["t"], bbox=BBox(*d["b"]), page=d["p"], block=d["bl"],
                line=d["ln"], word_no=d["n"], source=d["s"], conf=d["c"])


class WordWriter:
    """Append words page by page; tracks the global word index.

    resume_offset/resume_count: continue a previous run, discarding anything
    written after the last checkpoint (a half-written page).
    """
    def __init__(self, path: Path, resume_offset: int | None = None, resume_count: int = 0):
        path.parent.mkdir(parents=True, exist_ok=True)
        if resume_offset is None or not path.exists():
            self._f = open(path, "wb")
            self.count = 0
        else:
            self._f = open(path, "r+b")
            self._f.truncate(resume_offset)
            self._f.seek(resume_offset)
            self.count = resume_count

    @property
    def offset(self) -> int:
        return self._f.tell()

    def write(self, words: Iterable[Word]) -> tuple[int, int]:
        start = self.count
        for w in words:
            self._f.write((json.dumps(word_to_dict(w), ensure_ascii=False) + "\n").encode("utf-8"))
            self.count += 1
        self._f.flush()
        os.fsync(self._f.fileno())
        return start, self.count

    def close(self) -> None:
        self._f.close()

    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def iter_words(path: Path) -> Iterator[Word]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield word_from_dict(json.loads(line))


def load_words(path: Path) -> list[Word]:
    return list(iter_words(path))
