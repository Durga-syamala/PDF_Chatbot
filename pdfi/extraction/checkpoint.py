"""Resume support: progress.json records the last fully written page."""
from __future__ import annotations
import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Checkpoint:
    pages_done: int = 0
    total_pages: int = 0
    words: int = 0
    offset: int = 0                                   # byte offset of words.jsonl after last page
    page_ranges: dict[int, list[int]] = field(default_factory=dict)   # page -> [start, end)
    page_info: dict[int, dict] = field(default_factory=dict)          # page -> {source, dpi, conf}
    tables: int = 0
    tables_offset: int = 0
    images: int = 0
    complete: bool = False

    @classmethod
    def load(cls, path: Path) -> "Checkpoint":
        if not path.exists():
            return cls()
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return cls()
        d["page_ranges"] = {int(k): v for k, v in d.get("page_ranges", {}).items()}
        d["page_info"] = {int(k): v for k, v in d.get("page_info", {}).items()}
        return cls(**d)

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.__dict__), encoding="utf-8")
        os.replace(tmp, path)
