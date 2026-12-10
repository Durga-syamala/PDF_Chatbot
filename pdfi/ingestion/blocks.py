"""Format-neutral document structure produced by every reader, plus normalization and dedup."""
from __future__ import annotations
import re
import unicodedata
from dataclasses import dataclass, field

MIN_DEDUP_WORDS = 12          # only longer paragraphs are treated as repeated boilerplate


@dataclass
class Block:
    kind: str                                  # "heading" | "p" | "li" | "table"
    text: str = ""
    level: int = 1                             # heading level 1-6
    rows: list[list[str]] = field(default_factory=list)   # table only


@dataclass
class ParsedDocument:
    blocks: list[Block]
    title: str = ""
    warnings: list[str] = field(default_factory=list)


_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)   # incl. soft hyphen
_SPACES = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
_LINEBREAK_HYPHEN = re.compile(r"(\w)-\s*\n\s*([a-z])")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize_text(s: str) -> str:
    """Unicode NFC, no control/zero-width characters, hyphenated line breaks re-joined, spaces collapsed."""
    s = unicodedata.normalize("NFC", s).translate(_ZERO_WIDTH)
    s = _CONTROL.sub("", s).replace("\r\n", "\n").replace("\r", "\n")
    s = _LINEBREAK_HYPHEN.sub(r"\1\2", s)
    s = _SPACES.sub(" ", s.replace("\n", " "))
    return s.strip()


def _key(b: Block) -> str:
    return " ".join(c for r in b.rows for c in r).lower() if b.kind == "table" else b.text.lower()


def clean_blocks(blocks: list[Block]) -> tuple[list[Block], int]:
    """Normalize every block, drop empty ones, drop consecutive duplicates and later exact repeats of
    long paragraphs (repeated headers, disclaimers). Returns (blocks, number removed)."""
    out: list[Block] = []
    seen: set[str] = set()
    removed = 0
    for b in blocks:
        if b.kind == "table":
            rows = [[normalize_text(c) for c in r] for r in b.rows]
            rows = [r for r in rows if any(r)]
            if not rows:
                continue
            nb = Block("table", rows=rows)
        else:
            t = normalize_text(b.text)
            if not t:
                continue
            nb = Block(b.kind, t, b.level)
        k = _key(nb)
        if out and out[-1].kind == nb.kind and _key(out[-1]) == k:
            removed += 1
            continue
        if nb.kind == "p" and len(k.split()) >= MIN_DEDUP_WORDS:
            if k in seen:
                removed += 1
                continue
            seen.add(k)
        out.append(nb)
    return out, removed
