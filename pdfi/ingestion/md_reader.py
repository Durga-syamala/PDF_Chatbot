"""Markdown -> blocks (CommonMark subset: headings, paragraphs, lists, pipe tables, fenced code,
block quotes). Inline markup is reduced to its text. No dependency, no HTML execution."""
from __future__ import annotations
import re

from .blocks import Block, ParsedDocument

_HEAD = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_LIST = re.compile(r"^\s*(?:[-*+]|\d{1,9}[.)])\s+(.*)$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_SETEXT = re.compile(r"^\s{0,3}(=+|-+)\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_RULE = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
_IMG = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_REFLINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_CODE = re.compile(r"`([^`]*)`")
_STRONG = re.compile(r"(\*\*|__)(.+?)\1")
_EM = re.compile(r"(?<![\w*])([*_])(?!\s)(.+?)(?<!\s)\1(?![\w*])")
_STRIKE = re.compile(r"~~(.+?)~~")
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_TAG = re.compile(r"</?[A-Za-z][^>]*>")


def inline(s: str) -> str:
    s = _IMG.sub(r"\1", s)
    s = _LINK.sub(r"\1", s)
    s = _REFLINK.sub(r"\1", s)
    s = _CODE.sub(r"\1", s)
    s = _STRONG.sub(r"\2", s)
    s = _EM.sub(r"\2", s)
    s = _STRIKE.sub(r"\1", s)
    return _TAG.sub("", s)


def _cells(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [inline(c.strip().replace("\\|", "|")) for c in re.split(r"(?<!\\)\|", line)]


def read_markdown(data: bytes) -> ParsedDocument:
    text = data.decode("utf-8-sig", errors="replace")
    text = _COMMENT.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    title = ""
    if lines and lines[0].strip() == "---":               # YAML front matter: metadata, not content
        for j in range(1, len(lines)):
            if lines[j].strip() in ("---", "..."):
                for fm in lines[1:j]:
                    if fm.lower().startswith("title:"):
                        title = fm.split(":", 1)[1].strip().strip("\"'")
                lines = lines[j + 1:]
                break
    blocks: list[Block] = []
    para: list[str] = []

    def flush():
        if para:
            blocks.append(Block("p", inline(" ".join(para))))
            para.clear()

    i = 0
    while i < len(lines):
        ln = lines[i]
        if _FENCE.match(ln):
            flush()
            fence = _FENCE.match(ln).group(1)
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(fence):
                if lines[i].strip():
                    blocks.append(Block("p", lines[i].strip()))
                i += 1
            i += 1
            continue
        if not ln.strip():
            flush()
            i += 1
            continue
        m = _HEAD.match(ln)
        if m:
            flush()
            blocks.append(Block("heading", inline(m.group(2)), len(m.group(1))))
            i += 1
            continue
        if para and _SETEXT.match(ln):                    # "Title\n=====" / "Title\n-----"
            level = 1 if ln.strip().startswith("=") else 2
            blocks.append(Block("heading", inline(" ".join(para)), level))
            para.clear()
            i += 1
            continue
        if _RULE.match(ln):
            flush()
            i += 1
            continue
        if "|" in ln and i + 1 < len(lines) and _TABLE_SEP.match(lines[i + 1]) and "|" in lines[i + 1]:
            flush()
            rows = [_cells(ln)]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_cells(lines[i]))
                i += 1
            blocks.append(Block("table", rows=rows))
            continue
        m = _LIST.match(ln)
        if m:
            flush()
            blocks.append(Block("li", inline(m.group(1))))
            i += 1
            continue
        if ln.lstrip().startswith(">"):
            ln = ln.lstrip()[1:].strip()
        para.append(ln.strip())
        i += 1
    flush()
    if not title:
        title = next((b.text for b in blocks if b.kind == "heading" and b.level == 1), "")
    return ParsedDocument(blocks, title)
