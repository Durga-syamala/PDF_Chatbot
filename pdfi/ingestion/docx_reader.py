"""DOCX -> blocks using only zipfile + ElementTree (no extra dependency).
Headings, paragraphs, list items and tables are kept in reading order. Headers, footers, comments and
tracked deletions are ignored. Documents carrying a DTD/entities are refused (XML bomb protection)."""
from __future__ import annotations
import io
import re
import zipfile
import xml.etree.ElementTree as ET

from pdfi.utils import PdfiError

from .blocks import Block, ParsedDocument

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MAX_XML_BYTES = 80 * 1024 * 1024
_HEADING = re.compile(r"heading\s*([1-9])", re.I)


def _safe_xml(zf: zipfile.ZipFile, name: str) -> ET.Element | None:
    try:
        info = zf.getinfo(name)
    except KeyError:
        return None
    if info.file_size > MAX_XML_BYTES:
        raise PdfiError("That DOCX is too large to read safely.")
    raw = zf.read(name)
    if b"<!DOCTYPE" in raw[:4096] or b"<!ENTITY" in raw[:65536]:
        raise PdfiError("That DOCX contains unsupported XML and was not opened.")
    try:
        return ET.fromstring(raw)
    except ET.ParseError:
        raise PdfiError("That DOCX could not be read.") from None


def _text(el: ET.Element) -> str:
    parts: list[str] = []
    for n in el.iter():
        if n.tag == W + "t" and n.text:
            parts.append(n.text)
        elif n.tag in (W + "tab", W + "br", W + "cr"):
            parts.append(" ")
    return "".join(parts)


def _heading_level(p: ET.Element, styles: dict[str, str]) -> int:
    ps = p.find(f"{W}pPr/{W}pStyle")
    if ps is None:
        return 0
    sid = ps.get(W + "val", "")
    name = styles.get(sid, sid)
    if name.lower() == "title":
        return 1
    m = _HEADING.search(name) or _HEADING.search(sid)
    return int(m.group(1)) if m else 0


def _walk(parent: ET.Element, styles: dict[str, str], out: list[Block]) -> None:
    for el in parent:
        if el.tag == W + "p":
            text = _text(el)
            lvl = _heading_level(el, styles)
            if lvl:
                out.append(Block("heading", text, min(lvl, 6)))
            elif el.find(f"{W}pPr/{W}numPr") is not None:
                out.append(Block("li", text))
            else:
                out.append(Block("p", text))
        elif el.tag == W + "tbl":
            rows = [[" ".join(_text(p) for p in tc.iter(W + "p")) for tc in tr.findall(W + "tc")]
                    for tr in el.findall(W + "tr")]
            out.append(Block("table", rows=rows))
        elif el.tag in (W + "sdt", W + "sdtContent"):
            _walk(el.find(W + "sdtContent") if el.tag == W + "sdt" and el.find(W + "sdtContent") is not None else el,
                  styles, out)


def read_docx(data: bytes) -> ParsedDocument:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise PdfiError("That file is not a valid DOCX.") from None
    with zf:
        doc = _safe_xml(zf, "word/document.xml")
        if doc is None:
            raise PdfiError("That file is not a valid DOCX.")
        styles: dict[str, str] = {}
        sx = _safe_xml(zf, "word/styles.xml")
        if sx is not None:
            for st in sx.iter(W + "style"):
                nm = st.find(W + "name")
                if nm is not None:
                    styles[st.get(W + "styleId", "")] = nm.get(W + "val", "")
        title = ""
        core = _safe_xml(zf, "docProps/core.xml")
        if core is not None:
            t = core.find("{http://purl.org/dc/elements/1.1/}title")
            title = (t.text or "").strip() if t is not None else ""
    body = doc.find(W + "body")
    blocks: list[Block] = []
    if body is not None:
        _walk(body, styles, blocks)
    return ParsedDocument(blocks, title)
