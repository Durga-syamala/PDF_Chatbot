"""HTML -> blocks with the standard-library parser. Scripts, styles, navigation and other non-content
elements are dropped; nothing from the page is ever executed or fetched."""
from __future__ import annotations
from html.parser import HTMLParser

from .blocks import Block, ParsedDocument

SKIP = {"script", "style", "noscript", "template", "svg", "head", "nav", "iframe", "object", "canvas"}
BLOCKS = {"p", "div", "section", "article", "main", "header", "footer", "aside", "blockquote", "pre",
          "ul", "ol", "dl", "dt", "dd", "figure", "figcaption", "address", "form", "fieldset", "details", "summary"}
HEADINGS = {f"h{i}": i for i in range(1, 7)}
VOID_BREAK = {"br", "hr"}


class _Parser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self.title = ""
        self._skip = 0
        self._buf: list[str] = []
        self._kind, self._level = "p", 1
        self._in_title = False
        self._table_depth = 0
        self._rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def _flush(self):
        text = "".join(self._buf)
        self._buf = []
        if text.strip() and self._table_depth == 0:
            self.blocks.append(Block(self._kind, text, self._level))
        self._kind, self._level = "p", 1

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if self._skip or tag in SKIP:
            if tag in SKIP and tag not in ("head",):
                self._skip += 1
            elif tag == "head":
                self._skip += 1
            return
        if tag == "table":
            if self._table_depth == 0:
                self._flush()
                self._rows = []
            self._table_depth += 1
        elif tag == "tr" and self._table_depth:
            self._row = []
        elif tag in ("td", "th") and self._table_depth:
            self._cell = []
        elif self._table_depth:
            if tag in VOID_BREAK or tag in BLOCKS or tag == "li":
                self._add(" ")
        elif tag in HEADINGS:
            self._flush()
            self._kind, self._level = "heading", HEADINGS[tag]
        elif tag == "li":
            self._flush()
            self._kind = "li"
        elif tag in BLOCKS or tag in VOID_BREAK:
            self._flush()

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append("".join(self._cell))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self._rows.append(self._row)
            self._row = None
        elif tag == "table" and self._table_depth:
            self._table_depth -= 1
            if self._table_depth == 0:
                self.blocks.append(Block("table", rows=self._rows))
        elif not self._table_depth and (tag in HEADINGS or tag == "li" or tag in BLOCKS):
            self._flush()

    def _add(self, text):
        (self._cell if self._cell is not None else self._buf).append(text)

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if self._skip:
            return
        if self._table_depth and self._cell is None:
            return
        self._add(data)

    def close(self):
        super().close()
        self._flush()


def read_html(data: bytes) -> ParsedDocument:
    text = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    p = _Parser()
    p.feed(text or "")
    p.close()
    return ParsedDocument(p.blocks, p.title.strip())
