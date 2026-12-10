import io
import zipfile

import pymupdf
import pytest

from pdfi.indexing import build_chunks, chunk_text, load_chunks, save_chunks, with_uids
from pdfi.ingestion import (Block, clean_blocks, convert_to_pdf, detect_format, normalize_text, read_docx,
                            read_html, read_markdown)
from pdfi.services import DocumentService
from pdfi.utils import PdfiError
from tests.fakes import FakeEmbedder, ScriptedLLM, js, mk_words

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def make_docx(body: str, extra: dict | None = None, doctype: str = "") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", f'<?xml version="1.0"?>{doctype}<w:document {W}><w:body>{body}</w:body></w:document>')
        z.writestr("word/styles.xml", f'<w:styles {W}><w:style w:styleId="Heading1"><w:name w:val="heading 1"/></w:style></w:styles>')
        for k, v in (extra or {}).items():
            z.writestr(k, v)
    return buf.getvalue()


def p(text, style=None, num=False):
    ppr = ""
    if style or num:
        ppr = "<w:pPr>" + (f'<w:pStyle w:val="{style}"/>' if style else "") + ("<w:numPr/>" if num else "") + "</w:pPr>"
    return f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>"


def tbl(rows):
    return "<w:tbl>" + "".join("<w:tr>" + "".join(f"<w:tc>{p(c)}</w:tc>" for c in r) + "</w:tr>" for r in rows) + "</w:tbl>"


DOCX_BODY = (p("Refund Policy", "Heading1") + p("Refunds are accepted within thirty days of delivery.")
             + p("Keep the receipt", num=True) + tbl([["Item", "Qty"], ["Apple", "3"], ["Pear", "5"]]))


# ---------------- normalization ----------------
def test_normalize_text():
    assert normalize_text("exam-\nple\u00a0text\u200b  here\x00") == "example text here"
    assert normalize_text("well-known  term") == "well-known term"       # real hyphens stay


def test_clean_blocks_removes_empty_and_repeats():
    long = "This confidential notice appears on every single page of the document and repeats verbatim"
    blocks = [Block("p", long), Block("p", "  "), Block("p", "Body text"), Block("p", long),
              Block("p", "Body text"), Block("table", rows=[["", ""]])]
    out, removed = clean_blocks(blocks)
    assert [b.text for b in out] == [long, "Body text"] and removed == 2     # repeat + consecutive duplicate
    assert not any(b.kind == "table" for b in out)                           # all-empty table dropped


# ---------------- readers ----------------
def test_docx_reader_structure():
    d = read_docx(make_docx(DOCX_BODY, {"docProps/core.xml": '<cp xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Policy</dc:title></cp>'}))
    kinds = [(b.kind, b.text or b.rows) for b in d.blocks]
    assert kinds[0] == ("heading", "Refund Policy") and d.blocks[0].level == 1
    assert d.blocks[2].kind == "li" and d.blocks[3].rows == [["Item", "Qty"], ["Apple", "3"], ["Pear", "5"]]
    assert d.title == "Policy"


def test_docx_rejects_garbage_and_entities():
    with pytest.raises(PdfiError):
        read_docx(b"not a zip")
    with pytest.raises(PdfiError):
        read_docx(make_docx(p("x"), doctype='<!DOCTYPE d [<!ENTITY a "aaaa">]>'))


def test_html_reader_drops_scripts_and_nav():
    h = (b"<html><head><title>T</title><style>p{}</style></head><body><nav>menu</nav><script>evil()</script>"
         b"<h2>Head</h2><p>Hello <b>big</b> world</p><ul><li>one</li><li>two</li></ul>"
         b"<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table></body></html>")
    d = read_html(h)
    assert d.title == "T"
    flat = [(b.kind, b.text) for b in d.blocks if b.kind != "table"]
    assert flat == [("heading", "Head"), ("p", "Hello big world"), ("li", "one"), ("li", "two")]
    assert next(b for b in d.blocks if b.kind == "table").rows == [["A", "B"], ["1", "2"]]


def test_markdown_reader():
    md = (b"---\ntitle: Doc\n---\n# Top\n\nSome **bold** and [a link](http://x) here.\n\n- a\n- b\n\n"
          b"| K | V |\n|---|---|\n| x | 1 |\n\n```\ncode line\n```\n\nSetext\n======\n")
    d = read_markdown(md)
    assert d.title == "Doc"
    got = [(b.kind, b.text) for b in d.blocks if b.kind != "table"]
    assert got == [("heading", "Top"), ("p", "Some bold and a link here."), ("li", "a"), ("li", "b"),
                   ("p", "code line"), ("heading", "Setext")]
    assert next(b for b in d.blocks if b.kind == "table").rows == [["K", "V"], ["x", "1"]]


def test_detect_format():
    assert detect_format("A.DOCX") == "docx" and detect_format("x.htm") == "html" and detect_format("n.md") == "markdown"
    with pytest.raises(PdfiError):
        detect_format("x.exe")


def test_empty_document_is_a_friendly_error():
    with pytest.raises(PdfiError):
        convert_to_pdf("x.md", b"   \n\n")


def test_rendered_pdf_has_text_and_detected_table():
    c = convert_to_pdf("a.docx", make_docx(DOCX_BODY))
    doc = pymupdf.open(stream=c.pdf)
    text = doc[0].get_text()
    assert "Refunds are accepted within thirty days" in text and "\ufffd" not in text and "- Keep the receipt" in text


# ---------------- chunk identity ----------------
def test_chunk_uids_are_stable_content_hashes(tmp_path):
    words, chunks = mk_words(["Alpha beta gamma delta.", "Epsilon zeta eta theta.", "Alpha beta gamma delta."])
    a = with_uids(words, chunks)
    assert len({c.uid for c in a}) == 3 and a[2].uid == a[0].uid + "-2"      # identical text stays distinct
    words2, chunks2 = mk_words(["New first sentence here.", "Epsilon zeta eta theta."])
    assert with_uids(words2, chunks2)[1].uid == a[1].uid                      # unchanged text, same uid
    path = tmp_path / "chunks.json"
    save_chunks(path, a, 180, 30, len(words))
    assert [c.uid for c in load_chunks(path, 180, 30, len(words))] == [c.uid for c in a]


def test_old_chunks_json_without_uid_still_loads(tmp_path):
    import json
    words, chunks = mk_words(["Alpha beta gamma delta."])
    path = tmp_path / "chunks.json"
    save_chunks(path, chunks, 180, 30, len(words))
    d = json.loads(path.read_text())
    for c in d["chunks"]:
        c.pop("u")
    path.write_text(json.dumps(d))
    loaded = load_chunks(path, 180, 30, len(words))
    assert loaded and loaded[0].uid == "" and with_uids(words, loaded)[0].uid


# ---------------- end to end through the service ----------------
@pytest.fixture
def svc(settings):
    return DocumentService(settings, embedder=FakeEmbedder(), llm=ScriptedLLM(""))


def ask(svc, sha, q, evidence, answer):
    svc._open[sha].llm.deltas = [js(evidence, answer)]
    svc._open[sha].answerer.llm = svc._open[sha].llm
    return list(svc.ask(sha, q))[-1].message


@pytest.mark.parametrize("name,data", [
    ("policy.docx", make_docx(DOCX_BODY)),
    ("policy.html", b"<h1>Refund Policy</h1><p>Refunds are accepted within thirty days of delivery.</p>"
                    b"<table><tr><th>Item</th><th>Qty</th></tr><tr><td>Apple</td><td>3</td></tr></table>"),
    ("policy.md", b"# Refund Policy\n\nRefunds are accepted within thirty days of delivery.\n\n| Item | Qty |\n|---|---|\n| Apple | 3 |\n"),
])
def test_non_pdf_ingest_answer_citation_and_preview(svc, settings, name, data):
    r = svc.ingest(name, data)
    assert r.info.format in ("docx", "html", "markdown") and r.info.pages == 1 and not r.reused
    sha = r.info.sha256
    d = svc._open[sha]
    c = next(c for c in d.chunks if "Refunds are accepted" in chunk_text(d.words, c))
    assert c.uid
    m = ask(svc, sha, "How many days to get a refund?", [(c.chunk_id, "Refunds are accepted within thirty days of delivery.")],
            "Refunds are accepted within thirty days of delivery.")
    assert not m.refused and m.summary.startswith("Evidence found on: Page 1")
    pv = svc.source_preview(sha, m, 0)
    assert pv.png[:4] == b"\x89PNG" and pv.has_highlight and "thirty days" in pv.quote
    assert (settings.doc_dir(sha) / "original.pdf").exists()
    assert list(settings.doc_dir(sha).glob("source.*"))                       # original upload kept
    again = svc.ingest(name, data)
    assert again.reused                                                       # same bytes: not reprocessed


def test_table_rows_become_table_chunks_for_docx(svc):
    sha = svc.ingest("t.docx", make_docx(DOCX_BODY)).info.sha256
    assert svc.list_documents()[0].tables == 1
    assert any(c.kind == "table_row" for c in svc._open[sha].chunks)


def test_unsupported_and_empty_uploads_store_nothing(svc, settings):
    with pytest.raises(PdfiError):
        svc.ingest("x.exe", b"abc")
    with pytest.raises(PdfiError):
        svc.ingest("e.md", b"  ")
    assert svc.list_documents() == [] and not any(settings.documents_dir.iterdir())


def test_meta_schema_v2_and_old_meta_still_listed(svc, settings):
    import json
    sha = svc.ingest("p.md", b"# Title\n\nSome readable body text for the document.\n").info.sha256
    meta = json.loads((settings.doc_dir(sha) / "meta.json").read_text())
    assert meta["schema"] == 2 and meta["format"] == "markdown" and meta["content_hash"] and meta["words"] > 0
    assert meta["source_filename"] == "p.md" and meta["title"] == "Title"
    for k in ("schema", "format", "title", "content_hash"):                  # simulate a pre-upgrade meta.json
        meta.pop(k, None)
    (settings.doc_dir(sha) / "meta.json").write_text(json.dumps(meta))
    info = svc.list_documents()[0]
    assert info.format == "pdf" and info.complete
