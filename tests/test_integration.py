"""End-to-end through DocumentService with a scripted LLM and a fake embedder:
real PDFs (text, table, scan, rotated), real extraction/OCR/index/validation/citations/rendering."""
import io
import json
from dataclasses import replace

import pymupdf
import pytest
from PIL import Image

from pdfi.indexing import chunk_text
from pdfi.services import AnswerDone, DocumentService
from pdfi.utils import PdfiError
from tests.conftest import add_table_page, text_image
from tests.fakes import FakeEmbedder, ScriptedLLM, js

S1 = "The refund window is thirty days from delivery."
S2 = "Shipping to Berlin takes five business days."


def mixed_pdf(path, rotate_table=0):
    doc = pymupdf.open()
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((72, 100), S1, fontsize=12)
    p1.insert_text((72, 140), S2, fontsize=12)
    add_table_page(doc, rotation=rotate_table)
    buf = io.BytesIO()
    text_image("Invoice Total 1234").save(buf, format="PNG")
    p3 = doc.new_page(width=612, height=792)
    p3.insert_image(pymupdf.Rect(72, 100, 468, 208), stream=buf.getvalue())
    doc.save(path)
    doc.close()
    return path.read_bytes()


@pytest.fixture
def env(settings, tmp_path):
    llm, emb = ScriptedLLM(""), FakeEmbedder()
    svc = DocumentService(settings, embedder=emb, llm=llm)
    data = mixed_pdf(tmp_path / "mixed.pdf")
    return svc, llm, emb, data


def chunk_with(svc, sha, needle):
    d = svc._open[sha]
    for c in d.chunks:
        if needle in chunk_text(d.words, c):
            return c, chunk_text(d.words, c)
    raise AssertionError(f"no chunk contains {needle!r}")


def ask(svc, llm, sha, question, evidence, answer):
    llm.deltas = [js(evidence, answer)]
    return list(svc.ask(sha, question))[-1].message


def test_stats_cover_text_table_and_scan(env):
    svc, _, _, data = env
    info = svc.ingest("mixed.pdf", data).info
    assert (info.pages, info.tables) == (3, 1)


def test_text_answer_cites_only_the_exact_sentence(env):
    svc, llm, _, data = env
    sha = svc.ingest("mixed.pdf", data).info.sha256
    c, _ = chunk_with(svc, sha, "refund window")
    m = ask(svc, llm, sha, "How long is the refund window?", [(c.chunk_id, S1)], "Thirty days.")
    assert m.summary == "Evidence found on: Page 1"
    pv = svc.source_preview(sha, m, 0, zoom=False)
    img = Image.open(io.BytesIO(pv.png)).convert("RGB")
    d = svc._open[sha]
    hit = next(w for w in d.words if w.text == "refund")
    other = next(w for w in d.words if w.text == "Berlin")

    def yellow(w):
        s = img.width / 612
        box = (int(w.bbox.x0 * s), int(w.bbox.y0 * s), int(w.bbox.x1 * s), int(w.bbox.y1 * s))
        reg = img.crop(box).getdata()
        return sum(1 for r, g, b in reg if r > 230 and g > 215 and b < g - 40) / max(1, len(reg))
    assert yellow(hit) > 0.3          # cited sentence is highlighted
    assert yellow(other) < 0.02       # the neighbouring sentence is not


def test_table_row_answer_cites_whole_row_label(env):
    svc, llm, _, data = env
    sha = svc.ingest("mixed.pdf", data).info.sha256
    c, text = chunk_with(svc, sha, "Banana")
    assert c.kind == "table_row"
    m = ask(svc, llm, sha, "How many bananas?", [(c.chunk_id, text)], "12 bananas.")
    assert m.summary == "Evidence found on: Page 2 table row"


def test_scanned_page_is_answerable_and_highlighted(env):
    svc, llm, _, data = env
    sha = svc.ingest("mixed.pdf", data).info.sha256
    c, text = chunk_with(svc, sha, "1234")
    quote = "Invoice Total 1234"
    assert quote in text
    m = ask(svc, llm, sha, "What is the invoice total?", [(c.chunk_id, quote)], "The total is 1234.")
    assert not m.refused and "Page 3" in m.summary
    assert svc.source_preview(sha, m, 0).has_highlight


def test_rotated_table_page_still_cites_and_highlights(settings, tmp_path):
    svc = DocumentService(settings, embedder=FakeEmbedder(), llm=ScriptedLLM(""))
    sha = svc.ingest("rot.pdf", mixed_pdf(tmp_path / "rot.pdf", rotate_table=90)).info.sha256
    c, text = chunk_with(svc, sha, "Price list")
    m = ask(svc, svc._open[sha].llm, sha, "What is listed?", [(c.chunk_id, text)], "A price list.")
    assert not m.refused and svc.source_preview(sha, m, 0).has_highlight


def test_hallucinated_quote_and_wrong_number_are_refused_without_sources(env):
    svc, llm, _, data = env
    sha = svc.ingest("mixed.pdf", data).info.sha256
    c, _ = chunk_with(svc, sha, "refund window")
    fake = ask(svc, llm, sha, "Is there a warranty?", [(c.chunk_id, "The warranty lasts ten years.")], "Ten years.")
    wrong = ask(svc, llm, sha, "How long is the refund window?", [(c.chunk_id, S1)], "The window is 90 days.")
    for m in (fake, wrong):
        assert m.refused and m.summary == "" and not m.links
        assert m.text == "The document does not contain sufficient supporting information."


def test_each_question_is_independent(env):
    svc, llm, _, data = env
    sha = svc.ingest("mixed.pdf", data).info.sha256
    c, _ = chunk_with(svc, sha, "refund window")
    ask(svc, llm, sha, "FIRSTQUESTION how long is the refund window?", [(c.chunk_id, S1)], "Thirty days.")
    ask(svc, llm, sha, "SECONDQUESTION what about refunds?", [(c.chunk_id, S1)], "Thirty days.")
    prompt = json.dumps(llm.messages[-1])
    assert "SECONDQUESTION" in prompt and "FIRSTQUESTION" not in prompt and "Thirty days" not in prompt


def test_reopen_after_restart_restores_chat_without_reprocessing(env, settings, monkeypatch):
    svc, llm, emb, data = env
    sha = svc.ingest("mixed.pdf", data).info.sha256
    c, _ = chunk_with(svc, sha, "refund window")
    ask(svc, llm, sha, "How long is the refund window?", [(c.chunk_id, S1)], "Thirty days.")
    import pdfi.services.document_service as ds
    monkeypatch.setattr(ds, "extract_document", lambda *a, **k: pytest.fail("re-extracted"))
    emb2 = FakeEmbedder()
    svc2 = DocumentService(settings, embedder=emb2, llm=ScriptedLLM(""))
    r = svc2.open_document(sha)
    assert emb2.calls == 0                                    # no re-embedding
    assert [m.role for m in r.messages] == ["user", "assistant"]
    assert r.messages[1].links and svc2.source_preview(sha, r.messages[1], 0).has_highlight
    assert svc2.ingest("copy-of-it.pdf", data).reused


def test_interrupted_upload_resumes_from_checkpoint(settings, tmp_path):
    data = mixed_pdf(tmp_path / "m.pdf")
    svc = DocumentService(settings, embedder=FakeEmbedder(fail_on_call=1), llm=ScriptedLLM(""))
    with pytest.raises(PdfiError):
        svc.ingest("m.pdf", data)
    [info] = svc.list_documents()
    assert not info.complete
    seen = []
    svc2 = DocumentService(settings, embedder=FakeEmbedder(), llm=ScriptedLLM(""))
    svc2.open_document(info.sha256, lambda f, t: seen.append(t))
    # extraction was not repeated: progress resumes after the extraction share, and never mentions chunks
    pcts = [int(t.rsplit(" ", 1)[1].rstrip("%")) for t in seen]
    assert seen and min(pcts) >= 85 and pcts == sorted(pcts) and pcts[-1] == 100
    assert all(t.startswith("Extracting") and "hunk" not in t and "Index" not in t for t in seen)
    assert svc2.list_documents()[0].complete


def test_two_documents_keep_separate_chats_and_delete_is_isolated(env, tmp_path):
    svc, llm, _, data = env
    a = svc.ingest("mixed.pdf", data).info.sha256
    d2 = pymupdf.open()
    d2.new_page().insert_text((72, 100), "Totally different document about pandas.")
    p2 = tmp_path / "b.pdf"
    d2.save(p2)
    b = svc.ingest("b.pdf", p2.read_bytes()).info.sha256
    c, _ = chunk_with(svc, a, "refund window")
    ask(svc, llm, a, "How long is the refund window?", [(c.chunk_id, S1)], "Thirty days.")
    assert svc.messages(b) == []
    svc.delete_document(b)
    assert [d.filename for d in svc.list_documents()] == ["mixed.pdf"]
    assert len(svc.messages(a)) == 2


def test_tampered_history_citation_is_dropped(env, settings):
    svc, llm, _, data = env
    sha = svc.ingest("mixed.pdf", data).info.sha256
    c, _ = chunk_with(svc, sha, "refund window")
    ask(svc, llm, sha, "How long is the refund window?", [(c.chunk_id, S1)], "Thirty days.")
    path = settings.doc_dir(sha) / "chat_history.jsonl"
    lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    lines[1]["citations"][0]["text"] = "something that is not in the PDF"
    path.write_text("\n".join(json.dumps(l) for l in lines), encoding="utf-8")
    r = DocumentService(settings, embedder=FakeEmbedder(), llm=ScriptedLLM("")).open_document(sha)
    assert r.messages[1].text == "Thirty days." and not r.messages[1].links


def test_pdf_is_never_modified_by_previews(env, settings):
    svc, llm, _, data = env
    sha = svc.ingest("mixed.pdf", data).info.sha256
    c, _ = chunk_with(svc, sha, "refund window")
    m = ask(svc, llm, sha, "How long is the refund window?", [(c.chunk_id, S1)], "Thirty days.")
    before = (settings.doc_dir(sha) / "original.pdf").read_bytes()
    svc.source_preview(sha, m, 0)
    assert (settings.doc_dir(sha) / "original.pdf").read_bytes() == before == data
