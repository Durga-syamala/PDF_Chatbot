import pymupdf
import pytest

from pdfi.services import AnswerDone, AnswerPiece, DocumentService
from pdfi.utils import PasswordProtectedError, PdfiError
from tests.fakes import FakeEmbedder, ScriptedLLM, js

QUOTE = "The refund window is thirty days from delivery."


def make_pdf(path, pages=2, text=QUOTE):
    doc = pymupdf.open()
    for i in range(pages):
        pg = doc.new_page()
        pg.insert_text((72, 100), text if i == 0 else f"Page {i + 1} contains shipping details only.", fontsize=12)
    doc.save(path)
    doc.close()
    return path.read_bytes()


def svc(settings, output=None):
    llm = ScriptedLLM(output or "")
    return DocumentService(settings, embedder=FakeEmbedder(), llm=llm), llm


def chunk_id(service, sha):
    return service._open[sha].chunks[0].chunk_id


def test_ingest_then_reuse_does_not_reprocess(settings, tmp_path):
    data = make_pdf(tmp_path / "a.pdf")
    s, _ = svc(settings)
    events = []
    r = s.ingest("a.pdf", data, lambda f, t: events.append((f, t)))
    assert (r.info.pages, r.info.tables, r.info.images) == (2, 0, 0)
    assert not r.reused and r.info.complete
    texts = [t for _, t in events]
    pcts = [int(t.rsplit(" ", 1)[1].rstrip("%")) for t in texts]
    assert all(t.startswith("Extracting") and "hunk" not in t and "ndex" not in t for t in texts)
    assert pcts == sorted(pcts) and pcts[0] < 50 and pcts[-1] == 100
    assert pcts.count(100) == 1 and events[-1][0] == 1.0          # 100 % only once, at the very end
    assert all(f < 1.0 for f, _ in events[:-1])
    s2, _ = svc(settings)
    calls = []
    r2 = s2.ingest("again.pdf", data, lambda f, t: calls.append(t))
    assert r2.reused and calls == []
    assert [i.filename for i in s2.list_documents()] == ["a.pdf"]


def test_ask_streams_cites_and_persists_history(settings, tmp_path):
    data = make_pdf(tmp_path / "a.pdf")
    s, llm = svc(settings)
    sha = s.ingest("a.pdf", data).info.sha256
    llm.deltas = [js([(chunk_id(s, sha), QUOTE)], "The refund window is thirty days.")]
    evs = list(s.ask(sha, "How long is the refund window?"))
    done = evs[-1]
    assert isinstance(done, AnswerDone) and any(isinstance(e, AnswerPiece) for e in evs[:-1])
    m = done.message
    assert not m.refused and m.summary == "Evidence found on: Page 1" and len(m.links) == 1
    prev = s.source_preview(sha, m, m.links[0].step)
    assert prev.has_highlight and prev.page == 1 and prev.quote == QUOTE and prev.png[:4] == b"\x89PNG"
    # restore in a new service instance: chat comes back, citation still verified
    s2, _ = svc(settings)
    r = s2.open_document(sha)
    assert [x.role for x in r.messages] == ["user", "assistant"]
    assert r.messages[1].summary == "Evidence found on: Page 1"
    s2.clear_chat(sha)
    s3, _ = svc(settings)
    assert s3.open_document(sha).messages == ()


def test_refusal_has_no_sources(settings, tmp_path):
    s, llm = svc(settings)
    sha = s.ingest("a.pdf", make_pdf(tmp_path / "a.pdf")).info.sha256
    llm.deltas = [js([(chunk_id(s, sha), "A sentence that is not in the document at all.")], "Yes.")]
    m = list(s.ask(sha, "Is there a warranty?"))[-1].message
    assert m.refused and not m.has_sources and m.summary == ""


def test_delete_removes_folder_and_log_handle(settings, tmp_path):
    s, _ = svc(settings)
    sha = s.ingest("a.pdf", make_pdf(tmp_path / "a.pdf")).info.sha256
    assert settings.doc_dir(sha).exists()
    s.delete_document(sha)
    assert not settings.doc_dir(sha).exists() and s.list_documents() == []


def test_password_protected_is_friendly_and_leaves_nothing(settings, tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "secret")
    p = tmp_path / "enc.pdf"
    doc.save(p, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    s, _ = svc(settings)
    with pytest.raises(PasswordProtectedError):
        s.ingest("enc.pdf", p.read_bytes())
    assert s.list_documents() == []


def test_page_limit_refused_and_warning_above_threshold(settings, tmp_path):
    from dataclasses import replace
    st = replace(settings, page_limit=3, page_warn=2)
    s = DocumentService(st, embedder=FakeEmbedder(), llm=ScriptedLLM(""))
    with pytest.raises(PdfiError, match="limit"):
        s.ingest("big.pdf", make_pdf(tmp_path / "big.pdf", pages=4))
    r = s.ingest("ok.pdf", make_pdf(tmp_path / "ok.pdf", pages=3))
    assert any("pages" in w for w in r.warnings)


def test_summarize_is_saved_without_sources(settings, tmp_path):
    s, llm = svc(settings, "The document explains the refund window.")
    sha = s.ingest("a.pdf", make_pdf(tmp_path / "a.pdf")).info.sha256
    evs = list(s.summarize(sha))
    assert evs[-1].message.kind == "summary" and not evs[-1].message.has_sources
    assert QUOTE in llm.messages[-1][1]["content"]
