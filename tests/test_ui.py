"""UI smoke tests with Streamlit's AppTest and a scripted LLM (no Ollama needed)."""
import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from pdfi.services import DocumentService, Health
from tests.fakes import FakeEmbedder, ScriptedLLM, js

SCRIPT = """
import streamlit as st
from pdfi.ui import main
main.get_service = lambda uid: st.session_state['svc']
main.render_auth = lambda: {'id': 'test-user', 'username': 'tester'}
main.render_logout = lambda user: None
main.render_account = lambda user: None
main.run()
"""
QUOTE = "The refund window is thirty days from delivery."


@pytest.fixture
def pdf(tmp_path):
    p = tmp_path / "a.pdf"
    d = pymupdf.open()
    d.new_page().insert_text((72, 100), QUOTE, fontsize=12)
    d.save(p)
    return p.read_bytes()


def make_app(settings, health_ok=True):
    llm = ScriptedLLM("")
    svc = DocumentService(settings, embedder=FakeEmbedder(), llm=llm)
    at = AppTest.from_string(SCRIPT, default_timeout=30)
    at.session_state["svc"] = svc
    at.session_state["health"] = (1e18, Health(health_ok, ()))
    return at, svc, llm


def test_empty_state(settings):
    at, _, _ = make_app(settings)
    at.run()
    assert not at.exception
    assert any("Upload a PDF" in i.value for i in at.info)


def test_open_document_shows_name_and_empty_chat_hint(settings, pdf):
    at, svc, _ = make_app(settings)
    sha = svc.ingest("a.pdf", pdf).info.sha256
    at.session_state["active"] = sha
    at.run()
    assert not at.exception
    assert any("Ask a question" in i.value for i in at.info)
    assert any("a.pdf" in b.label for b in at.sidebar.button)


def test_question_shows_answer_and_evidence_button(settings, pdf):
    at, svc, llm = make_app(settings)
    sha = svc.ingest("a.pdf", pdf).info.sha256
    llm.deltas = [js([(svc._open[sha].chunks[0].chunk_id, QUOTE)], "Thirty days.")]
    at.session_state["active"] = sha
    at.run()
    at.chat_input[0].set_value("What is the refund window?").run()
    assert not at.exception
    assert "Thirty days." in " ".join(m.value for m in at.markdown)
    assert any(b.label == "Page 1" for b in at.button)


def test_clear_chat_empties_history_and_disk(settings, pdf):
    at, svc, llm = make_app(settings)
    sha = svc.ingest("a.pdf", pdf).info.sha256
    llm.deltas = [js([(svc._open[sha].chunks[0].chunk_id, QUOTE)], "Thirty days.")]
    at.session_state["active"] = sha
    at.run()
    at.chat_input[0].set_value("What is the refund window?").run()
    next(b for b in at.button if b.label == "Clear chat").click().run()
    assert not at.exception and not at.chat_message
    assert svc.messages(sha) == []
    assert not (settings.doc_dir(sha) / "chat_history.jsonl").exists()


def test_refusal_shows_sentence_and_no_evidence_button(settings, pdf):
    at, svc, llm = make_app(settings)
    sha = svc.ingest("a.pdf", pdf).info.sha256
    llm.deltas = [js([(svc._open[sha].chunks[0].chunk_id, "Not in the document at all.")], "Yes.")]
    at.session_state["active"] = sha
    at.run()
    at.chat_input[0].set_value("Is there a warranty?").run()
    assert "The document does not contain sufficient supporting information." in " ".join(m.value for m in at.markdown)
    assert not any(b.label.startswith("Page") for b in at.button)


def test_ollama_down_shows_friendly_error_not_traceback(settings, pdf):
    from pdfi.utils import OllamaUnavailableError

    class Down:
        model = "x"
        def stream(self, messages, schema=None):
            raise OllamaUnavailableError()
            yield
    at, svc, _ = make_app(settings)
    sha = svc.ingest("a.pdf", pdf).info.sha256
    svc._open[sha].answerer.llm = Down()
    at.session_state["active"] = sha
    at.run()
    at.chat_input[0].set_value("Anything?").run()
    assert not at.exception
    assert any("Ollama isn't running" in e.value for e in at.error)
