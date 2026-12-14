"""A follow-up is retrieved with the previous question; a standalone question is not."""
from pdfi.services import DocumentService
from tests.fakes import FakeEmbedder, ScriptedLLM


def test_followup_retrieval_uses_previous_question(settings, sample_pdf):
    svc = DocumentService(settings, embedder=FakeEmbedder(), llm=ScriptedLLM(""))
    sha = svc.ingest("s.pdf", sample_pdf.read_bytes()).info.sha256
    seen = []
    ans = svc._open[sha].answerer
    orig = ans.retriever.retrieve
    ans.retriever.retrieve = lambda q, *a, **k: (seen.append(q), orig(q, *a, **k))[1]
    list(svc.ask(sha, "What is alpha beta gamma?"))
    list(svc.ask(sha, "When does it start?"))
    list(svc.ask(sha, "Where is the second line located exactly in this document body?"))
    assert "What is alpha beta gamma? When does it start?" in seen
    assert not any("alpha" in q for q in seen[seen.index("What is alpha beta gamma? When does it start?") + 1:]
                   if "start" not in q and "second line" not in q)
    assert all("alpha" not in q for q in seen if "second line" in q)
