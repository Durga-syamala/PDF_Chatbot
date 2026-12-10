"""Real qwen2.5:1.5b + nomic. Invariants are strict; answer quality checks are on clear questions."""
import pytest

from pdfi.config import Settings
from pdfi.config.env_check import check_ollama
from pdfi.citations import citations_for_result
from pdfi.indexing import OllamaEmbedder
from pdfi.qa import REFUSAL, Answerer, OllamaLLM
from pdfi.qa.normalize import norm_tokens
from pdfi.retrieval import build_retriever
from tests.fakes import mk_words

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(not all(r.ok for r in check_ollama(Settings())), reason="Ollama not available")]

DOCS = [
    "The invoice total is 1,234 dollars and it is payable within thirty days of the invoice date.",
    "Items may be returned within 14 days of purchase for a full refund if they are unused.",
    "The company headquarters are located in Berlin, Germany, and the founder is Maria Keller.",
    "Customer support is available by phone every weekday between nine and five.",
    "The warranty covers manufacturing defects for a period of two years from delivery.",
    "Shipping within the country normally takes five business days.",
]


@pytest.fixture(scope="module")
def answerer(tmp_path_factory):
    s = Settings(embed_batch=4)
    d = tmp_path_factory.mktemp("live")
    words, chunks = mk_words(DOCS)
    r = build_retriever(words, chunks, d, OllamaEmbedder(s), s)
    return Answerer(words, r, OllamaLLM(s), s), words, r.chunks


def check_invariants(res, words):
    """Whatever the model did: refused XOR fully validated, and quotes are real document text."""
    if res.refused:
        assert res.answer == REFUSAL
        return
    assert res.evidence
    for ev in res.evidence:
        span_tokens = norm_tokens(" ".join(w.text for w in words[ev.span.start:ev.span.end]))
        assert span_tokens and ev.text == " ".join(w.text for w in words[ev.span.start:ev.span.end])


@pytest.mark.parametrize("question,needle", [
    ("What is the invoice total?", "1,234"),
    ("How many days do I have to return an item?", "14"),
    ("Where are the company headquarters?", "Berlin"),
])
def test_answerable_questions(answerer, question, needle):
    a, words, chunks = answerer
    res = a.answer(question)
    check_invariants(res, words)
    assert not res.refused, (res.reason, res.raw)
    assert needle.replace(",", "") in res.answer.replace(",", "")
    assert any(needle in ev.text for ev in res.evidence)
    cs = citations_for_result(res, chunks, words)
    assert cs.citations and cs.summary.startswith("Evidence found on: Page 1")
    assert all(c.text in DOCS for c in cs.citations)                 # citation == one exact source sentence
    assert any(needle in c.text for c in cs.citations)


@pytest.mark.parametrize("question", [
    "Who won the football world cup in 2010?",
    "What is the capital of Australia?",
    "How much does the premium plan cost per month?",
])
def test_unanswerable_questions_are_refused(answerer, question):
    a, words, chunks = answerer
    res = a.answer(question)
    check_invariants(res, words)
    assert citations_for_result(res, chunks, words).citations == ()
    assert res.refused and res.answer == REFUSAL, (res.answer, res.raw)
