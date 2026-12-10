import pytest

from pdfi.config import Settings
from pdfi.evaluation import (EvalCase, aggregate, load_dataset, run_evaluation, save_dataset, save_report,
                             score_retrieval, to_markdown)
from pdfi.indexing import chunk_text
from pdfi.retrieval import BM25Index, HybridRetriever
from pdfi.indexing import VectorIndex
from pdfi.qa import Answerer
from tests.fakes import FakeEmbedder, ScriptedLLM, js, mk_words

SENTS = ["Refunds are accepted within 30 days of purchase.",
         "Shipping to Canada takes 5 business days.",
         "The office is located in Berlin.",
         "Warranty coverage lasts two years."]


def make_retriever():
    words, chunks = mk_words(SENTS)
    texts = [chunk_text(words, c) for c in chunks]
    emb = FakeEmbedder()
    idx = VectorIndex.build(emb.embed_documents(texts))
    return words, HybridRetriever(chunks, texts, BM25Index.build(texts), idx, emb, Settings())


def test_score_retrieval():
    hit, rr, p, r = score_retrieval(["within 30 days"], ["x y", "Refunds within 30 days!", "z"])
    assert (hit, rr) == (True, 0.5) and p == pytest.approx(1 / 3) and r == 1.0
    assert score_retrieval(["nothing"], ["a", "b"]) == (False, 0.0, 0.0, 0.0)
    assert score_retrieval(["a"], []) == (False, 0.0, 0.0, 0.0)


def test_dataset_roundtrip_and_validation(tmp_path):
    cases = [EvalCase("a", "q?", True, ("g",), ("x",)), EvalCase("b", "q2?", False)]
    p = tmp_path / "d.jsonl"
    save_dataset(p, cases)
    assert load_dataset(p) == cases
    p.write_text('{"id": "a", "question": "q"}\n', encoding="utf-8")       # answerable without gold
    with pytest.raises(ValueError):
        load_dataset(p)
    p.write_text('{"id": "a", "question": "q", "answerable": false}\n' * 2, encoding="utf-8")
    with pytest.raises(ValueError):                                          # duplicate id
        load_dataset(p)


def test_retrieval_only_run():
    words, r = make_retriever()
    cases = [EvalCase("q1", "How many days for a refund?", True, ("within 30 days",)),
             EvalCase("q2", "Where is the office?", True, ("located in Berlin",))]
    res, summary = run_evaluation(cases, r, words)
    assert summary["hit_rate"] == 1.0 and summary["mrr"] > 0.5
    assert "abstention_rate" not in summary and summary["retrieval_ms_p95"] >= 0


def test_answer_stage_and_abstention():
    words, r = make_retriever()
    good = js([("c00000", "Refunds are accepted within 30 days of purchase.")], "Refunds are accepted within 30 days.")
    cases = [EvalCase("q1", "How many days for a refund?", True, ("within 30 days",), ("30 days",)),
             EvalCase("q2", "What is the CEO salary?", False)]
    llm = ScriptedLLM(good)
    res, s = run_evaluation(cases, r, words, Answerer(words, r, llm, Settings()))
    assert res[0].answer_ok is True and res[0].refused is False
    assert res[1].refused is True and res[1].answer_ok is True            # no relevant evidence: abstains
    assert s["false_refusal_rate"] == 0.0 and s["correct_abstention_rate"] == 1.0


def test_report_files(tmp_path):
    words, r = make_retriever()
    res, s = run_evaluation([EvalCase("q1", "refund days", True, ("30 days",))], r, words)
    assert "Hit rate" in to_markdown(s, res)
    jp = save_report(tmp_path, s, res)
    assert jp.exists() and jp.with_suffix(".md").exists()
