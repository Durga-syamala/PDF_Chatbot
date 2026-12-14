"""Retrieval + answer quality: question understanding, query expansion, hybrid retrieval, multi-passage
evidence, paraphrases, tables, numbers, citations, invalid evidence, fallback retry, hardware advice,
and the UI/progress requirements. Offline: fake embedder and scripted LLM."""
import json

import pytest
from streamlit.testing.v1 import AppTest

from pdfi.config import Hardware, Settings, recommend_model
from pdfi.models import WordRange
from pdfi.qa import REFUSAL, Answerer, Final, Reset, Token, ValidatedEvidence, answer_problem
from pdfi.qa.prompts import build_messages, context_budget_chars
from pdfi.qa.validator import unsupported_names
from pdfi.retrieval import analyze_query, build_retriever, equivalent_terms, rrf, synonyms_of
from pdfi.services import DocumentService, Health
from pdfi.services.document_service import _progress_text
from pdfi.models import ProgressEvent
from tests.fakes import FakeEmbedder, ScriptedLLM, js, mk_words

DOCS = [
    "The invoice total is 1,234 dollars payable within thirty days.",                        # 0
    "Items may be returned within 14 days of purchase for a full refund.",                   # 1
    "The company headquarters are located in Berlin Germany.",                              # 2
    "Customer support is available by phone every weekday morning.",                        # 3
    "The charge for express shipping is 40 euros per parcel.",                               # 4
    "The warranty covers manufacturing defects for two years from delivery.",                # 5
    "Payments received after the due date incur a late fee of 2 percent per month.",        # 6
]


class ConstEmbedder(FakeEmbedder):
    """Every text has the same vector: dense retrieval adds no signal, so tests isolate the lexical path."""
    def _vec(self, text):
        import numpy as np
        return np.ones(8, dtype=np.float32)


def make(tmp_path, docs=DOCS, embedder=None, **kw):
    words, chunks = mk_words(docs)
    s = Settings(embed_batch=4, **kw)
    return words, build_retriever(words, chunks, tmp_path, embedder or FakeEmbedder(), s), s


def ids(hits):
    return [h.chunk.chunk_id for h in hits]


# ------------------------------------------------------------------ question understanding
def test_query_plan_keeps_original_first_and_adds_controlled_synonyms():
    p = analyze_query("What is the cost of shipping?")
    v = p.variants()
    assert v[0] == ("What is the cost of shipping?", 1.0)           # the user's wording is untouched, top weight
    assert p.keywords == "cost shipping"
    assert {"price", "fee"} <= set(p.added) and len(p.added) <= 8     # capped
    assert all(w < 1.0 for _, w in v[1:])
    deep = analyze_query("What is the cost of shipping?", deep=True)
    assert len(deep.added) > len(p.added) and set(p.added) <= set(deep.added)


def test_query_plan_unknown_words_are_not_expanded():
    p = analyze_query("zorblax quimby")
    assert p.added == () and len(p.variants()) == 1                  # nothing invented


@pytest.mark.parametrize("q,intent", [
    ("When is the invoice due?", "date"), ("How much does it cost?", "number"),
    ("Who founded the company?", "person"), ("Where is the office?", "place"),
    ("Why was the contract cancelled?", "reason"), ("How do I request a refund?", "method"),
    ("Is support available by phone?", "yesno"), ("invoice total", "general")])
def test_intent_detection(q, intent):
    assert analyze_query(q).intent == intent


def test_synonym_lookup_is_stem_aware_and_symmetric():
    assert "price" in synonyms_of("costs") and "cost" in synonyms_of("price")
    assert equivalent_terms("refund") >= {"refund", "reimbursement"}


def test_rrf_weights_favour_the_original_question():
    f = rrf([[1, 2], [2, 1]], k=60, weights=[1.0, 0.5])
    assert f[1] > f[2]
    assert rrf([[1, 2]], 60) == rrf([[1, 2]], 60, weights=[1.0])      # default unchanged


# ------------------------------------------------------------------ retrieval
def test_synonym_question_finds_chunk_with_different_wording(tmp_path):
    words, r, _ = make(tmp_path)
    # "cost" never occurs in the document: the chunk uses "charge"/"fee"
    res = r.retrieve("What is the cost of express shipping?")
    assert "c00004" in ids(res.hits)[:2]


def test_candidate_pool_is_10_to_15_per_retriever_by_default(tmp_path):
    many = [f"Section {i} describes topic number {i} with words alpha{i} beta{i}." for i in range(30)]
    words, r, s = make(tmp_path, many)
    assert 10 <= s.top_k <= 15
    res = r.retrieve("describes topic alpha3")
    assert len(res.candidates) >= s.top_k                              # a full pool was ranked
    assert s.context_chunks <= len(res.hits) <= s.answer_chunks        # 3..8 passages go to the LLM


def test_duplicate_overlapping_chunks_are_dropped(tmp_path):
    words, chunks = mk_words(["Alpha beta gamma delta epsilon zeta eta theta.", "Unrelated other words entirely here."])
    from pdfi.models import Chunk
    c0 = chunks[0]
    dup = Chunk("c00002", c0.range, 1, 1, "text", c0.sentences)       # same words, different id
    r = build_retriever(words, [chunks[0], chunks[1], dup], tmp_path, FakeEmbedder(), Settings(embed_batch=4))
    got = ids(r.retrieve("alpha beta gamma").hits)
    assert not ({"c00000", "c00002"} <= set(got))                      # only one of the duplicates


def test_neighbouring_passage_is_added_for_the_best_text_hit(tmp_path):
    docs = ["Part one of the policy explains eligibility for staff members.",
            "Part two continues with the exclusions that apply afterwards.",
            "Completely different topic about parking spaces and bicycles."] +            [f"Filler {i} concerning gardening sheds and unrelated tools." for i in range(8)]
    words, r, _ = make(tmp_path, docs, context_chunks=1)
    res = r.retrieve("eligibility for staff members")
    roles = {h.chunk.chunk_id: h.role for h in res.hits}
    assert roles["c00000"] == "match" and roles.get("c00001") == "neighbor"
    assert ids(res.hits).index("c00001") == ids(res.hits).index("c00000") + 1   # right after its parent


def test_irrelevant_chunks_do_not_pad_the_context(tmp_path):
    words, r, _ = make(tmp_path, context_chunks=1)
    res = r.retrieve("late fee after due date")
    matches = {h.chunk.chunk_id for h in res.hits if h.role == "match"}
    assert "c00006" in matches and not matches & {"c00001", "c00002", "c00003", "c00005"}


def test_expansion_can_be_switched_off(tmp_path):
    words, r, _ = make(tmp_path, query_expansion=False)
    assert r.retrieve("What is the cost of express shipping?").plan.added == ()


def test_table_rows_keep_header_context(make_table_pdf, settings, tmp_path):
    from pdfi.extraction import extract_document, load_words, load_tables, WORDS_FILE, TABLES_FILE
    from pdfi.indexing import build_chunks
    d = tmp_path / "d"
    extract_document(make_table_pdf(), d, settings)
    words, tables = load_words(d / WORDS_FILE), load_tables(d / TABLES_FILE)
    chunks = build_chunks(words, tables)
    r = build_retriever(words, chunks, d, FakeEmbedder(), Settings(embed_batch=4))
    res = r.retrieve("how many bananas and what is the price")
    top = res.hits[0]
    assert top.chunk.kind == "table_row"
    msg = build_messages("banana price", res.hits, words)[1]["content"]
    assert "columns: Item | Qty | Price) Banana 12 0.75" in msg


def test_context_budget_scales_with_the_context_window():
    small = context_budget_chars(Settings(llm_num_ctx=2048, llm_max_tokens=256))
    big = context_budget_chars(Settings(llm_num_ctx=8192, llm_max_tokens=512))
    assert big > small * 2


# ------------------------------------------------------------------ answers
def run(words, r, s, out, q, llm=None):
    llm = llm or ScriptedLLM(out, 4)
    events = list(Answerer(words, r, llm, s).stream(q))
    assert isinstance(events[-1], Final)
    return llm, events, events[-1].result


def test_paraphrased_question_and_answer_are_accepted(tmp_path):
    words, r, s = make(tmp_path)
    out = js([("c00001", "Items may be returned within 14 days of purchase for a full refund.")],
             "You can send an item back for a complete refund up to 14 days after buying it.")
    _, _, res = run(words, r, s, out, "How long do I have to send an item back?")
    assert not res.refused and res.evidence[0].chunk_id == "c00001"


def test_answer_with_wording_unrelated_to_quote_is_still_refused(tmp_path):
    words, r, s = make(tmp_path)
    out = js([("c00001", "Items may be returned within 14 days of purchase for a full refund.")],
             "Premium subscribers enjoy priority boarding and complimentary beverages onboard.")
    assert run(words, r, s, out, "How long do I have to send an item back?")[2].reason == "not_supported"


def test_multiple_passages_combine_into_one_validated_answer(tmp_path):
    words, r, s = make(tmp_path)
    out = js([("c00000", "The invoice total is 1,234 dollars payable within thirty days."),
              ("c00006", "Payments received after the due date incur a late fee of 2 percent per month.")],
             "The invoice total is 1,234 dollars, payable within thirty days; later payments incur a 2 percent monthly late fee.")
    _, _, res = run(words, r, s, out, "What is the invoice total and what is the late fee for overdue payments?")
    assert not res.refused
    assert [e.chunk_id for e in res.evidence] == ["c00000", "c00006"]
    assert res.evidence[0].span != res.evidence[1].span


def test_one_bad_quote_among_good_ones_is_dropped_not_trusted(tmp_path):
    words, r, s = make(tmp_path)
    out = js([("c00000", "The invoice total is 1,234 dollars payable within thirty days."),
              ("c00006", "Late payments are forgiven completely after one single week of delay")],
             "The invoice total is 1,234 dollars, payable within thirty days.")
    res = run(words, r, s, out, "What is the invoice total and the late fee?")[2]
    assert not res.refused and [e.chunk_id for e in res.evidence] == ["c00000"]     # invented quote never cited


def test_ellipsis_quote_parts_are_each_verified(tmp_path):
    words, r, s = make(tmp_path)
    out = js([("c00000", "The invoice total is 1,234 dollars ... payable within thirty days.")],
             "The invoice total is 1,234 dollars, payable within thirty days.")
    res = run(words, r, s, out, "invoice total")[2]
    assert not res.refused and len(res.evidence) == 2
    bad = js([("c00000", "The invoice total is 1,234 dollars ... paid in full yesterday evening")],
             "The invoice total is 1,234 dollars.")
    assert [e.text for e in run(words, r, s, bad, "invoice total")[2].evidence] == ["The invoice total is 1,234 dollars"]


@pytest.mark.parametrize("answer", [
    "The invoice total is 1,235 dollars.",                  # digit changed
    "The invoice total is 1,234 dollars payable within forty days.",   # number WORD not in the quote
])
def test_numbers_are_verified_against_the_quotes(tmp_path, answer):
    words, r, s = make(tmp_path)
    out = js([("c00000", "The invoice total is 1,234 dollars payable within thirty days.")], answer)
    res = run(words, r, s, out, "What is the invoice total?")[2]
    assert res.refused and res.reason == "number_mismatch" and res.answer == REFUSAL


def test_spelled_out_numbers_match_digits(tmp_path):
    words, r, s = make(tmp_path)
    out = js([("c00005", "The warranty covers manufacturing defects for two years from delivery.")],
             "The warranty covers manufacturing defects for 2 years after delivery.")
    assert not run(words, r, s, out, "How long is the warranty?")[2].refused


def test_invented_name_is_refused_even_if_most_words_match(tmp_path):
    words, r, s = make(tmp_path)
    out = js([("c00002", "The company headquarters are located in Berlin Germany.")],
             "The company headquarters are located in Berlin Germany, near Alexanderplatz.")
    res = run(words, r, s, out, "Where are the headquarters?")[2]
    assert res.refused and res.reason == "not_supported"


def test_invalid_evidence_is_refused_and_never_cited(tmp_path):
    words, r, s = make(tmp_path)
    out = js([("c00001", "Refunds are available for one full year after the order date")], "Refunds last one year.")
    res = run(words, r, s, out, "How long is the refund period?")[2]
    assert res.refused and res.reason == "no_valid_quote" and res.evidence == []


def test_prompt_asks_for_complete_grounded_multi_quote_answers():
    from pdfi.qa.prompts import SYSTEM
    for needle in ("EXACTLY", "1 to 5 quotes", "meaning", "name, number, date", "ONLY"):
        assert needle in SYSTEM
    words, chunks = mk_words(DOCS[:2])
    from pdfi.retrieval import Hit
    msg = build_messages("When is it due?", [Hit(c, i, 1, 1, 1) for i, c in enumerate(chunks)], words, intent="date")
    assert "asks for a date" in msg[1]["content"] and "(page 1)" in msg[1]["content"]


# ------------------------------------------------------------------ validator units
def _ev(text):
    return [ValidatedEvidence("c1", WordRange(0, max(1, len(text.split()))), text, "exact", 1.0)]


def test_semantic_similarity_rescues_a_paraphrase_but_only_with_some_lexical_support():
    ev = _ev("Items may be returned within 14 days of purchase for a full refund")
    para = "Customers could hand products back inside fourteen days for reimbursement"   # few shared words
    assert answer_problem(para, ev, "") == "not_supported"                                # no semantic signal
    assert answer_problem(para, ev, "", lambda a: 0.85) is None                           # paraphrase + similar meaning
    unrelated = "Berlin hosts the biggest airport region"
    assert answer_problem(unrelated, ev, "", lambda a: 0.99) == "not_supported"           # floor: never rescued
    low = "Customers could hand products back inside weeks for refund payments"
    assert answer_problem(low, ev, "", lambda a: 0.40) == "not_supported"                 # similarity too low


def test_question_terms_are_neutral_and_names_must_come_from_evidence_or_question():
    ev = _ev("The warranty covers manufacturing defects for two years from delivery")
    assert answer_problem("The warranty on the Zenith router lasts two years from delivery.", ev,
                          "How long is the warranty on the Zenith router?") is None
    assert unsupported_names("It was written by Maria Keller in Paris.", ev, "") == ["Maria", "Keller", "Paris"]


# ------------------------------------------------------------------ fallback retry
class SeqLLM:
    model = "seq"

    def __init__(self, *outputs):
        self.outputs, self.calls, self.messages = list(outputs), 0, []

    def stream(self, messages, schema=None):
        self.messages.append(messages)
        out = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        yield from (out[i:i + 5] for i in range(0, len(out), 5))


def _fallback_env(tmp_path, **kw):
    filler = [f"The shed number {i} is full of gardening tools." for i in range(6)]
    docs = filler + ["The charge for priority dispatch is 40 euros per parcel."]
    return make(tmp_path, docs, ConstEmbedder(), context_chunks=1, answer_chunks=1, top_k=3, **kw)


def test_failed_first_attempt_widens_retrieval_and_retries_with_new_passages(tmp_path):
    words, r, s = _fallback_env(tmp_path)
    q = "What is the cost of express shipping?"
    first = r.retrieve(q)
    assert "c00006" not in ids(first.hits)                            # plain retrieval misses it ...
    deep = r.retrieve(q, deep=True, previous=first.candidates)
    assert "c00006" in ids(deep.hits)                                  # ... the widened one finds it
    good = js([("c00006", "The charge for priority dispatch is 40 euros per parcel.")],
              "Express shipping costs 40 euros per parcel.")
    llm = SeqLLM(js([], ""), good)
    res = Answerer(words, r, llm, s).answer(q)
    assert llm.calls == 2 and not res.refused and res.evidence[0].chunk_id == "c00006"
    assert "first attempt could not be verified" in llm.messages[1][1]["content"]   # retry is flagged
    assert "first attempt" not in llm.messages[0][1]["content"]


def test_fallback_still_refuses_when_the_retry_cannot_be_verified(tmp_path):
    words, r, s = _fallback_env(tmp_path)
    bad = js([("c00006", "Express shipping is free for every order above ten euros")], "Free shipping.")
    llm = SeqLLM(js([], ""), bad)
    res = Answerer(words, r, llm, s).answer("What is the cost of express shipping?")
    assert llm.calls == 2 and res.refused and res.answer == REFUSAL and res.evidence == []


def test_no_retry_when_widening_finds_nothing_new(tmp_path):
    words, r, s = make(tmp_path)                                         # tiny corpus: everything already seen
    llm = SeqLLM(js([], ""))
    res = Answerer(words, r, llm, s).answer("What is the invoice total?")
    assert res.refused and llm.calls == 1


def test_retry_can_be_disabled(tmp_path):
    words, r, s = _fallback_env(tmp_path, fallback_retry=False)
    llm = SeqLLM(js([], ""))
    assert Answerer(words, r, llm, s).answer("What is the cost of express shipping?").refused and llm.calls == 1


class StubRetriever:
    """First retrieval returns only chunk 0; the widened one also returns chunk 1."""
    def __init__(self, chunks):
        from pdfi.retrieval import Hit, Retrieval
        plan = analyze_query("What is the cost of express shipping?")
        self.first = Retrieval([Hit(chunks[0], 0, 1, 1, 1)], [Hit(chunks[0], 0, 1, 1, 1)], plan)
        both = [Hit(chunks[0], 0, 1, 1, 1), Hit(chunks[1], 1, 0.9, 1, 1)]
        self.second = Retrieval(both, both, plan)
        self.deep_calls = 0

    def retrieve(self, q, deep=False, previous=()):
        self.deep_calls += deep
        return self.second if deep else self.first


def test_reset_event_clears_text_shown_by_a_dropped_first_attempt():
    docs = ["Express shipping cost is listed in the shipping section of this price list.",
            "The charge for priority dispatch is 40 euros per parcel."]
    words, chunks = mk_words(docs)
    q = "What is the cost of express shipping?"
    first = js([("c00000", docs[0])],
               docs[0] + " Moreover zebras migrate annually across savannah grasslands seeking fresh pasture and water.")
    good = js([("c00001", docs[1])], "Express shipping costs 40 euros per parcel.")
    ret = StubRetriever(chunks)
    events = list(Answerer(words, ret, SeqLLM(first, good), Settings()).stream(q))
    kinds = [type(e).__name__ for e in events]
    assert "Reset" in kinds and ret.deep_calls == 1
    i = kinds.index("Reset")
    assert any(isinstance(e, Token) for e in events[:i])                 # the dropped attempt had shown text
    shown_after = "".join(e.text for e in events[i + 1:] if isinstance(e, Token))
    assert shown_after.strip() == "Express shipping costs 40 euros per parcel."
    assert not events[-1].result.refused and events[-1].result.answer == shown_after.strip()


def test_service_maps_reset_to_answer_reset(settings, two_fact_pdf):
    from pdfi.services import AnswerReset
    svc = DocumentService(settings, embedder=FakeEmbedder(), llm=ScriptedLLM(""))
    sha = svc.ingest("t.pdf", two_fact_pdf).info.sha256
    svc._open[sha].answerer.stream = lambda q, context="": iter([Token("partial "), Reset(),
                                                    Final(__import__("pdfi.qa", fromlist=["QAResult"]).QAResult(q, REFUSAL, True, "x"))])
    kinds = [type(e).__name__ for e in svc.ask(sha, "anything?")]
    assert kinds == ["AnswerPiece", "AnswerReset", "AnswerDone"]


# --- relevance: a verbatim quote is not enough, it must address the question
def test_quote_about_something_else_cannot_back_an_answer_from_memory(tmp_path):
    words, r, s = make(tmp_path)
    out = js([("c00002", "The company headquarters are located in Berlin Germany.")], "Berlin is the capital of Germany.")
    res = run(words, r, s, out, "Where are the headquarters of the Australia company?")[2]
    assert res.refused and res.reason == "not_relevant" and res.answer == REFUSAL
    from pdfi.qa import question_gap
    assert question_gap("What is the capital of Australia?", _ev("The company headquarters are located in Berlin Germany.")) == "not_relevant"


def test_named_entity_in_question_must_appear_in_the_quotes(tmp_path):
    words, r, s = make(tmp_path)
    out = js([("c00002", "The company headquarters are located in Berlin Germany.")], "The headquarters are in Berlin Germany.")
    assert run(words, r, s, out, "Where are the headquarters of Acme?")[2].reason == "not_relevant"
    assert not run(words, r, s, out, "Where are the headquarters in Germany?")[2].refused


def test_paraphrased_question_needs_some_overlap_plus_semantic_closeness():
    from pdfi.qa import question_gap
    ev = _ev("Items may be returned within 14 days of purchase for a full refund")
    assert question_gap("How long do I have to send an item back to the shop?", ev) == "not_relevant"            # 1 of 4 terms, no embedder
    assert question_gap("How long do I have to send an item back to the shop?", ev, lambda t: 0.8) is None
    assert question_gap("How long do I have to send an item back to the shop?", ev, lambda t: 0.4) == "not_relevant"
    assert question_gap("Which spaceship orbits Jupiter?", ev, lambda t: 0.99) == "not_relevant"      # zero overlap: never rescued
    assert question_gap("What is the refund policy for returns?", ev) is None


# ------------------------------------------------------------------ citations end to end (real PDF)
QUOTE_A = "The refund window is thirty days from delivery."
QUOTE_B = "Refunds are issued to the original payment method."


@pytest.fixture
def two_fact_pdf(tmp_path):
    import pymupdf
    p = tmp_path / "t.pdf"
    d = pymupdf.open()
    pg = d.new_page()
    pg.insert_text((72, 100), QUOTE_A, fontsize=12)
    pg.insert_text((72, 130), QUOTE_B, fontsize=12)
    d.new_page().insert_text((72, 100), "Shipping is handled by regional carriers.", fontsize=12)
    d.save(p)
    return p.read_bytes()


def test_multi_evidence_answer_gets_exact_citations_and_previews(settings, two_fact_pdf):
    svc = DocumentService(settings, embedder=FakeEmbedder(), llm=ScriptedLLM(""))
    sha = svc.ingest("t.pdf", two_fact_pdf).info.sha256
    cid = svc._open[sha].chunks[0].chunk_id
    svc._open[sha].answerer.llm = ScriptedLLM(js([(cid, QUOTE_A), (cid, QUOTE_B)],
                                                  "Refunds are possible for thirty days after delivery and go back to the original payment method."))
    done = list(svc.ask(sha, "How do refunds work?"))[-1].message
    assert not done.refused and len(done.citations) >= 1
    texts = [svc.source_preview(sha, done, l.step).quote for l in done.links]
    joined = " ".join(texts)
    assert QUOTE_A in joined and QUOTE_B in joined                      # both facts are cited, verbatim
    prev = svc.source_preview(sha, done, done.links[0].step)
    assert prev.has_highlight and prev.png[:4] == b"\x89PNG"


def test_refused_answer_has_no_citations(settings, two_fact_pdf):
    svc = DocumentService(settings, embedder=FakeEmbedder(), llm=ScriptedLLM(""))
    sha = svc.ingest("t.pdf", two_fact_pdf).info.sha256
    cid = svc._open[sha].chunks[0].chunk_id
    svc._open[sha].answerer.llm = ScriptedLLM(js([(cid, "Refunds are never possible under any circumstance")], "No refunds."))
    m = list(svc.ask(sha, "Can I get a refund?"))[-1].message
    assert m.refused and m.text == REFUSAL and not m.links and not m.citations


# ------------------------------------------------------------------ progress + UI
def test_progress_is_monotonic_numeric_and_never_shows_chunking_or_early_100():
    seen = []
    for e in [ProgressEvent("extract", i, 10) for i in range(11)] + [ProgressEvent("embed", i, 40) for i in range(41)]:
        f, t = _progress_text(e)
        seen.append((f, t))
        assert t.startswith("Extracting · ") and t.endswith("%") and "hunk" not in t and "ndex" not in t
        assert 0 <= f < 1.0 and t == f"Extracting · {int(f * 100)}%"
    assert [f for f, _ in seen] == sorted(f for f, _ in seen)
    assert seen[0][1] == "Extracting · 0%" and max(f for f, _ in seen) == 0.99


SCRIPT = """
import streamlit as st
from pdfi.ui import main
main.get_service = lambda uid: st.session_state['svc']
main.render_auth = lambda: {'id': 'test-user', 'username': 'tester'}
main.render_logout = lambda user: None
main.render_account = lambda user: None
main.run()
"""


def _app(settings, ok=True):
    svc = DocumentService(settings, embedder=FakeEmbedder(), llm=ScriptedLLM(""))
    at = AppTest.from_string(SCRIPT, default_timeout=30)
    at.session_state["svc"] = svc
    at.session_state["health"] = (1e18, Health(ok, ()))
    return at, svc


def _all_text(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info]
    parts += [b.label for b in at.button] + [s.value for s in at.subheader] + [m.label for m in at.metric]
    return " ".join(parts)


def test_sidebar_has_no_details_section_and_no_chunk_info(settings, two_fact_pdf):
    at, svc = _app(settings)
    sha = svc.ingest("t.pdf", two_fact_pdf).info.sha256
    at.session_state["active"] = sha
    at.run()
    assert not at.exception
    assert not at.sidebar.expander                                       # the Details expander is gone
    side = " ".join(m.value for m in at.sidebar.markdown)
    assert "Details" not in side and "Details" not in " ".join(e.label for e in at.expander)
    assert "hunk" not in _all_text(at)                                   # no "Total Chunks" or chunking text anywhere
    # essentials remain: status, uploader, previous PDFs with Open (the document button) and Delete
    assert any("Ready" in s.value for s in at.sidebar.success)
    assert any(s.value == "Previous PDFs" for s in at.sidebar.subheader)
    assert any("t.pdf" in b.label for b in at.sidebar.button)
    assert at.sidebar.get("file_uploader")


def test_unhealthy_status_still_explains_the_problem(settings):
    svc = DocumentService(settings, embedder=FakeEmbedder(), llm=ScriptedLLM(""))
    from pdfi.services import HealthItem
    at = AppTest.from_string(SCRIPT, default_timeout=30)
    at.session_state["svc"] = svc
    at.session_state["health"] = (1e18, Health(False, (HealthItem("ollama", False, "cannot reach"),)))
    at.run()
    assert any("blocked" in e.value for e in at.sidebar.error)
    assert any("cannot reach" in m.value for m in at.sidebar.markdown)
    assert not at.sidebar.expander


# ------------------------------------------------------------------ hardware advice
@pytest.mark.parametrize("hw,model", [
    (Hardware(4, 2), "qwen2.5:1.5b"), (Hardware(7.9, 4), "qwen2.5:3b"), (Hardware(16, 8), "qwen2.5:3b"),
    (Hardware(32, 16), "qwen2.5:7b"), (Hardware(16, 8, "RTX 3060", 12), "qwen2.5:7b"),
    (Hardware(16, 8, "GTX 1650", 4), "qwen2.5:3b")])
def test_model_recommendation_by_hardware(hw, model):
    rec = recommend_model(hw)
    assert rec.model == model and rec.pull_command == f"ollama pull {model}" and rec.installed is None


def test_recommendation_reports_installed_state_without_downloading():
    assert recommend_model(Hardware(16, 8), {"qwen2.5:3b"}).installed is True
    assert recommend_model(Hardware(16, 8), {"qwen2.5:1.5b"}).installed is False


def test_llm_model_stays_configurable_from_env(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:7b")
    assert Settings().llm_model == "qwen2.5:7b"
