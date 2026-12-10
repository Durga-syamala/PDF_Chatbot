import json
import httpx
import pytest

from pdfi.config import Settings
from pdfi.qa import (ANSWER_SCHEMA, REFUSAL, Answerer, Final, OllamaLLM, Token)
from pdfi.qa.prompts import SYSTEM, build_messages
from pdfi.retrieval import build_retriever
from pdfi.utils import ModelMissingError, OllamaUnavailableError, PdfiError
from tests.fakes import FakeEmbedder, ScriptedLLM, js, mk_words

DOCS = [
    "The invoice total is 1,234 dollars payable within thirty days.",
    "Our refund policy allows returns within 14 days of purchase.",
    "The head office is located in Berlin Germany.",
    "Support is available by phone every weekday morning.",
]


@pytest.fixture
def env(tmp_path):
    words, chunks = mk_words(DOCS)
    r = build_retriever(words, chunks, tmp_path, FakeEmbedder(), Settings(embed_batch=4, context_chunks=3))
    return words, r


def run(env, output, question="What is the invoice total?", step=4):
    words, r = env
    llm = ScriptedLLM(output, step)
    events = list(Answerer(words, r, llm).stream(question))
    tokens = [e.text for e in events if isinstance(e, Token)]
    finals = [e for e in events if isinstance(e, Final)]
    assert len(finals) == 1 and isinstance(events[-1], Final)
    return llm, tokens, finals[0].result


GOOD = js([("c00000", "The invoice total is 1,234 dollars")], "The invoice total is 1,234 dollars.")


def test_happy_path_streams_validated_answer_with_word_span(env):
    out = js([("c00000", "The invoice total is 1,234 dollars payable within thirty days.")],
             "The invoice total is 1,234 dollars and it is payable within thirty days.")
    llm, tokens, res = run(env, out)
    assert not res.refused and res.reason == "ok"
    assert "".join(tokens).strip() == res.answer == "The invoice total is 1,234 dollars and it is payable within thirty days."
    assert len(tokens) > 1                                          # genuinely streamed after the 8-word check
    ev = res.evidence[0]
    assert ev.chunk_id == "c00000" and ev.method == "exact"
    assert (ev.span.start, ev.span.end) == (0, 10)
    assert ev.text == "The invoice total is 1,234 dollars payable within thirty days."
    assert res.retrieved[0] == "c00000"


def test_short_answer_is_checked_then_shown_whole(env):
    _, tokens, res = run(env, GOOD)
    assert not res.refused and tokens == ["The invoice total is 1,234 dollars."]


def test_no_answer_text_before_evidence_is_validated(env):
    words, r = env
    llm = ScriptedLLM(GOOD, step=3)
    seen_before_first_token = None
    for e in Answerer(words, r, llm).stream("What is the invoice total?"):
        if isinstance(e, Token) and seen_before_first_token is None:
            seen_before_first_token = "".join(llm.deltas[:llm.sent])
    assert '"answer": "' in seen_before_first_token                 # evidence had fully arrived first


def test_invented_quote_refused_and_generation_stopped(env):
    out = js([("c00000", "The invoice total is 5,000 euros paid yesterday")], "The invoice total is 5,000 euros.")
    llm, tokens, res = run(env, out)
    assert res.refused and res.answer == REFUSAL and res.reason == "no_valid_quote"
    assert tokens == [] and llm.closed_early                        # nothing shown, model stopped early


def test_quote_under_wrong_chunk_id_is_reattributed_to_the_chunk_that_really_has_it(env):
    out = js([("c00001", "The invoice total is 1,234 dollars")], "The invoice total is 1,234 dollars.")
    _, _, res = run(env, out)
    assert not res.refused and res.evidence[0].chunk_id == "c00000"


def test_quote_from_a_chunk_that_was_not_retrieved_is_refused(tmp_path):
    words, chunks = mk_words(DOCS)
    r = build_retriever(words, chunks, tmp_path, FakeEmbedder(), Settings(embed_batch=4, context_chunks=1))
    out = js([("c00000", "Support is available by phone every weekday morning")], "Support is by phone.")
    res = list(Answerer(words, r, ScriptedLLM(out), Settings(context_chunks=1)).stream("What is the invoice total?"))[-1].result
    assert res.refused and res.reason == "no_valid_quote"


def test_invented_chunk_id_with_a_real_quote_is_still_checked_against_retrieved_chunks(env):
    out = js([("c00099", "The invoice total is 1,234 dollars")], "The invoice total is 1,234 dollars.")
    assert run(env, out)[2].evidence[0].chunk_id == "c00000"


def test_chunk_id_spelling_is_tolerated_but_quote_still_checked(env):
    out = js([("c1", "refund policy allows returns within 14 days")], "Returns are allowed within 14 days.")
    _, _, res = run(env, out, "What is the refund policy for returns?")
    assert not res.refused and res.evidence[0].chunk_id == "c00001"


def test_number_not_in_evidence_blocks_answer_midstream(env):
    out = js([("c00000", "The invoice total is 1,234 dollars")],
             "The invoice total is 1,234 dollars, or 9999 euros in total.")
    _, tokens, res = run(env, out, step=3)
    assert res.refused and res.reason == "number_mismatch" and res.answer == REFUSAL
    assert "9999" not in "".join(tokens)                            # the bad number never reached the UI
    assert res.evidence                                             # kept for the log, answer is refused


def test_number_formatting_variants_are_supported(env):
    out = js([("c00000", "The invoice total is 1,234 dollars")], "It is 1234 dollars.")
    assert not run(env, out)[2].refused


def test_number_check_covers_final_token_without_trailing_space(env):
    out = js([("c00000", "The invoice total is 1,234 dollars")], "Total 7777")
    res = run(env, out)[2]
    assert res.refused and res.reason == "number_mismatch"


def test_number_in_question_is_not_evidence(env):
    out = js([("c00000", "The invoice total is 1,234 dollars")], "Yes, the total is 5000.")
    assert run(env, out, "Is the invoice total 5000?")[2].reason == "number_mismatch"


def test_model_says_not_found(env):
    _, tokens, res = run(env, js([], ""))
    assert res.refused and res.answer == REFUSAL and res.reason == "no_valid_quote" and tokens == []


def test_empty_answer_with_valid_evidence_is_refused(env):
    out = js([("c00000", "The invoice total is 1,234 dollars")], "")
    assert run(env, out)[2].reason == "empty_answer"


@pytest.mark.parametrize("out", ["not json at all", '{"evidence": [{"chunk_id": "c0", "quo', "", "[]",
                                 '{"evidence": "oops", "answer": "x"}'])
def test_malformed_output_refused(env, out):
    assert run(env, out)[2].refused


def test_answer_first_order_is_buffered_then_validated(env):
    out = js([("c00000", "The invoice total is 1,234 dollars")], "The invoice total is 1,234 dollars.", order="answer_first")
    _, tokens, res = run(env, out)
    assert not res.refused and tokens == [res.answer]
    bad = js([("c00000", "fabricated sentence that is not there")], "x y", order="answer_first")
    assert run(env, bad)[2].reason == "no_valid_quote"


def test_escapes_split_across_deltas(env):
    ans = 'The "invoice" total\nis 1,234 dollars \u2013 caf\u00e9'
    out = js([("c00000", "The invoice total is 1,234 dollars")], ans)
    for step in (1, 2, 3, 5):
        _, tokens, res = run(env, out, step=step)
        assert not res.refused and "".join(tokens).strip() == ans == res.answer


def test_two_valid_evidence_dedupe_and_cap(env):
    q = "The invoice total is 1,234 dollars"
    out = js([("c00000", q), ("c00000", q.lower()), ("c00001", "refund policy allows returns within 14 days")],
             "Total 1,234 and returns in 14 days.")
    _, _, res = run(env, out, "invoice total refund policy returns")
    assert [e.chunk_id for e in res.evidence] == ["c00000", "c00001"]


def test_questions_are_independent_and_prompt_is_small(env):
    words, r = env
    llm = ScriptedLLM(GOOD)
    a = Answerer(words, r, llm)
    a.answer("What is the invoice total?")
    a.answer("Where is the head office?")
    second = llm.messages[1]
    assert len(second) == 2 and "invoice total" not in second[1]["content"].lower().split("question:")[1]
    assert second[0]["content"] == SYSTEM
    assert "[c00002]" in second[1]["content"]


def test_empty_question_or_no_hits_refused(env):
    words, r = env
    for q in ("", "   ", "zzzzqqq"):
        res = Answerer(words, r, ScriptedLLM(GOOD)).answer(q)
        assert res.refused and res.answer == REFUSAL


def test_prompt_contains_table_header_and_respects_size(make_table_pdf, settings, tmp_path):
    from pdfi.extraction import extract_document, load_words, load_tables, WORDS_FILE, TABLES_FILE
    from pdfi.indexing import build_chunks
    d = tmp_path / "d"
    extract_document(make_table_pdf(), d, settings)
    words, tables = load_words(d / WORDS_FILE), load_tables(d / TABLES_FILE)
    chunks = build_chunks(words, tables)
    r = build_retriever(words, chunks, d, FakeEmbedder(), Settings(embed_batch=4))
    hits = r.search("banana price")
    msg = build_messages("banana price", hits, words)[1]["content"]
    assert "columns: Item | Qty | Price) Banana 12 0.75" in msg
    llm = ScriptedLLM(js([(hits[0].chunk.chunk_id, "Banana 12 0.75")], "Banana: 12 units at 0.75."))
    res = Answerer(words, r, llm).answer("banana price")
    assert not res.refused and res.evidence[0].span.start == tables[0].row_word_ranges[2][0]


def test_prompt_size_bounded_for_max_chunks():
    big = [" ".join(f"w{i}x{j}" for j in range(180)) + "." for i in range(3)]
    words, chunks = mk_words(big)
    from pdfi.retrieval import Hit
    hits = [Hit(c, i, 1.0, 1.0, 1.0) for i, c in enumerate(chunks)]
    content = build_messages("question?", hits, words)[1]["content"]
    assert len(content) < 7000


# ---------------- Ollama chat client (mocked transport) ----------------
def llm_with(handler):
    return OllamaLLM(Settings(llm_model="m", llm_num_ctx=2048, llm_max_tokens=99),
                     httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)))


def ndjson(*pieces, done=True):
    lines = [json.dumps({"message": {"content": p}, "done": False}) for p in pieces]
    if done:
        lines.append(json.dumps({"message": {"content": ""}, "done": True}))
    return ("\n".join(lines) + "\n").encode()


def test_llm_request_and_streaming():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content), path=req.url.path)
        return httpx.Response(200, content=ndjson('{"evi', 'dence', '": []}'))
    out = list(llm_with(handler).stream([{"role": "user", "content": "hi"}]))
    assert out == ['{"evi', "dence", '": []}']
    assert seen["path"] == "/api/chat" and seen["stream"] is True and seen["model"] == "m"
    assert seen["format"] == ANSWER_SCHEMA and list(ANSWER_SCHEMA["properties"]) == ["evidence", "answer"]
    assert seen["options"] == {"temperature": 0, "num_ctx": 2048, "num_predict": 99}


@pytest.mark.parametrize("handler,exc", [
    (lambda r: httpx.Response(404, json={"error": "model not found"}), ModelMissingError),
    (lambda r: httpx.Response(500, text="x"), PdfiError),
    (lambda r: httpx.Response(200, content=b'{"error": "boom"}\n'), PdfiError),
])
def test_llm_errors(handler, exc):
    with pytest.raises(exc):
        list(llm_with(handler).stream([]))


def test_llm_connection_error_is_friendly():
    def down(req): raise httpx.ConnectError("refused")
    with pytest.raises(OllamaUnavailableError, match="isn't running"):
        list(llm_with(down).stream([]))


# ---------------- answer must be supported by its quote ----------------
def test_real_but_irrelevant_quote_with_not_in_context_answer_is_refused(env):
    out = js([("c00001", "refund policy allows returns within 14 days")],
             "The premium plan cost per month is not specified in the given context.")
    _, tokens, res = run(env, out, "What does the premium plan cost per month, and what is the refund policy for returns?")
    assert res.refused and res.reason == "not_supported" and res.answer == REFUSAL
    assert tokens == []                                              # nothing was ever shown


def test_answer_unrelated_to_its_quote_is_refused_before_streaming(env):
    out = js([("c00001", "refund policy allows returns within 14 days")],
             "Berlin hosts the biggest airport in the whole region of Germany.")
    _, tokens, res = run(env, out, "Where is the head office and what is the refund policy for returns?")
    assert res.reason == "not_supported" and tokens == []


def test_late_unsupported_tail_replaces_the_answer(env):
    out = js([("c00000", "The invoice total is 1,234 dollars")],
             "The invoice total is 1,234 dollars and also zebras migrate across savannah grasslands annually.")
    _, tokens, res = run(env, out)
    assert res.refused and res.reason == "not_supported" and res.answer == REFUSAL
    assert tokens                                                    # prefix was fine and shown; UI must replace it


def test_legit_negative_answers_and_short_yes_pass(env):
    out = js([("c00003", "Support is available by phone every weekday morning")], "Support is available by phone on weekdays.")
    assert not run(env, out, "Is support available by phone?")[2].refused
    out = js([("c00000", "The invoice total is 1,234 dollars")], "Yes.")
    assert not run(env, out, "Is the invoice total 1,234?")[2].refused


def test_answer_support_and_problem_units():
    from pdfi.models import WordRange
    from pdfi.qa import ValidatedEvidence, answer_problem, answer_support
    ev = [ValidatedEvidence("c1", WordRange(0, 8), "Returns are allowed within 14 days of purchase", "exact", 1.0)]
    assert answer_support("Returns are allowed within 14 days.", ev) == 1.0
    assert answer_support("According to the document, returns are allowed.", ev) == 1.0   # filler ignored
    assert answer_support("Bananas cost money", ev) == 0.0
    assert answer_problem("Returns within 14 days.", ev) is None
    assert answer_problem("Returns within 30 days.", ev) == "number_mismatch"
    assert answer_problem("The document does not contain that information.", ev) == "not_supported"
    assert answer_problem("Support is not available on weekends.", ev) == "not_supported"   # unrelated terms
