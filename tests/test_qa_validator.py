import pytest
from pdfi.extraction import extract_document, load_words, load_tables, WORDS_FILE, TABLES_FILE
from pdfi.indexing import build_chunks
from pdfi.qa import validate_quote, unsupported_numbers, ValidatedEvidence
from pdfi.qa.normalize import norm_token, norm_tokens, numbers_in
from pdfi.qa.answerer import normalize_chunk_id
from pdfi.models import WordRange
from tests.fakes import mk_words

LONG = ("The committee reviewed the annual budget and agreed that spending on research should increase "
        "by a modest margin while administrative costs remain frozen until the next fiscal year begins.")


def one_chunk(text):
    words, chunks = mk_words([text])
    return words, chunks[0]


def test_normalization_rules():
    assert norm_token("\u201cHello,\u201d") == "hello"
    assert norm_token("(1.50)") == "1.50"
    assert norm_tokens("Self\u2014made  MAN!") == ["self-made", "man"]
    assert norm_tokens("... , ;") == []


def test_exact_match_ignores_case_punctuation_and_quote_style():
    words, c = one_chunk('The \u201cInvoice\u201d total is 1,234 dollars, payable in thirty days.')
    ev = validate_quote('the "invoice" total is 1,234 dollars', c, words)
    assert ev and ev.method == "exact" and ev.score == 1.0
    assert ev.text == "The \u201cInvoice\u201d total is 1,234 dollars,"      # verbatim document words, not the LLM string
    assert words[ev.span.start].text == "The" and ev.span == WordRange(0, 6)


def test_span_is_exactly_the_quote():
    words, c = one_chunk("Alpha beta gamma delta epsilon zeta eta theta")
    ev = validate_quote("gamma delta epsilon", c, words)
    assert (ev.span.start, ev.span.end) == (2, 5) and ev.text == "gamma delta epsilon"


def test_quote_must_be_in_the_claimed_chunk():
    words, chunks = mk_words(["First chunk talks about apples and pears today.",
                              "Second chunk talks about cars and trucks today."])
    assert validate_quote("talks about apples and pears", chunks[0], words)
    assert validate_quote("talks about apples and pears", chunks[1], words) is None


def test_rejects_invented_or_altered_quotes():
    words, c = one_chunk("The invoice total is 1234 dollars payable within thirty days.")
    assert validate_quote("The invoice total is 9999 dollars", c, words) is None     # changed number, short
    assert validate_quote("completely unrelated sentence about cats", c, words) is None
    assert validate_quote("", c, words) is None and validate_quote("   ", c, words) is None


def test_too_short_quote_rejected_unless_it_is_the_whole_chunk():
    words, c = one_chunk("Invoice total is 1234 dollars.")
    assert validate_quote("1234", c, words) is None and validate_quote("is 1234", c, words) is None
    w2, c2 = one_chunk("Banana 12")
    assert validate_quote("banana 12", c2, w2)                  # equals the entire chunk


def test_ellipsis_joined_fragments_rejected():
    words, c = one_chunk("The committee reviewed the budget. Many other things happened. Spending will increase.")
    assert validate_quote("The committee reviewed the budget ... Spending will increase", c, words) is None


def test_fuzzy_accepts_one_wrong_token_in_a_long_quote():
    words, c = one_chunk(LONG)
    quote = LONG.replace("modest", "slight")                      # 1 token of ~29 differs
    ev = validate_quote(quote, c, words)
    assert ev and ev.method == "fuzzy" and ev.score >= 0.92
    assert ev.text.startswith("The committee") and ev.text.endswith("begins.")


def test_fuzzy_rejects_two_wrong_tokens_in_a_medium_quote_and_all_short_quotes():
    words, c = one_chunk("Spending on research should increase by a modest margin while costs remain frozen")
    assert validate_quote("Spending on research should increase by a slight margin while costs remain stable", c, words) is None
    words2, c2 = one_chunk("Spending on research should increase")
    assert validate_quote("Spending on research should decrease", c2, words2) is None   # 4/5 tokens, short


def test_table_row_quote(make_table_pdf, settings, tmp_path):
    d = tmp_path / "d"
    extract_document(make_table_pdf(), d, settings)
    words, tables = load_words(d / WORDS_FILE), load_tables(d / TABLES_FILE)
    chunks = build_chunks(words, tables)
    row = next(c for c in chunks if c.kind == "table_row" and c.row == 2)
    ev = validate_quote("Banana 12 0.75", row, words)
    assert ev and (ev.span.start, ev.span.end) == tables[0].row_word_ranges[2]
    assert validate_quote("Banana 12 0.75", next(c for c in chunks if c.row == 3), words) is None


def test_numbers_extraction():
    assert numbers_in("Total 1,234.50 USD (15%) 3rd Q3 2020-01-05 and 7.") == {"1234.50", "15", "2020", "01", "05", "7"}
    assert numbers_in("1. Apples\n2) Pears") == set()            # list markers are not facts
    assert numbers_in("no digits here") == set()


def test_unsupported_numbers():
    ev = [ValidatedEvidence("c00000", WordRange(0, 4), "total is 1,234 dollars within 14 days", "exact", 1.0)]
    assert unsupported_numbers("It is 1234 dollars due in 14 days", ev) == set()
    assert unsupported_numbers("It is 1234 dollars due in 30 days", ev) == {"30"}
    assert unsupported_numbers("No numbers", ev) == set()
    assert unsupported_numbers("Ten dollars", ev) == set()       # number words in the ANSWER are not checked (documented)
    words_ev = [ValidatedEvidence("c1", WordRange(0, 6), "open between nine and five on weekdays", "exact", 1.0)]
    assert unsupported_numbers("Open 9 to 5.", words_ev) == set()          # evidence spelled it out
    assert unsupported_numbers("Open 9 to 6.", words_ev) == {"6"}


@pytest.mark.parametrize("raw,want", [("c3", "c00003"), ("[c00003]", "c00003"), (" C00003 ", "c00003"),
                                      ("3", "c00003"), ("chunk-3", "chunk-3"), (5, "c00005")])
def test_chunk_id_normalization(raw, want):
    assert normalize_chunk_id(raw) == want
