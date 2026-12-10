"""Evidence validation. The LLM's quote is only ever *checked*; the span returned is
computed from the document's own words, so citations never come from LLM claims.

1. normalized exact match of the quote's tokens inside the claimed chunk;
2. otherwise a strict fuzzy match (long quotes only, >= 92 % of tokens, tight span).
"""
from __future__ import annotations
import math
import re
from difflib import SequenceMatcher
from typing import Callable, Sequence

from pdfi.models import Chunk, Word, WordRange
from pdfi.retrieval.query import FRAME, equivalent_terms
from pdfi.retrieval.tokenize import STOPWORDS, tokenize

from .normalize import norm_token, norm_tokens, number_words_in, numbers_in
from .types import ValidatedEvidence

MIN_QUOTE_TOKENS = 3
FUZZY_MIN_TOKENS = 5
FUZZY_THRESHOLD = 0.92
FUZZY_SPAN_SLACK = 1.15


def _chunk_tokens(words: Sequence[Word], chunk: Chunk) -> tuple[list[str], list[int]]:
    toks, idx = [], []
    for i in range(chunk.range.start, chunk.range.end):
        t = norm_token(words[i].text)
        if t:
            toks.append(t)
            idx.append(i)
    return toks, idx


def _find_exact(q: list[str], c: list[str]) -> int:
    n = len(q)
    for s in range(len(c) - n + 1):
        if c[s:s + n] == q:
            return s
    return -1


def _find_fuzzy(q: list[str], c: list[str]) -> tuple[int, int, float] | None:
    sm = SequenceMatcher(None, q, c, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size]
    if not blocks:
        return None
    matched = sum(b.size for b in blocks)
    ratio = matched / len(q)
    first, last = blocks[0].b, blocks[-1].b + blocks[-1].size
    if ratio < FUZZY_THRESHOLD or (last - first) > math.ceil(len(q) * FUZZY_SPAN_SLACK) + 1:
        return None
    return first, last, ratio


def validate_quote(quote: str, chunk: Chunk, words: Sequence[Word]) -> ValidatedEvidence | None:
    """Evidence for `quote` inside `chunk`, or None if it is not really there."""
    q = norm_tokens(quote)
    c, idx = _chunk_tokens(words, chunk)
    if not q or not c:
        return None
    if len(q) < MIN_QUOTE_TOKENS and q != c:          # too short to be evidence, unless it IS the chunk
        return None
    s = _find_exact(q, c)
    method, score = "exact", 1.0
    if s >= 0:
        e = s + len(q)
    else:
        if len(q) < FUZZY_MIN_TOKENS:
            return None
        hit = _find_fuzzy(q, c)
        if hit is None:
            return None
        s, e, score = hit
        method = "fuzzy"
    span = WordRange(idx[s], idx[e - 1] + 1)
    text = " ".join(w.text for w in words[span.start:span.end])
    return ValidatedEvidence(chunk.chunk_id, span, text, method, round(score, 3))


def _supported_numbers(evidence: Sequence[ValidatedEvidence]) -> set[str]:
    out: set[str] = set()
    for ev in evidence:
        out |= numbers_in(ev.text) | number_words_in(ev.text)
    return out


def unsupported_numbers(answer: str, evidence: Sequence[ValidatedEvidence]) -> set[str]:
    """Digit numbers that appear in the answer but in none of the validated evidence."""
    return numbers_in(answer) - _supported_numbers(evidence)


def unsupported_number_words(answer: str, evidence: Sequence[ValidatedEvidence]) -> set[str]:
    """Spelled-out numbers above one ("thirty", "twenty-five") the evidence does not contain,
    as digits or words. Used by answer_problem so a model cannot slip a new number in as a word."""
    return (number_words_in(answer) - {"0", "1"}) - _supported_numbers(evidence)


# ---- is the answer actually supported by the quotes? ----
SUPPORT_MIN = 0.5            # lexical support that passes on its own
SUPPORT_FLOOR = 0.2          # below this, no amount of semantic similarity can rescue an answer
SEMANTIC_MIN = 0.72          # embedding similarity (answer vs. quotes) that rescues a paraphrase
_FILLER = frozenset("document context text passage chunk according state stated states mention mentioned "
                    "mentions say says said given provided yes no also however based therefore thus "
                    "up down over under per just very too only such both".split())
_META_NEGATION = re.compile(
    r"\b(not|no|n't|cannot|unable|nothing|without)\b.{0,60}\b(context|document|text|passage|chunks?|provided|given)\b"
    r"|\b(context|document|text|passage)\b.{0,40}\b(does not|doesn't|do not|did not|not)\b"
    r"|\b(insufficient|no relevant|no information|not specified|not mentioned|not stated|not provided)\b",
    re.IGNORECASE)
_PROPER = re.compile(r"\b[A-Z][A-Za-z]{2,}\b")
_SENT_START = re.compile(r"(?:^|[.!?:]\s+|\n)$")


def _loose_in(term: str, have: set[str]) -> bool:
    """term (already stemmed) is in `have`, shares a long stem with a word in it (return/returned),
    or is a curated synonym of one."""
    if term in have:
        return True
    if not term[0].isdigit():
        n = len(term)
        if n >= 4 and any(len(h) >= 4 and h[:min(n, len(h), max(4, min(n, len(h)) - 2))] ==
                          term[:min(n, len(h), max(4, min(n, len(h)) - 2))] for h in have):
            return True
        if equivalent_terms(term) & have:
            return True
    return False


def _terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and t not in _FILLER}


def answer_support(answer: str, evidence: Sequence[ValidatedEvidence], question: str = "") -> float:
    """Fraction of the answer's content terms found (exactly, by stem or by curated synonym) in the
    validated quotes. Terms the question itself used are neutral: restating the question is not a claim.
    1.0 if nothing is left to check."""
    terms = _terms(answer) - _terms(question)
    if not terms:
        return 1.0
    have = {t for ev in evidence for t in tokenize(ev.text)}
    return sum(_loose_in(t, have) for t in terms) / len(terms)


def unsupported_names(answer: str, evidence: Sequence[ValidatedEvidence], question: str = "") -> list[str]:
    """Capitalised words in the middle of a sentence (names, places, products) that are in neither
    the quotes nor the question: a paraphrase may reword, but must not introduce new names."""
    have = {t for ev in evidence for t in tokenize(ev.text)} | set(tokenize(question))
    out = []
    for m in _PROPER.finditer(answer):
        if _SENT_START.search(answer[:m.start()]):
            continue
        t = tokenize(m.group())
        if t and not _loose_in(t[0], have):
            out.append(m.group())
    return out


_CLAUSE = re.compile(r"(?<=[.!?;])\s+|\n+|,\s+(?=[a-z])")


def answer_clauses(answer: str) -> list[str]:
    """Sentences and comma/semicolon clauses (not the comma inside 1,234): each is a separate claim."""
    return [c.strip() for c in _CLAUSE.split(answer) if c.strip()]


def answer_problem(answer: str, evidence: Sequence[ValidatedEvidence], question: str = "",
                   semantic: Callable[[str], float] | None = None, partial: bool = False) -> str | None:
    """Reason code if the answer must be refused, else None.

    number_mismatch: a number in the answer is in no quote.
    not_supported:   the answer is a "not in the context" statement, introduces a name the quotes do
                     not contain, or its terms are not in the quotes. A paraphrase whose wording
                     differs is accepted only if >= SUPPORT_FLOOR of its terms match the quotes AND
                     `semantic(clause)` (similarity to the quotes) is >= SEMANTIC_MIN. This is judged per clause, so an
                     unsupported extra sentence cannot hide behind a supported one.
    """
    if unsupported_numbers(answer, evidence) or unsupported_number_words(answer, evidence):
        return "number_mismatch"
    if _META_NEGATION.search(answer) or unsupported_names(answer, evidence, question):
        return "not_supported"
    clauses = answer_clauses(answer)
    if partial and len(clauses) > 1:              # mid-stream: a later clause may still be cut off
        clauses = clauses[:-1]
    for clause in clauses:                        # every claim must be supported, not just the answer overall
        support = answer_support(clause, evidence, question)
        if support >= SUPPORT_MIN:
            continue
        if semantic is not None and support >= SUPPORT_FLOOR and semantic(clause) >= SEMANTIC_MIN:
            continue
        return "not_supported"
    return None


# ---- do the quotes actually speak to the question? ----
COVERAGE_MIN = 0.3           # share of the question's content terms found in the quotes: relevant on its own
RELEVANCE_SEMANTIC_MIN = 0.62   # otherwise: some overlap AND the question is semantically close to a quote
_Q_ENTITY = re.compile(r"\b[A-Z][a-z]{2,}\b")


def question_gap(question: str, evidence: Sequence[ValidatedEvidence],
                 semantic: Callable[[str], float] | None = None) -> str | None:
    """"not_relevant" if the validated quotes do not address the question, else None.

    A verbatim quote proves the quote exists, not that it answers *this* question; without this gate a
    model can pair a real quote with an answer drawn from its own knowledge (asked for the capital of
    Australia, quote a sentence about a company's headquarters, answer from memory).
    * a named entity in the question (mid-sentence capitalised word) must appear in the quotes;
    * the quotes must contain at least COVERAGE_MIN of the question's content terms (stems/synonyms
      count), or some of them plus a high semantic similarity to the question (paraphrased questions).
    """
    q = question.strip()
    if not q or not evidence:
        return None
    have = {t for ev in evidence for t in tokenize(ev.text)}
    for m in _Q_ENTITY.finditer(q):
        if m.start() > 0 and not _SENT_START.search(q[:m.start()]):
            t = tokenize(m.group())
            if t and not _loose_in(t[0], have):
                return "not_relevant"
    terms = {t for t in tokenize(q) if t not in STOPWORDS and t not in FRAME and t not in _FILLER}
    if not terms:
        return None
    coverage = sum(_loose_in(t, have) for t in terms) / len(terms)
    if coverage >= COVERAGE_MIN:
        return None
    if coverage > 0 and semantic is not None and semantic(q) >= RELEVANCE_SEMANTIC_MIN:
        return None
    return "not_relevant"
