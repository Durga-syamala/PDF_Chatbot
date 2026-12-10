"""Query/document tokenizer shared by BM25 and the keyword-overlap reranker."""
from __future__ import annotations
import re

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W_]+", re.UNICODE)
STOPWORDS = frozenset("""a an and are as at be been but by can could did do does for from had has have how i if in
into is it its me my of on or our so than that the their them then there these they this to us was we were what when
where which who whom why will with would you your about tell please give show""".split())


def stem(tok: str) -> str:
    """Tiny plural stripper (prices -> price, policies -> policy). Numbers untouched."""
    if tok[0].isdigit() or len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower())]


def query_terms(text: str) -> list[str]:
    """Tokens of a query without stopwords (falls back to all tokens if nothing is left)."""
    toks = tokenize(text)
    kept = [t for t in toks if t not in STOPWORDS]
    return kept or toks


def is_number(tok: str) -> bool:
    return tok[0].isdigit()
