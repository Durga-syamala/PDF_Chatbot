"""Cheap keyword-overlap reranker (no model). Numbers count double: a question about
"1.50" must prefer the chunk that actually contains 1.50."""
from __future__ import annotations
from typing import Collection

from .tokenize import is_number, query_terms, tokenize

NUMBER_WEIGHT = 2.0
OVERLAP_WEIGHT = 0.5      # final = 0.5 * overlap + 0.5 * (rrf / best rrf)


def overlap_score(query: str, chunk_tokens: Collection[str]) -> float:
    """Weighted fraction of distinct query terms present in the chunk, in [0, 1]."""
    terms = set(query_terms(query))
    if not terms:
        return 0.0
    have = set(chunk_tokens)
    total = hit = 0.0
    for t in terms:
        w = NUMBER_WEIGHT if is_number(t) else 1.0
        total += w
        hit += w if t in have else 0.0
    return hit / total


def tokens_of(text: str) -> set[str]:
    return set(tokenize(text))


SYNONYM_CREDIT = 0.8      # a synonym of a query term counts 80 % of an exact match


def synonym_overlap_score(query: str, chunk_tokens: Collection[str]) -> float:
    """Like overlap_score, but a query term also counts (at reduced weight) when the chunk holds a
    curated synonym of it. Never exceeds the exact-match score of a chunk that has every term."""
    from .query import equivalent_terms
    terms = set(query_terms(query))
    if not terms:
        return 0.0
    have = set(chunk_tokens)
    total = hit = 0.0
    for t in terms:
        w = NUMBER_WEIGHT if is_number(t) else 1.0
        total += w
        if t in have:
            hit += w
        elif not is_number(t) and equivalent_terms(t) & have:
            hit += w * SYNONYM_CREDIT
    return hit / total


def has_phrase(query_seq: list[str], chunk_seq: list[str]) -> bool:
    """True if two consecutive content terms of the query also appear consecutively in the chunk."""
    if len(query_seq) < 2:
        return False
    pairs = {(a, b) for a, b in zip(query_seq, query_seq[1:])}
    return any((a, b) in pairs for a, b in zip(chunk_seq, chunk_seq[1:]))
