"""BM25 over chunk retrieval texts (rank_bm25 BM25Plus, delta=0: idf stays positive on tiny corpora, absent terms score 0)."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Plus

from .tokenize import query_terms, tokenize

BM25_FILE = "bm25.json"
VERSION = 1


def corpus_hash(texts: Sequence[str]) -> str:
    h = hashlib.sha256(f"bm25-v{VERSION}".encode())
    for t in texts:
        h.update(b"\x00")
        h.update(t.encode("utf-8"))
    return h.hexdigest()


class BM25Index:
    def __init__(self, tokens: list[list[str]], digest: str):
        self.tokens, self.digest = tokens, digest
        self._bm25 = BM25Plus(tokens, delta=0) if tokens else None   # delta=0: absent terms add nothing

    @classmethod
    def build(cls, texts: Sequence[str]) -> "BM25Index":
        return cls([tokenize(t) for t in texts], corpus_hash(texts))

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Top-k (chunk position, score) with score > 0, best first (ties: lower position)."""
        terms = query_terms(query)
        if self._bm25 is None or not terms or k <= 0:
            return []
        scores = np.asarray(self._bm25.get_scores(terms))
        order = sorted((i for i in range(len(scores)) if scores[i] > 0), key=lambda i: (-scores[i], i))
        return [(i, float(scores[i])) for i in order[:k]]

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": VERSION, "hash": self.digest, "tokens": self.tokens}),
                       encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path, texts: Sequence[str]) -> "BM25Index | None":
        """The saved index if it matches these texts, else None (rebuild)."""
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if d["version"] != VERSION or d["hash"] != corpus_hash(texts) or len(d["tokens"]) != len(texts):
                return None
            return cls(d["tokens"], d["hash"])
        except (OSError, ValueError, KeyError):
            return None
