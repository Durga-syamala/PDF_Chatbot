"""Hybrid retrieval: BM25 top-k + FAISS top-k -> RRF -> keyword-overlap rerank -> top N chunks."""
from __future__ import annotations
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from pdfi.config import Settings, get_settings
from pdfi.indexing import (Embedder, VectorIndex, build_or_load_index, retrieval_text)
from pdfi.models import Chunk, ProgressEvent, Word

from .bm25_index import BM25_FILE, BM25Index
from .fusion import rrf
from .query import QueryPlan, analyze_query, detect_intent, intent_bonus
from .rerank import OVERLAP_WEIGHT, has_phrase, overlap_score, synonym_overlap_score, tokens_of
from .tokenize import query_terms, tokenize


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    index: int                      # position in the chunk list
    score: float                    # final rerank score
    rrf: float
    overlap: float
    bm25_rank: int | None = None    # 1-based rank in each retriever, None if absent
    dense_rank: int | None = None
    bm25_score: float = 0.0
    dense_score: float = 0.0
    role: str = "match"             # "match" | "neighbor" (adjacent passage added for context)


@dataclass(frozen=True)
class Retrieval:
    hits: list[Hit]                 # passages for the LLM: matches, each followed by its neighbours
    candidates: list[Hit]           # every reranked candidate (reused when a fallback combines results)
    plan: QueryPlan


# rerank blend for retrieve(): keyword/synonym overlap, fused rank, semantic similarity
W_OVERLAP, W_RRF, W_SEMANTIC, PHRASE_BONUS = 0.50, 0.25, 0.20, 0.06
EXTRA_MIN_RATIO = 0.55              # an extra passage must score >= 55 % of the best one ...
EXTRA_MIN_DENSE = 0.60              # ... and share a term with the question or be semantically close
DUP_OVERLAP = 0.5                   # drop a chunk if >50 % of its words are already selected


def _overlap_fraction(a, b) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start)
    return max(0, inter) / min(len(a), len(b))


class HybridRetriever:
    def __init__(self, chunks: Sequence[Chunk], texts: Sequence[str], bm25: BM25Index,
                 index: VectorIndex, embedder: Embedder, s: Settings | None = None,
                 logger: logging.Logger | None = None):
        self.chunks, self.texts, self.bm25, self.index, self.embedder = chunks, texts, bm25, index, embedder
        self.s = s or get_settings()
        self.log = logger
        self._tokens = [tokens_of(t) for t in texts]
        self._seq = [tokenize(t) for t in texts]

    def search(self, query: str, top_n: int | None = None) -> list[Hit]:
        s, top_n = self.s, top_n or self.s.context_chunks
        if not query.strip() or not self.chunks:
            return []
        lexical = self.bm25.search(query, s.top_k)
        dense = self.index.search(self.embedder.embed_query(query), s.top_k)
        bm_rank = {i: r for r, (i, _) in enumerate(lexical, 1)}
        de_rank = {i: r for r, (i, _) in enumerate(dense, 1)}
        bm_score, de_score = dict(lexical), dict(dense)
        fused = rrf([[i for i, _ in lexical], [i for i, _ in dense]], s.rrf_k)
        if not fused:
            return []
        best = max(fused.values())
        hits = []
        for i, f in fused.items():
            ov = overlap_score(query, self._tokens[i])
            hits.append(Hit(self.chunks[i], i, OVERLAP_WEIGHT * ov + (1 - OVERLAP_WEIGHT) * f / best,
                            f, ov, bm_rank.get(i), de_rank.get(i), bm_score.get(i, 0.0), de_score.get(i, 0.0)))
        hits.sort(key=lambda h: (-h.score, -h.rrf, h.index))
        top = hits[:top_n]
        if self.log:
            self.log.info("retrieve q=%r candidates=%d -> %s", query, len(hits),
                          [(h.chunk.chunk_id, round(h.score, 3), h.bm25_rank, h.dense_rank) for h in top])
        return top

    # ------------------------------------------------------------------ question-aware retrieval
    def retrieve(self, question: str, deep: bool = False, previous: Sequence[Hit] = ()) -> Retrieval:
        """Hybrid retrieval for answering: the question plus its controlled expansions are each run
        through BM25 and FAISS (top_k candidates each, 2x when `deep`), fused with weighted RRF,
        reranked (keyword + synonym overlap, semantic similarity, phrase and intent signals),
        de-duplicated, and completed with neighbouring passages. `previous` candidates from an
        earlier attempt are combined into the pool (fallback)."""
        s, q = self.s, question.strip()
        if not q or not self.chunks:
            return Retrieval([], [], analyze_query(q))
        plan = analyze_query(q, deep) if s.query_expansion else \
            QueryPlan(q, q, q, detect_intent(q))
        pool = s.top_k * (2 if deep else 1)
        rankings, weights = [], []
        bm_rank, de_rank, bm_score, de_score = {}, {}, {}, {}
        for text, w in plan.variants():
            lexical = self.bm25.search(text, pool)
            dense = self.index.search(self.embedder.embed_query(text), pool)
            for ranking, rank_of, score_of in ((lexical, bm_rank, bm_score), (dense, de_rank, de_score)):
                rankings.append([i for i, _ in ranking])
                weights.append(w)
                for r, (i, sc) in enumerate(ranking, 1):
                    rank_of[i] = min(rank_of.get(i, r), r)
                    score_of[i] = max(score_of.get(i, sc), sc)
        fused = rrf(rankings, s.rrf_k, weights)
        for h in previous:                                   # combine with the earlier attempt
            fused[h.index] = max(fused.get(h.index, 0.0), h.rrf)
            bm_rank.setdefault(h.index, h.bm25_rank)
            de_rank.setdefault(h.index, h.dense_rank)
            bm_score[h.index] = max(bm_score.get(h.index, 0.0), h.bm25_score)
            de_score[h.index] = max(de_score.get(h.index, 0.0), h.dense_score)
        if not fused:
            return Retrieval([], [], plan)
        best = max(fused.values())
        lo_dense, hi_dense = min(de_score.values(), default=0.0), max(de_score.values(), default=0.0)
        qseq = [t for t in query_terms(plan.keywords)]
        cands = []
        for i, f in fused.items():
            ov = max(overlap_score(q, self._tokens[i]), synonym_overlap_score(q, self._tokens[i]),
                     0.9 * synonym_overlap_score(plan.keywords, self._tokens[i]))
            # min-max over the pool: if dense scores are all alike they say nothing, so they add nothing
            sem = (de_score[i] - lo_dense) / (hi_dense - lo_dense) if i in de_score and hi_dense - lo_dense > 1e-6 else 0.0
            score = (W_OVERLAP * ov + W_RRF * f / best + W_SEMANTIC * sem
                     + intent_bonus(plan.intent, self.texts[i])
                     + (PHRASE_BONUS if has_phrase(qseq, self._seq[i]) else 0.0))
            cands.append(Hit(self.chunks[i], i, score, f, ov, bm_rank.get(i), de_rank.get(i),
                             bm_score.get(i, 0.0), de_score.get(i, 0.0)))
        cands.sort(key=lambda h: (-h.score, -h.rrf, h.index))
        hits = self._assemble(cands)
        if self.log:
            self.log.info("retrieve+ q=%r deep=%s intent=%s added=%s candidates=%d -> %s", q, deep,
                          plan.intent, list(plan.added), len(cands),
                          [(h.chunk.chunk_id, round(h.score, 3), h.role) for h in hits])
        return Retrieval(hits, cands, plan)

    def _assemble(self, cands: list[Hit]) -> list[Hit]:
        """Pick distinct, relevant passages (context_chunks guaranteed, extras only if relevant,
        up to answer_chunks) and add the neighbours of the best ones."""
        s = self.s
        slots = min(2, s.answer_chunks // 4)                 # room kept for neighbouring passages
        limit = max(s.context_chunks, s.answer_chunks - slots)
        chosen: list[Hit] = []

        def duplicate(c: Chunk) -> bool:
            return any(_overlap_fraction(c.range, h.chunk.range) > DUP_OVERLAP for h in chosen)

        top = cands[0].score
        for h in cands:
            if len(chosen) >= limit:
                break
            if duplicate(h.chunk):
                continue
            if len(chosen) < s.context_chunks:
                chosen.append(h)
            elif h.score >= EXTRA_MIN_RATIO * top and (h.overlap > 0 or h.dense_score >= EXTRA_MIN_DENSE):
                chosen.append(h)

        out: list[Hit] = []
        added = 0
        for rank, h in enumerate(chosen):
            out.append(h)
            if rank >= 2 or h.chunk.kind != "text":
                continue
            for j in (h.index - 1, h.index + 1):
                if added >= slots or not 0 <= j < len(self.chunks):
                    continue
                c = self.chunks[j]
                if c.kind != "text" or abs(c.page_start - h.chunk.page_start) > 1:
                    continue
                if any(x.index == j for x in chosen + out) or duplicate(c) \
                        or any(_overlap_fraction(c.range, x.chunk.range) > DUP_OVERLAP for x in out):
                    continue
                out.append(Hit(c, j, h.score * 0.5, 0.0, 0.0, role="neighbor"))
                added += 1
        return out


def build_retriever(words: Sequence[Word], chunks: Sequence[Chunk], doc_dir: Path, embedder: Embedder,
                    s: Settings | None = None,
                    progress: Callable[[ProgressEvent], None] | None = None,
                    logger: logging.Logger | None = None) -> HybridRetriever:
    """Load or build everything retrieval needs for a document (embeddings, FAISS, BM25)."""
    s = s or get_settings()
    texts = [retrieval_text(words, c) for c in chunks]
    _, index = build_or_load_index(words, chunks, doc_dir, embedder, s, progress)
    bm25 = BM25Index.load(doc_dir / BM25_FILE, texts) if chunks else None
    if bm25 is None:
        bm25 = BM25Index.build(texts)
        if chunks:
            bm25.save(doc_dir / BM25_FILE)
    return HybridRetriever(chunks, texts, bm25, index, embedder, s, logger)
