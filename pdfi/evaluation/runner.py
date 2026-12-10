"""Run a dataset against an open document's retriever (and optionally its answerer)."""
from __future__ import annotations
import time
from typing import Callable, Sequence

from pdfi.indexing import chunk_text

from .dataset import EvalCase
from .metrics import CaseResult, aggregate, norm, score_retrieval


def run_evaluation(cases: Sequence[EvalCase], retriever, words, answerer=None,
                   progress: Callable[[int, int], None] | None = None) -> tuple[list[CaseResult], dict]:
    """Retrieval metrics always; answer/abstention metrics when an `answerer` is given.
    Only 'match' hits are scored (neighbour passages are context, not ranked results)."""
    results: list[CaseResult] = []
    k = None
    for n, c in enumerate(cases, 1):
        t0 = time.perf_counter()
        r = retriever.retrieve(c.question)
        ms = (time.perf_counter() - t0) * 1000
        matches = [h for h in r.hits if h.role == "match"]
        k = max(k or 0, len(matches))
        texts = [chunk_text(words, h.chunk) for h in matches]
        hit, rr, prec, rec = score_retrieval(c.gold, texts) if c.answerable else (False, 0.0, 0.0, 0.0)
        res = CaseResult(c.id, c.question, c.answerable, len(matches), hit, rr, prec, rec, round(ms, 1))
        if answerer is not None:
            t1 = time.perf_counter()
            qa = answerer.answer(c.question)
            res.answer_ms = round((time.perf_counter() - t1) * 1000, 1)
            res.refused, res.reason = qa.refused, qa.reason
            if c.answerable:
                ans = norm(qa.answer)
                res.answer_ok = (not qa.refused) and all(norm(x) in ans for x in c.answer_contains)
            else:
                res.answer_ok = qa.refused
        results.append(res)
        if progress:
            progress(n, len(cases))
    return results, aggregate(results, k)
