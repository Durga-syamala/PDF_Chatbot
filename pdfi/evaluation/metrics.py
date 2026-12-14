"""Retrieval and answer metrics. Relevance = the retrieved chunk text contains a gold snippet
(compared on lower-cased alphanumeric words, so spacing/punctuation never matter)."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from statistics import mean, median
from typing import Sequence

_W = re.compile(r"\w+")


def norm(text: str) -> str:
    return " ".join(_W.findall(text.lower()))


@dataclass
class CaseResult:
    id: str
    question: str
    answerable: bool
    retrieved: int = 0
    hit: bool = False                 # any relevant chunk retrieved
    rr: float = 0.0                   # reciprocal rank of the first relevant chunk
    precision: float = 0.0            # relevant retrieved / retrieved
    recall: float = 0.0               # gold snippets found in retrieved / gold snippets
    retrieval_ms: float = 0.0
    answer_ms: float | None = None
    refused: bool | None = None       # None = answer stage not run
    answer_ok: bool | None = None     # answerable: answered and contains expected terms; else: refused
    reason: str = ""


def score_retrieval(gold: Sequence[str], texts: Sequence[str]) -> tuple[bool, float, float, float]:
    """(hit, reciprocal rank, precision, recall) for ranked retrieved texts."""
    g = [norm(x) for x in gold if norm(x)]
    t = [norm(x) for x in texts]
    rel = [any(x in tx for x in g) for tx in t]
    rank = next((i for i, r in enumerate(rel, 1) if r), 0)
    found = sum(any(x in tx for tx in t) for x in g)
    return (bool(rank), 1.0 / rank if rank else 0.0,
            sum(rel) / len(t) if t else 0.0, found / len(g) if g else 0.0)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def aggregate(results: Sequence[CaseResult], k: int | None = None) -> dict:
    ans = [r for r in results if r.answerable]
    una = [r for r in results if not r.answerable]
    ran = [r for r in results if r.refused is not None]
    ret_ms = [r.retrieval_ms for r in results]
    ans_ms = [r.answer_ms for r in results if r.answer_ms is not None]
    out = {
        "cases": len(results), "answerable": len(ans), "unanswerable": len(una), "k": k,
        "hit_rate": mean(r.hit for r in ans) if ans else None,
        "mrr": mean(r.rr for r in ans) if ans else None,
        "context_precision": mean(r.precision for r in ans) if ans else None,
        "context_recall": mean(r.recall for r in ans) if ans else None,
        "retrieval_ms_mean": mean(ret_ms) if ret_ms else 0.0,
        "retrieval_ms_p50": median(ret_ms) if ret_ms else 0.0,
        "retrieval_ms_p95": _pct(ret_ms, 0.95),
    }
    if ran:
        ra = [r for r in ran if r.answerable]
        ru = [r for r in ran if not r.answerable]
        out.update({
            "abstention_rate": mean(bool(r.refused) for r in ran),
            "false_refusal_rate": mean(bool(r.refused) for r in ra) if ra else None,     # answerable but refused
            "correct_abstention_rate": mean(bool(r.refused) for r in ru) if ru else None,  # unanswerable and refused
            "unsupported_answer_rate": mean(not r.refused for r in ru) if ru else None,   # unanswerable but answered
            "answer_accuracy": mean(bool(r.answer_ok) for r in ran),
            "answer_ms_mean": mean(ans_ms) if ans_ms else 0.0,
            "answer_ms_p95": _pct(ans_ms, 0.95),
        })
    return out


def check_thresholds(summary: dict, minimums: dict[str, float]) -> list[str]:
    """Return one message per metric that is missing or below its minimum (empty list = pass)."""
    failures = []
    for name, floor in minimums.items():
        v = summary.get(name)
        if v is None:
            failures.append(f"{name}: not measured")
        elif v < floor:
            failures.append(f"{name}: {v:.3f} < {floor:.3f}")
    return failures
