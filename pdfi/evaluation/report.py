"""Benchmark report as JSON (machine) and Markdown (human)."""
from __future__ import annotations
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from .metrics import CaseResult

_FMT = {"hit_rate": "Hit rate", "mrr": "MRR", "context_precision": "Context precision",
        "context_recall": "Context recall", "abstention_rate": "Abstention rate",
        "false_refusal_rate": "False-refusal rate (answerable, refused)",
        "correct_abstention_rate": "Correct abstention (unanswerable, refused)",
        "unsupported_answer_rate": "Unsupported answers (unanswerable, answered)",
        "answer_accuracy": "Answer accuracy"}
_MS = {"retrieval_ms_mean": "Retrieval mean", "retrieval_ms_p50": "Retrieval p50",
       "retrieval_ms_p95": "Retrieval p95", "answer_ms_mean": "Answer mean", "answer_ms_p95": "Answer p95"}


def to_markdown(summary: dict, results: Sequence[CaseResult], title: str = "RAG evaluation") -> str:
    lines = [f"# {title}", "",
             f"{summary['cases']} cases ({summary['answerable']} answerable, {summary['unanswerable']} unanswerable)", "",
             "| Metric | Value |", "|---|---|"]
    for key, label in _FMT.items():
        if summary.get(key) is not None:
            lines.append(f"| {label} | {summary[key]:.1%} |")
    for key, label in _MS.items():
        if key in summary:
            lines.append(f"| {label} | {summary[key]:.0f} ms |")
    lines += ["", "## Cases", "", "| id | answerable | hit | rr | prec | recall | refused | ms |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.id} | {r.answerable} | {r.hit} | {r.rr:.2f} | {r.precision:.2f} | {r.recall:.2f} | "
                     f"{'-' if r.refused is None else r.refused} | {r.retrieval_ms:.0f} |")
    return "\n".join(lines) + "\n"


def save_report(dir_: Path, summary: dict, results: Sequence[CaseResult], name: str = "eval") -> Path:
    """Write <name>-<timestamp>.json and .md into dir_; return the JSON path."""
    dir_ = Path(dir_)
    dir_.mkdir(parents=True, exist_ok=True)
    
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000_000:09d}"
    jp = dir_ / f"{name}-{stamp}.json"
    jp.write_text(json.dumps({"summary": summary, "results": [asdict(r) for r in results]},
                             ensure_ascii=False, indent=1), encoding="utf-8")
    jp.with_suffix(".md").write_text(to_markdown(summary, results), encoding="utf-8")
    return jp
