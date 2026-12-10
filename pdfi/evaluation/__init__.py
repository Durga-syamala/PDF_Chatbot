"""Offline RAG evaluation: labelled datasets, retrieval/answer metrics, latency and abstention reports.
No LLM judge and no network: relevance is decided by verbatim gold snippets."""
from .dataset import EvalCase, load_dataset, save_dataset
from .metrics import CaseResult, aggregate, score_retrieval
from .report import to_markdown, save_report
from .runner import run_evaluation

__all__ = ["EvalCase", "load_dataset", "save_dataset", "CaseResult", "aggregate", "score_retrieval",
           "to_markdown", "save_report", "run_evaluation"]
