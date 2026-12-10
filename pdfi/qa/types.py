"""QA result types."""
from __future__ import annotations
from dataclasses import dataclass, field

from pdfi.models import WordRange

REFUSAL = "The document does not contain sufficient supporting information."


@dataclass(frozen=True)
class ValidatedEvidence:
    """A quote proven to exist in a retrieved chunk, as a span of global word indices."""
    chunk_id: str
    span: WordRange          # exact words of the quote inside the chunk
    text: str                # verbatim words of the span (NOT the LLM's string)
    method: str              # "exact" | "fuzzy"
    score: float             # 1.0 for exact; token match ratio for fuzzy


@dataclass(frozen=True)
class Token:
    """A piece of the validated answer, streamed to the UI."""
    text: str


@dataclass(frozen=True)
class Reset:
    """A first attempt was refused after text was already shown and a retry follows: drop that text."""


@dataclass
class QAResult:
    question: str
    answer: str                                  # REFUSAL when refused
    refused: bool
    reason: str                                  # ok | no_hits | bad_json | no_valid_quote | not_relevant | not_supported | number_mismatch | empty_answer
    evidence: list[ValidatedEvidence] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)      # chunk ids sent to the LLM
    raw: str = ""                                # raw model output, for debugging


@dataclass(frozen=True)
class Final:
    result: QAResult
