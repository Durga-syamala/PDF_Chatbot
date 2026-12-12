
"""Generate offline-evaluation cases from an existing PDF's chunks.

Question generation uses the configured LLM. Relevance labels are not
LLM-judged: gold evidence is copied verbatim from the source chunk.
"""
from __future__ import annotations

import json
import re
from typing import Sequence

from pdfi.evaluation.dataset import EvalCase
from pdfi.indexing import chunk_text
from pdfi.models import Chunk, Word


GENERATION_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["question", "answer"],
}


SYSTEM_PROMPT = """You create evaluation questions for a PDF question-answering system.

Use ONLY the supplied passage.
Create exactly one clear question whose answer is explicitly supported
by the passage.
The answer must be concise and factual.
Do not use outside knowledge.
Avoid vague questions and questions that require missing context.
Return valid JSON with exactly these fields:
{"question": "...", "answer": "..."}
"""


def _normalize(text: str) -> str:
    """Normalize text for duplicate detection and evidence validation."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _select_chunks(
    chunks: Sequence[Chunk],
    max_questions: int,
) -> list[Chunk]:
    """Select chunks at approximately even intervals across the document."""
    usable = list(chunks)

    if max_questions <= 0 or not usable:
        return []

    if len(usable) <= max_questions:
        return usable

    if max_questions == 1:
        return [usable[len(usable) // 2]]

    indexes = [
        round(i * (len(usable) - 1) / (max_questions - 1))
        for i in range(max_questions)
    ]

    return [usable[i] for i in indexes]


def _parse_response(raw: str) -> dict:
    """Parse a JSON object, tolerating Markdown code fences."""
    value = raw.strip()

    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value)

    result = json.loads(value)

    if not isinstance(result, dict):
        raise ValueError("LLM response must be a JSON object")

    return result


def generate_dataset(
    chunks: Sequence[Chunk],
    words: Sequence[Word],
    llm,
    max_questions: int = 20,
) -> list[EvalCase]:
    """Generate validated EvalCase objects from representative PDF chunks.

    Args:
        chunks: Chunks created by the existing PDF indexing pipeline.
        words: Original extracted document words.
        llm: Existing OllamaLLM or GroqLLM instance.
        max_questions: Maximum number of questions to generate.

    Returns:
        A list of answerable evaluation cases with verbatim gold evidence.
    """
    if max_questions < 0:
        raise ValueError("max_questions cannot be negative")

    selected = _select_chunks(chunks, max_questions)
    cases: list[EvalCase] = []
    seen_questions: set[str] = set()

    for chunk in selected:
        evidence = chunk_text(words, chunk).strip()

        if len(evidence.split()) < 5:
            continue

        passage = evidence
        if chunk.header:
            passage = f"Table columns: {chunk.header}\nRow: {evidence}"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Source passage:\n{passage}"},
        ]

        try:
            raw = "".join(llm.stream(messages, GENERATION_SCHEMA))
            generated = _parse_response(raw)

            question = str(generated.get("question", "")).strip()
            answer = str(generated.get("answer", "")).strip()

            if not question or not answer:
                continue

            normalized_question = _normalize(question)
            normalized_evidence = _normalize(evidence)
            normalized_answer = _normalize(answer)

            if not normalized_question or normalized_question in seen_questions:
                continue

            # Reject answers that cannot be found in the source passage.
            # This keeps the generated expected answer grounded in the PDF.
            if not normalized_answer or normalized_answer not in normalized_evidence:
                continue

            case = EvalCase(
                id=f"generated_{len(cases) + 1:04d}",
                question=question,
                answerable=True,
                gold=(evidence,),
                answer_contains=(answer,),
            )

            cases.append(case)
            seen_questions.add(normalized_question)

        except (ValueError, TypeError, json.JSONDecodeError):
            # Ignore malformed or unsupported model responses.
            continue

    return cases
