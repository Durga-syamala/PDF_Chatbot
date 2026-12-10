"""Prompts (strict JSON, evidence first). Each question is answered on its own: no chat history is
ever included. The context budget scales with the configured context window (LLM_NUM_CTX)."""
from __future__ import annotations
from typing import Sequence

from pdfi.config import Settings, get_settings
from pdfi.indexing import chunk_text
from pdfi.models import Word
from pdfi.retrieval import Hit

CHARS_PER_TOKEN = 3.5
PROMPT_OVERHEAD_TOKENS = 450       # system prompt + question + JSON scaffolding

SYSTEM = (
    "You answer questions about a document using ONLY the numbered context passages provided. "
    "The question may use different words than the document; match by meaning, not only by exact words. "
    'Reply with JSON of the form {"evidence": [{"chunk_id": "...", "quote": "..."}], "answer": "..."}.\n'
    "Rules:\n"
    "1. Write evidence FIRST. Give 1 to 5 quotes. Each quote must be copied EXACTLY, word for word, from ONE "
    "passage (a single sentence or a single table row) together with that passage's id. "
    "Never change, shorten inside, or merge quotes. If the answer needs several facts, quote each fact "
    "separately, possibly from different passages.\n"
    "2. Then write the answer: complete and clear, in 1 to 4 sentences, in your own natural wording. "
    "Combine the quotes when the question needs more than one fact. Keep every name, number, date, unit and "
    "condition (such as 'within', 'unless', 'at least') exactly as the quotes give them.\n"
    "3. For a table row, use the header columns shown in the passage to say what each value means.\n"
    "4. Use nothing but your quotes: no outside knowledge, no guesses, no numbers or names that the quotes lack.\n"
    '5. If the passages do not answer the question, reply {"evidence": [], "answer": ""}.'
)

RETRY_NOTE = ("Note: a first attempt could not be verified against the document. Read ALL passages again, "
              "including those that use different wording, and copy each quote exactly.")

INTENT_HINTS = {
    "date": "The question asks for a date or time period.",
    "number": "The question asks for a number, amount or duration; give it with its unit.",
    "person": "The question asks who; give the exact name(s) and role.",
    "place": "The question asks where; give the exact place.",
    "reason": "The question asks why; give the stated reason.",
    "method": "The question asks how or which steps; give the steps in order.",
    "list": "The question asks for a list; give every item the passages state.",
}


def context_budget_chars(s: Settings | None = None) -> int:
    """Characters of context that fit next to the prompt and the answer in the context window."""
    s = s or get_settings()
    tokens = s.llm_num_ctx - s.llm_max_tokens - PROMPT_OVERHEAD_TOKENS
    return max(1500, int(tokens * CHARS_PER_TOKEN))


def format_chunk(hit: Hit, words: Sequence[Word]) -> str:
    c = hit.chunk
    text = chunk_text(words, c)
    if c.kind == "table_row":
        head = f" (table row; columns: {c.header})" if c.header else " (table header row)"
    else:
        head = ""
    return f"[{c.chunk_id}] (page {c.page_start}){head} {text}"


def format_context(hits: Sequence[Hit], words: Sequence[Word], budget: int | None = None) -> str:
    budget = budget or context_budget_chars()
    parts, total = [], 0
    for h in hits:
        part = format_chunk(h, words)
        if parts and total + len(part) > budget:
            continue                                   # a shorter later passage may still fit
        parts.append(part[:budget])
        total += len(part)
    return "\n\n".join(parts)


def sent_hits(hits: Sequence[Hit], words: Sequence[Word], budget: int | None = None) -> list[Hit]:
    """The hits whose text actually fits in the prompt (the only ones a quote may come from)."""
    budget = budget or context_budget_chars()
    out, total = [], 0
    for h in hits:
        n = len(format_chunk(h, words))
        if out and total + n > budget:
            continue
        out.append(h)
        total += n
    return out


def build_messages(question: str, hits: Sequence[Hit], words: Sequence[Word], s: Settings | None = None,
                   intent: str = "general", retry: bool = False) -> list[dict]:
    budget = context_budget_chars(s)
    hint = INTENT_HINTS.get(intent, "")
    user = f"Context:\n{format_context(hits, words, budget)}\n\nQuestion: {question}"
    if hint:
        user += f"\n({hint})"
    if retry:
        user += f"\n{RETRY_NOTE}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
