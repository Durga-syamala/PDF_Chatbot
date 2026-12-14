"""Follow-up detection. A short question that leans on the previous one ("What about the penalty?",
"When does it start?") is retrieved together with that previous question. Only retrieval sees the
extra text: the model prompt and every validation check still use the user's own wording."""
from __future__ import annotations
import re

_REFERS = re.compile(r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her|there|"
                     r"the same|former|latter|above|previous)\b", re.I)
_OPENERS = re.compile(r"^\s*(and|also|what about|how about|then|so|but)\b", re.I)
MAX_FOLLOWUP_WORDS = 12


def is_followup(question: str) -> bool:
    q = question.strip()
    if not q or len(q.split()) > MAX_FOLLOWUP_WORDS:
        return False
    return bool(_OPENERS.match(q) or _REFERS.search(q))


def retrieval_context(question: str, previous_question: str | None) -> str:
    """Extra text to retrieve with ('' when the question stands alone)."""
    if previous_question and is_followup(question):
        return previous_question.strip()
    return ""
