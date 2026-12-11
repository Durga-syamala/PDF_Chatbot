"""Prompting, LLM calls, verbatim-quote validation, evidence-only answers."""
from .types import REFUSAL, Final, QAResult, Reset, Token, ValidatedEvidence
from .validator import validate_quote, unsupported_numbers, answer_problem, answer_support, unsupported_names, question_gap
from .llm import OllamaLLM, GroqLLM, ANSWER_SCHEMA
from .answerer import Answerer, normalize_chunk_id
