
import json

from pdfi.evaluation.generator import generate_dataset
from tests.fakes import mk_words


class FakeLLM:
    """Offline LLM returning a controlled JSON response."""

    def __init__(self, question, answer):
        self.question = question
        self.answer = answer
        self.calls = 0

    def stream(self, messages, schema=None):
        self.calls += 1
        yield json.dumps({
            "question": self.question,
            "answer": self.answer,
        })


def test_generate_dataset_uses_exact_source_evidence():
    source = ["Refunds are accepted within 30 days of purchase."]
    words, chunks = mk_words(source)

    llm = FakeLLM(
        "How many days are allowed for refunds?",
        "within 30 days",
    )

    cases = generate_dataset(chunks, words, llm)

    assert len(cases) == 1
    assert cases[0].question == "How many days are allowed for refunds?"
    assert cases[0].gold == ("Refunds are accepted within 30 days of purchase.",)
    assert cases[0].answer_contains == ("within 30 days",)
    assert llm.calls == 1


def test_generate_dataset_skips_unsupported_answer():
    words, chunks = mk_words([
        "Refunds are accepted within 30 days of purchase."
    ])

    llm = FakeLLM(
        "Who is the company CEO?",
        "John Smith",
    )

    cases = generate_dataset(chunks, words, llm)

    assert cases == []


def test_generate_dataset_skips_duplicate_questions():
    words, chunks = mk_words([
        "Refunds are accepted within 30 days of purchase.",
        "Shipping takes five business days within the country.",
    ])

    llm = FakeLLM(
        "What is the refund period?",
        "within 30 days",
    )

    cases = generate_dataset(chunks, words, llm)

    assert len(cases) == 1


def test_generate_dataset_respects_max_questions():
    words, chunks = mk_words([
        "Refunds are accepted within 30 days of purchase.",
        "Shipping takes five business days within the country.",
        "The office is located in Berlin.",
    ])

    llm = FakeLLM(
        "What information is given?",
        "within 30 days",
    )

    cases = generate_dataset(chunks, words, llm, max_questions=2)

    assert llm.calls <= 2
    assert len(cases) <= 2


def test_generate_dataset_handles_invalid_json():
    words, chunks = mk_words([
        "Refunds are accepted within 30 days of purchase."
    ])

    class InvalidLLM:
        def stream(self, messages, schema=None):
            yield "not valid json"

    cases = generate_dataset(chunks, words, InvalidLLM())

    assert cases == []
