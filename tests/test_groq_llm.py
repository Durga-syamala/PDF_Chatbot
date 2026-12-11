
from types import SimpleNamespace

import pytest

from pdfi.qa.llm import GroqLLM


class FakeCompletions:
    def __init__(self, chunks):
        self.chunks = chunks
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return iter(self.chunks)


class FakeClient:
    def __init__(self, chunks):
        self.completions = FakeCompletions(chunks)
        self.chat = SimpleNamespace(
            completions=self.completions
        )


def make_chunk(content):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=content)
            )
        ]
    )


def test_groq_streams_response():
    client = FakeClient([
        make_chunk('{"answer":'),
        make_chunk('"Hello"}'),
        make_chunk(None),
    ])

    llm = GroqLLM(
        api_key="test-key",
        model="openai/gpt-oss-20b",
        client=client,
    )

    messages = [
        {"role": "user", "content": "Answer in JSON"}
    ]

    result = "".join(llm.stream(messages))

    assert result == '{"answer":"Hello"}'

    request = client.completions.kwargs
    assert request["model"] == "openai/gpt-oss-20b"
    assert request["stream"] is True
    assert request["temperature"] == 0
    assert request["response_format"] == {"type": "json_object"}


def test_groq_adds_json_instruction():
    client = FakeClient([
        make_chunk('{"answer":"Test"}')
    ])

    llm = GroqLLM(
        api_key="test-key",
        client=client,
    )

    list(llm.stream([
        {"role": "user", "content": "What is AI?"}
    ]))

    request = client.completions.kwargs

    assert request["messages"][0]["role"] == "system"
    assert "json" in request["messages"][0]["content"].lower()


def test_groq_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(Exception, match="GROQ_API_KEY"):
        GroqLLM()
