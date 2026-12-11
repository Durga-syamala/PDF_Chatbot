"""Ollama chat client (streaming, JSON-schema constrained output, temperature 0)."""
from __future__ import annotations
import json
from typing import Iterator, Protocol

import httpx

from pdfi.config import Settings, get_settings
from pdfi.utils import PdfiError, check_status, translate_error
import os
from groq import (
    Groq,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
    APIStatusError,
)

# Property order matters: evidence is generated BEFORE the answer, so quotes can be
# validated before any answer text is shown.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {"type": "array", "maxItems": 5, "items": {
            "type": "object",
            "properties": {"chunk_id": {"type": "string"}, "quote": {"type": "string"}},
            "required": ["chunk_id", "quote"]}},
        "answer": {"type": "string"},
    },
    "required": ["evidence", "answer"],
}


class LLM(Protocol):
    model: str

    def stream(self, messages: list[dict], schema: dict | None = None) -> Iterator[str]: ...


class OllamaLLM:
    def __init__(self, s: Settings | None = None, client: httpx.Client | None = None):
        self.s = s or get_settings()
        self.model = self.s.llm_model
        self._client = client or httpx.Client(base_url=self.s.ollama_host, timeout=self.s.http_timeout)

    def stream(self, messages: list[dict], schema: dict | None = ANSWER_SCHEMA) -> Iterator[str]:
        body = {"model": self.model, "messages": messages, "stream": True, "keep_alive": "30m",
                "options": {"temperature": 0, "num_ctx": self.s.llm_num_ctx,
                            "num_predict": self.s.llm_max_tokens}}
        if schema:
            body["format"] = schema
        try:
            with self._client.stream("POST", "/api/chat", json=body) as r:
                if r.status_code != 200:
                    r.read()
                    check_status(r.status_code, self.model)
                for line in r.iter_lines():
                    if not line:
                        continue
                    d = json.loads(line)
                    if "error" in d:
                        raise PdfiError("Ollama could not generate an answer.")
                    piece = d.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if d.get("done"):
                        break
        except httpx.HTTPError as e:
            raise translate_error(e) from None

class GroqLLM:
    """Groq chat client with streaming JSON responses."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 120,
        client=None,
    ):
        self.model = model or os.getenv(
            "GROQ_MODEL", "openai/gpt-oss-20b"
        )

        key = api_key or os.getenv("GROQ_API_KEY")

        if client is None and not key:
            raise PdfiError(
                "GROQ_API_KEY is missing. Add it to your .env file."
            )

        self._client = client or Groq(
            api_key=key,
            timeout=timeout,
        )

    def stream(
        self,
        messages: list[dict],
        schema: dict | None = ANSWER_SCHEMA,
    ) -> Iterator[str]:

        request_messages = list(messages)

        # Groq JSON mode requires JSON to be mentioned in the prompt.
        if schema and not any(
            "json" in str(m.get("content", "")).lower()
            for m in request_messages
        ):
            request_messages.insert(
                0,
                {
                    "role": "system",
                    "content": "Return your response as valid JSON."
                }
            )

        kwargs = {
            "model": self.model,
            "messages": request_messages,
            "stream": True,
            "temperature": 0,
            "max_completion_tokens": 512,
        }

        if schema:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self._client.chat.completions.create(**kwargs)

            for chunk in response:
                if not chunk.choices:
                    continue

                piece = chunk.choices[0].delta.content

                if piece:
                    yield piece

        except AuthenticationError:
            raise PdfiError(
                "Groq authentication failed. Check your GROQ_API_KEY."
            ) from None

        except RateLimitError:
            raise PdfiError(
                "Groq rate limit reached. Please try again later."
            ) from None

        except APITimeoutError:
            raise PdfiError(
                "Groq request timed out. Please try again."
            ) from None

        except APIConnectionError:
            raise PdfiError(
                "Could not connect to Groq. Check your internet connection."
            ) from None

        except APIStatusError:
            raise PdfiError(
                "Groq API returned an error. Check your model and API settings."
            ) from None

        except Exception:
            raise PdfiError(
                "Groq could not generate an answer."
            ) from None
