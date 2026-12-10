"""Ollama chat client (streaming, JSON-schema constrained output, temperature 0)."""
from __future__ import annotations
import json
from typing import Iterator, Protocol

import httpx

from pdfi.config import Settings, get_settings
from pdfi.utils import PdfiError, check_status, translate_error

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
