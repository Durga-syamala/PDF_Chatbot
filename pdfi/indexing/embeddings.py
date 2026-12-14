"""Ollama embeddings client (nomic-embed-text). Vectors are float32 and L2-normalized,
so inner product == cosine similarity.

nomic-embed-text expects task prefixes: documents and queries are embedded differently.
"""
from __future__ import annotations
from typing import Protocol, Sequence

import httpx
import numpy as np

from pdfi.config import Settings, get_settings
from pdfi.utils import PdfiError, check_status, translate_error

DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
MAX_CHARS = 6000          # safety cap well under nomic's 2048-token context


class Embedder(Protocol):
    model: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


class OllamaEmbedder:
    def __init__(self, s: Settings | None = None, client: httpx.Client | None = None):
        self.s = s or get_settings()
        self.model = self.s.embed_model
        self._client = client or httpx.Client(base_url=self.s.ollama_host, timeout=self.s.http_timeout)
        self._qcache: dict[str, np.ndarray] = {}      # repeated/fallback queries skip the Ollama call

    def _embed(self, inputs: list[str]) -> np.ndarray:
        try:
            r = self._client.post("/api/embed", json={"model": self.model, "input": inputs, "keep_alive": "30m"})
        except httpx.HTTPError as e:
            raise translate_error(e) from None
        check_status(r.status_code, self.model)
        try:
            vecs = np.asarray(r.json()["embeddings"], dtype=np.float32)
        except (KeyError, ValueError):
            raise PdfiError("Ollama returned an unexpected embedding response.") from None
        if vecs.ndim != 2 or len(vecs) != len(inputs):
            raise PdfiError("Ollama returned the wrong number of embeddings.")
        return normalize(vecs)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed([DOC_PREFIX + t[:MAX_CHARS] for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        v = self._qcache.get(text)
        if v is None:
            v = self._embed([QUERY_PREFIX + text[:MAX_CHARS]])[0]
            if len(self._qcache) >= 256:
                self._qcache.pop(next(iter(self._qcache)))
            self._qcache[text] = v
        return v
