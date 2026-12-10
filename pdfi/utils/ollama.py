"""Shared translation of Ollama/httpx failures into friendly PdfiErrors."""
from __future__ import annotations
import httpx

from .errors import ModelMissingError, OllamaTimeoutError, OllamaUnavailableError, PdfiError


def translate_error(e: Exception) -> PdfiError:
    if isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)):
        return OllamaUnavailableError()
    if isinstance(e, httpx.TimeoutException):
        return OllamaTimeoutError()
    return PdfiError(f"Could not reach Ollama ({type(e).__name__}).")


def check_status(status: int, model: str) -> None:
    if status == 404:
        raise ModelMissingError(model)
    if status != 200:
        raise PdfiError(f"Ollama returned an error (HTTP {status}).")
