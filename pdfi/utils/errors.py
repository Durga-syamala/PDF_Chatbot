"""Exceptions that carry a friendly, UI-safe message (never show stack traces)."""


class PdfiError(Exception):
    """Base class. str(e) is safe to show to the user."""


class PasswordProtectedError(PdfiError):
    def __init__(self):
        super().__init__("This PDF is password-protected. Remove the password and upload it again.")


class InvalidPdfError(PdfiError):
    def __init__(self, detail: str = ""):
        super().__init__("This file could not be read as a PDF." + (f" ({detail})" if detail else ""))


class FileTooLargeError(PdfiError):
    def __init__(self, size_mb: float, limit_mb: float):
        super().__init__(f"This file is {size_mb:.1f} MB; the limit is {limit_mb:.0f} MB.")


class PageLimitError(PdfiError):
    def __init__(self, pages: int, limit: int):
        super().__init__(f"This PDF has {pages} pages; the limit is {limit} pages.")


class OllamaUnavailableError(PdfiError):
    def __init__(self):
        super().__init__("Ollama isn't running. Start it and try again.")


class OllamaTimeoutError(PdfiError):
    def __init__(self):
        super().__init__("Ollama took too long to respond. Try again in a moment.")


class ModelMissingError(PdfiError):
    def __init__(self, model: str):
        super().__init__(f"The model '{model}' is not installed in Ollama. Run: ollama pull {model}")
