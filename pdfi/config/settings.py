"""Central settings, read from environment / .env (see .env.example)."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)


def _s(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # --- paths / services (from .env) ---
    data_dir: Path = field(default_factory=lambda: Path(_s("DATA_DIR", str(ROOT / "data"))))
    ollama_host: str = field(default_factory=lambda: _s("OLLAMA_HOST", "http://localhost:11434"))
    llm_model: str = field(default_factory=lambda: _s("LLM_MODEL", "qwen2.5:1.5b"))
    embed_model: str = field(default_factory=lambda: _s("EMBED_MODEL", "nomic-embed-text"))
    llm_provider: str = field(default_factory=lambda: _s("LLM_PROVIDER", "ollama").lower())
    groq_api_key: str = field(default_factory=lambda: _s("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: _s("GROQ_MODEL", "openai/gpt-oss-20b"))
    tesseract_cmd: str = field(default_factory=lambda: _s("TESSERACT_CMD", r"D:\OCR\Tesseract-OCR\tesseract.exe"))
    ocr_lang: str = field(default_factory=lambda: _s("OCR_LANG", "eng"))
    ocr_dpi: int = field(default_factory=lambda: int(_s("OCR_DPI", "200")))
    # --- OCR policy ---
    ocr_retry_dpi: int = field(default_factory=lambda: int(_s("OCR_RETRY_DPI", "300")))
    ocr_low_conf: float = field(default_factory=lambda: float(_s("OCR_LOW_CONF", "60")))
    ocr_min_native_words: int = field(default_factory=lambda: int(_s("OCR_MIN_NATIVE_WORDS", "5")))
    # --- limits ---
    page_warn: int = field(default_factory=lambda: int(_s("PAGE_WARN", "50")))
    page_limit: int = field(default_factory=lambda: int(_s("PAGE_LIMIT", "200")))
    max_file_mb: float = field(default_factory=lambda: float(_s("MAX_FILE_MB", "50")))
    min_free_gb: float = field(default_factory=lambda: float(_s("MIN_FREE_GB", "2")))
    embed_batch: int = field(default_factory=lambda: int(_s("EMBED_BATCH", "8")))
    # --- retrieval / QA ---
    chunk_words: int = field(default_factory=lambda: int(_s("CHUNK_WORDS", "180")))
    chunk_overlap: int = field(default_factory=lambda: int(_s("CHUNK_OVERLAP", "30")))
    top_k: int = field(default_factory=lambda: int(_s("TOP_K", "12")))          # candidates per retriever (10-15)
    rrf_k: int = field(default_factory=lambda: int(_s("RRF_K", "60")))
    context_chunks: int = field(default_factory=lambda: int(_s("CONTEXT_CHUNKS", "3")))   # always sent to the LLM
    answer_chunks: int = field(default_factory=lambda: int(_s("ANSWER_CHUNKS", "8")))     # max incl. relevant extras/neighbours
    query_expansion: bool = field(default_factory=lambda: _s("QUERY_EXPANSION", "1") not in ("0", "false", "no"))
    fallback_retry: bool = field(default_factory=lambda: _s("FALLBACK_RETRY", "1") not in ("0", "false", "no"))
    llm_num_ctx: int = field(default_factory=lambda: int(_s("LLM_NUM_CTX", "4096")))
    llm_max_tokens: int = field(default_factory=lambda: int(_s("LLM_MAX_TOKENS", "512")))
    http_timeout: float = field(default_factory=lambda: float(_s("HTTP_TIMEOUT", "120")))

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    def doc_dir(self, sha256: str) -> Path:
        return self.documents_dir / sha256


def get_settings() -> Settings:
    return Settings()
