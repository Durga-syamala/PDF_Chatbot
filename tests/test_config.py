import httpx
from dataclasses import replace
from pdfi.config import Settings
from pdfi.config.env_check import check_ollama, check_tesseract, check_data_dir, check_disk


def test_env_override(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "x:1b")
    monkeypatch.setenv("OCR_DPI", "300")
    monkeypatch.setenv("OLLAMA_HOST", "http://h:1")
    s = Settings()
    assert (s.llm_model, s.ocr_dpi, s.ollama_host) == ("x:1b", 300, "http://h:1")


def test_defaults():
    s = Settings()
    assert s.context_chunks == 3 and s.ocr_dpi == 200 and s.ocr_retry_dpi == 300


def test_doc_dir(tmp_path):
    s = Settings(data_dir=tmp_path)
    assert s.doc_dir("abc") == tmp_path / "documents" / "abc"


class _R:
    def __init__(self, data): self._d = data
    def raise_for_status(self): pass
    def json(self): return self._d


def test_ollama_ok(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _R({"models": [
        {"name": "qwen2.5:1.5b"}, {"name": "nomic-embed-text:latest"}]}))
    assert all(r.ok for r in check_ollama(Settings()))


def test_ollama_missing_model(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _R({"models": [{"name": "qwen2.5:1.5b"}]}))
    res = {r.name: r for r in check_ollama(Settings())}
    assert res["llm_model"].ok and not res["embed_model"].ok
    assert "ollama pull" in res["embed_model"].detail


def test_ollama_down(monkeypatch):
    def boom(*a, **k): raise httpx.ConnectError("refused")
    monkeypatch.setattr(httpx, "get", boom)
    res = check_ollama(Settings())
    assert len(res) == 1 and not res[0].ok


def test_tesseract_missing():
    assert not check_tesseract(Settings(tesseract_cmd="Z:/nope.exe")).ok


def test_data_dir(tmp_path):
    assert check_data_dir(Settings(data_dir=tmp_path / "d")).ok


def test_disk_threshold(tmp_path):
    assert check_disk(Settings(data_dir=tmp_path)).ok
    assert not check_disk(Settings(data_dir=tmp_path, min_free_gb=10**9)).ok
