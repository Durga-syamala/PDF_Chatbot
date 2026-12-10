"""Whole stack with real Ollama (qwen2.5:1.5b + nomic) through DocumentService."""
import pymupdf
import pytest

from pdfi.config import Settings
from pdfi.config.env_check import check_ollama
from pdfi.services import DocumentService

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(not all(r.ok for r in check_ollama(Settings())), reason="Ollama not available")]


def test_real_models_answer_and_refuse(tmp_path):
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((72, 100), "Invoice 4471 is due on March 3.", fontsize=12)
    pg.insert_text((72, 130), "Customer support is available every weekday.", fontsize=12)
    p = tmp_path / "x.pdf"
    doc.save(p)
    svc = DocumentService(Settings(data_dir=tmp_path / "data", embed_batch=4))
    sha = svc.ingest("x.pdf", p.read_bytes()).info.sha256
    good = list(svc.ask(sha, "When is invoice 4471 due?"))[-1].message
    assert not good.refused and "March 3" in good.text and good.summary == "Evidence found on: Page 1"
    bad = list(svc.ask(sha, "What is the CEO's salary?"))[-1].message
    assert bad.refused and not bad.links
    svc.delete_document(sha)
