import json
import zlib
import httpx
import numpy as np
import pytest
from dataclasses import replace

from pdfi.config import Settings
from pdfi.config.env_check import check_ollama
from pdfi.extraction import extract_document, load_words, load_tables, WORDS_FILE, TABLES_FILE
from pdfi.indexing import (OllamaEmbedder, VectorIndex, build_chunks, build_or_load_index, normalize,
                           chunk_text, retrieval_text, DOC_PREFIX, QUERY_PREFIX)
from pdfi.indexing.index_builder import EMB_FILE, META_FILE, PARTIAL_FILE, FAISS_FILE
from pdfi.models import BBox, Chunk, ProgressEvent, Word, WordRange
from pdfi.utils import (ModelMissingError, OllamaTimeoutError, OllamaUnavailableError, PdfiError)

from tests.fakes import FakeEmbedder, mk_words, DIM


SENTS = [f"topic{i} alpha{i} beta{i} unique{i} content{i}." for i in range(10)]


# ---------------- Ollama client (mocked transport) ----------------
def client_for(handler):
    return httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler))


def test_client_request_shape_and_normalization():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content), path=req.url.path)
        n = len(seen["input"])
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0]] * n})

    e = OllamaEmbedder(Settings(embed_model="m1"), client_for(handler))
    out = e.embed_documents(["a", "b"])
    assert seen["path"] == "/api/embed" and seen["model"] == "m1"
    assert seen["input"] == [DOC_PREFIX + "a", DOC_PREFIX + "b"]
    assert out.dtype == np.float32 and np.allclose(np.linalg.norm(out, axis=1), 1) and np.allclose(out[0], [0.6, 0.8])
    q = e.embed_query("what?")
    assert seen["input"] == [QUERY_PREFIX + "what?"] and q.shape == (2,)


@pytest.mark.parametrize("handler,exc,msg", [
    (lambda r: httpx.Response(404, json={"error": "model 'm' not found"}), ModelMissingError, "ollama pull"),
    (lambda r: httpx.Response(500, text="oops"), PdfiError, "HTTP 500"),
    (lambda r: httpx.Response(200, json={"embeddings": [[1.0, 0.0]]}), PdfiError, "wrong number"),
    (lambda r: httpx.Response(200, json={"nope": 1}), PdfiError, "unexpected"),
])
def test_client_errors(handler, exc, msg):
    e = OllamaEmbedder(Settings(), client_for(handler))
    with pytest.raises(exc, match=msg):
        e.embed_documents(["a", "b"])


def test_client_connection_errors():
    def down(req): raise httpx.ConnectError("refused")
    def slow(req): raise httpx.ReadTimeout("slow")
    with pytest.raises(OllamaUnavailableError, match="isn't running"):
        OllamaEmbedder(Settings(), client_for(down)).embed_query("x")
    with pytest.raises(OllamaTimeoutError):
        OllamaEmbedder(Settings(), client_for(slow)).embed_query("x")


# ---------------- FAISS ----------------
def test_vector_index_search_save_load(tmp_path):
    vecs = normalize(np.eye(5, dtype=np.float32) + 0.01)
    idx = VectorIndex.build(vecs)
    hits = idx.search(vecs[2], 3)
    assert hits[0][0] == 2 and hits[0][1] == pytest.approx(1.0, abs=1e-4) and len(hits) == 3
    assert len(idx.search(vecs[0], 99)) == 5                      # k clipped
    idx.save(tmp_path / "faiss.index")
    again = VectorIndex.load(tmp_path / "faiss.index")
    assert again.size == 5 and again.search(vecs[4], 1)[0][0] == 4


# ---------------- index builder ----------------
def test_batches_progress_files(tmp_path):
    words, chunks = mk_words(SENTS)
    s = Settings(embed_batch=3)
    emb, events = FakeEmbedder(), []
    vectors, index = build_or_load_index(words, chunks, tmp_path, emb, s, events.append)
    assert emb.calls == 4                                          # 3+3+3+1
    assert [e.page for e in events] == [0, 3, 6, 9, 10] and events[-1].percent == 100
    assert str(ProgressEvent("embed", 5, 10)) == "embed: chunk 5 of 10, 50%"
    assert vectors.shape == (10, DIM) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert index.size == 10
    assert (tmp_path / EMB_FILE).exists() and (tmp_path / FAISS_FILE).exists()
    assert not (tmp_path / PARTIAL_FILE).exists()
    assert json.loads((tmp_path / META_FILE).read_text())["complete"] is True
    q = emb.embed_query("unique7 content7")
    assert index.search(q, 1)[0][0] == 7                            # retrieves the right chunk


def test_reuse_without_reembedding(tmp_path):
    words, chunks = mk_words(SENTS)
    s = Settings(embed_batch=4)
    v1, _ = build_or_load_index(words, chunks, tmp_path, FakeEmbedder(), s)
    emb2 = FakeEmbedder()
    v2, idx2 = build_or_load_index(words, chunks, tmp_path, emb2, s)
    assert emb2.calls == 0 and np.array_equal(v1, v2) and idx2.size == 10


def test_resume_after_failure_is_identical(tmp_path):
    words, chunks = mk_words(SENTS)
    s = Settings(embed_batch=3)
    clean, _ = build_or_load_index(words, chunks, tmp_path / "clean", FakeEmbedder(), s)
    broken = tmp_path / "broken"
    with pytest.raises(PdfiError):
        build_or_load_index(words, chunks, broken, FakeEmbedder(fail_on_call=3), s)
    assert json.loads((broken / META_FILE).read_text())["done"] == 6
    emb, events = FakeEmbedder(), []
    resumed, idx = build_or_load_index(words, chunks, broken, emb, s, events.append)
    assert emb.calls == 2 and len(emb.texts_seen) == 4              # only chunks 6..9 recomputed
    assert events[0].page == 6 and events[-1].page == 10
    assert np.array_equal(resumed, clean) and idx.size == 10


def test_changed_text_triggers_reembedding(tmp_path):
    words, chunks = mk_words(SENTS)
    s = Settings(embed_batch=5)
    build_or_load_index(words, chunks, tmp_path, FakeEmbedder(), s)
    words2, chunks2 = mk_words(SENTS[:-1] + ["something entirely different here."])
    emb = FakeEmbedder()
    v, _ = build_or_load_index(words2, chunks2, tmp_path, emb, s)
    assert emb.calls == 2 and v.shape[0] == 10


def test_missing_faiss_file_is_rebuilt(tmp_path):
    words, chunks = mk_words(SENTS)
    s = Settings(embed_batch=5)
    build_or_load_index(words, chunks, tmp_path, FakeEmbedder(), s)
    (tmp_path / FAISS_FILE).unlink()
    emb = FakeEmbedder()
    _, idx = build_or_load_index(words, chunks, tmp_path, emb, s)
    assert emb.calls == 0 and idx.size == 10 and (tmp_path / FAISS_FILE).exists()


def test_no_chunks(tmp_path):
    v, idx = build_or_load_index([], [], tmp_path, FakeEmbedder(), Settings())
    assert len(v) == 0 and idx.search(np.zeros(3, dtype=np.float32), 5) == []


def test_table_rows_embed_with_header_context(make_table_pdf, tmp_path):
    s = Settings(data_dir=tmp_path / "data")
    d = tmp_path / "d"
    extract_document(make_table_pdf(), d, s)
    words, tables = load_words(d / WORDS_FILE), load_tables(d / TABLES_FILE)
    chunks = build_chunks(words, tables)
    emb = FakeEmbedder()
    build_or_load_index(words, chunks, d, emb, s)
    assert "Item | Qty | Price :: Banana 12 0.75" in emb.texts_seen


# ---------------- live Ollama ----------------
def _ollama_ready():
    return all(r.ok for r in check_ollama(Settings()))


@pytest.mark.live
@pytest.mark.skipif(not _ollama_ready(), reason="Ollama / nomic-embed-text not available")
def test_live_nomic_embeddings_and_retrieval(tmp_path):
    s = Settings(embed_batch=2)
    words, chunks = mk_words([
        "The invoice total is 1234 dollars payable within thirty days.",
        "Mitochondria are the powerhouse of the cell and produce energy.",
        "The football match ended in a draw after extra time.",
        "Our refund policy allows returns within fourteen days of purchase."])
    emb = OllamaEmbedder(s)
    vectors, index = build_or_load_index(words, chunks, tmp_path, emb, s)
    assert vectors.shape == (4, 768) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    for query, want in [("how much is the invoice?", 0), ("what produces energy in a cell?", 1),
                        ("can I return a product?", 3)]:
        assert index.search(emb.embed_query(query), 1)[0][0] == want


def test_query_embeddings_are_cached():
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0]]})

    e = OllamaEmbedder(Settings(), client=httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)))
    a, b = e.embed_query("refund window"), e.embed_query("refund window")
    assert len(calls) == 1 and (a == b).all()
    e.embed_query("other question")
    assert len(calls) == 2
