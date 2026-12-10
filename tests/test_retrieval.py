import numpy as np
import pytest
from dataclasses import replace

from pdfi.config import Settings
from pdfi.config.env_check import check_ollama
from pdfi.extraction import extract_document, load_words, load_tables, WORDS_FILE, TABLES_FILE
from pdfi.indexing import build_chunks, chunk_text, normalize, OllamaEmbedder, retrieval_text
from pdfi.retrieval import (BM25Index, BM25_FILE, build_retriever, overlap_score, query_terms, rrf, tokenize)
from tests.fakes import FakeEmbedder, mk_words


# ---------------- tokenizer ----------------
def test_tokenize_numbers_and_plurals():
    assert tokenize("Total: $1,234.50 for Prices and Policies") == \
        ["total", "1,234.50", "for", "price", "and", "policy"]
    assert tokenize("class boss") == ["class", "boss"]            # 'ss' is not a plural


def test_query_terms_drop_stopwords_with_fallback():
    assert query_terms("What is the total?") == ["total"]
    assert query_terms("what is the") == ["what", "is", "the"]


# ---------------- BM25 ----------------
TEXTS = ["the cat sat on the mat", "dogs bark loudly at night", "a cat and a dog played"]


def test_bm25_ranking_and_zero_scores_excluded():
    idx = BM25Index.build(TEXTS)
    hits = idx.search("cat", 5)
    assert [i for i, _ in hits] == [0, 2] and all(s > 0 for _, s in hits)
    assert idx.search("cat", 1)[0][0] == 0                         # k respected
    assert idx.search("zebra", 5) == [] and idx.search("", 5) == [] and idx.search("the", 5) != []


def test_bm25_single_chunk_corpus_has_positive_scores():
    assert BM25Index.build(["only one chunk here"]).search("chunk", 3)[0][0] == 0


def test_bm25_persistence_and_staleness(tmp_path):
    idx = BM25Index.build(TEXTS)
    idx.save(tmp_path / BM25_FILE)
    again = BM25Index.load(tmp_path / BM25_FILE, TEXTS)
    assert again.search("cat", 5) == idx.search("cat", 5)
    assert BM25Index.load(tmp_path / BM25_FILE, TEXTS[:-1] + ["changed text"]) is None
    (tmp_path / BM25_FILE).write_text("{bad")
    assert BM25Index.load(tmp_path / BM25_FILE, TEXTS) is None
    assert BM25Index.build([]).search("x", 3) == []


# ---------------- RRF + overlap ----------------
def test_rrf_scores_and_order():
    f = rrf([[1, 2, 3], [3, 1]], k=60)
    assert f[1] == pytest.approx(1 / 61 + 1 / 62)
    assert f[3] == pytest.approx(1 / 63 + 1 / 61)
    assert f[2] == pytest.approx(1 / 62)
    assert sorted(f, key=f.get, reverse=True) == [1, 3, 2]
    assert rrf([], 60) == {} and rrf([[]], 60) == {}


def test_overlap_numbers_weigh_double():
    assert overlap_score("total 1234", {"total", "1234"}) == 1.0
    assert overlap_score("total 1234", {"total"}) == pytest.approx(1 / 3)
    assert overlap_score("total 1234", {"1234"}) == pytest.approx(2 / 3)
    assert overlap_score("the of", set()) == 0.0


# ---------------- hybrid ----------------
class StubEmbedder:
    """Controlled 'semantics': chunks about returns are close to 'send an item back'."""
    model = "stub"

    def embed_documents(self, texts):
        def v(t):
            if "guarantee" in t: return [0, 1, 0]
            if "refund" in t: return [1, 0, 0]
            return [0, 0, 1]
        return normalize(np.array([v(t) for t in texts], dtype=np.float32))

    def embed_query(self, text):
        return normalize(np.array([[0.1, 1.0, 0.0]], dtype=np.float32))[0]


CORPUS = [
    "Our refund policy lists the conditions for a refund.",         # 0 lexical match for 'refund policy'
    "Shipping takes five business days within the country.",        # 1
    "The company was founded in 1999 by two engineers.",            # 2
    "A money back guarantee applies for thirty days.",              # 3 semantic match only
    "Contact support by phone or email for assistance.",            # 4
    "Office hours are nine to five on weekdays.",                   # 5
]


def make(tmp_path, embedder, texts=CORPUS, **kw):
    words, chunks = mk_words(texts)
    s = Settings(embed_batch=4, **kw)
    return build_retriever(words, chunks, tmp_path, embedder, s), words


def test_hybrid_combines_lexical_and_dense(tmp_path):
    r, _ = make(tmp_path, StubEmbedder())
    hits = r.search("refund policy")
    ids = [h.index for h in hits]
    assert len(hits) == 3 and 0 in ids and 3 in ids                # lexical AND semantic hit both surface
    h0 = next(h for h in hits if h.index == 0)
    h3 = next(h for h in hits if h.index == 3)
    assert h0.bm25_rank == 1 and h3.bm25_rank is None and h3.dense_rank == 1
    assert h0.overlap > 0 and h3.overlap == 0
    assert hits[0].index == 0                                      # keyword overlap breaks the RRF tie
    assert hits == sorted(hits, key=lambda h: (-h.score, -h.rrf, h.index))


def test_hit_limits(tmp_path):
    r, _ = make(tmp_path, FakeEmbedder(), top_k=2, context_chunks=1)
    assert len(r.search("refund policy conditions")) == 1
    assert len(r.search("refund policy conditions", top_n=5)) <= 4  # <= 2 lexical + 2 dense
    assert r.search("") == [] and r.search("   ") == []


def test_number_query_finds_exact_chunk(tmp_path):
    r, _ = make(tmp_path, FakeEmbedder())
    assert r.search("founded 1999")[0].index == 2


def test_retriever_reuses_saved_indexes(tmp_path):
    make(tmp_path, FakeEmbedder())
    assert (tmp_path / BM25_FILE).exists()
    emb = FakeEmbedder()
    r, _ = make(tmp_path, emb)
    assert emb.calls == 0 and r.search("office hours")[0].index == 5


def test_empty_document(tmp_path):
    r = build_retriever([], [], tmp_path, FakeEmbedder(), Settings())
    assert r.search("anything") == []


def test_table_row_retrieval(make_table_pdf, tmp_path):
    s = Settings(data_dir=tmp_path / "data", embed_batch=4)
    d = tmp_path / "d"
    extract_document(make_table_pdf(), d, s)
    words, tables = load_words(d / WORDS_FILE), load_tables(d / TABLES_FILE)
    chunks = build_chunks(words, tables)
    r = build_retriever(words, chunks, d, FakeEmbedder(), s)
    for q in ("banana price", "0.75", "how many cherry pie"):
        top = r.search(q)[0]
        assert top.chunk.kind == "table_row"
    assert chunk_text(words, r.search("banana price")[0].chunk) == "Banana 12 0.75"
    assert chunk_text(words, r.search("cherry pie")[0].chunk) == "Cherry pie 1 9.99"


def test_retrieval_is_logged(tmp_path):
    import logging
    from pdfi.utils import doc_logger, close_logger
    words, chunks = mk_words(CORPUS)
    log = doc_logger(tmp_path)
    r = build_retriever(words, chunks, tmp_path, FakeEmbedder(), Settings(embed_batch=4), logger=log)
    r.search("refund policy")
    close_logger(log)
    assert "retrieve q='refund policy'" in (tmp_path / "processing.log").read_text()


# ---------------- live ----------------
@pytest.mark.live
@pytest.mark.skipif(not all(x.ok for x in check_ollama(Settings())), reason="Ollama not available")
def test_live_hybrid_with_nomic(tmp_path):
    s = Settings(embed_batch=4)
    r, _ = make(tmp_path, OllamaEmbedder(s), texts=[
        "The invoice total is 1234 dollars payable within thirty days.",
        "Mitochondria are the powerhouse of the cell and produce energy.",
        "The football match ended in a draw after extra time.",
        "Items may be returned within fourteen days of purchase for a full refund.",
        "Our headquarters are located in Berlin, Germany.",
        "The warranty covers manufacturing defects for two years."])
    cases = [("what is the invoice total?", 0),
             ("how long do I have to send an item back?", 3),     # no shared keywords: dense-only
             ("where is the head office?", 4)]
    for q, want in cases:
        hits = r.search(q)
        assert hits[0].index == want, (q, [(h.index, round(h.score, 3)) for h in hits])
    paraphrase = r.search("how long do I have to send an item back?")[0]
    assert paraphrase.dense_rank == 1
