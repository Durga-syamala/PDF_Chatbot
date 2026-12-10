"""Chunking (word-index ranges), embeddings, FAISS persistence."""
from .sentences import split_sentences
from .chunking import build_chunks, chunk_text, retrieval_text, with_uids
from .chunk_store import save_chunks, load_chunks, CHUNKS_FILE
from .embeddings import Embedder, OllamaEmbedder, normalize, DOC_PREFIX, QUERY_PREFIX
from .vector_store import VectorIndex, FAISS_FILE
from .index_builder import build_or_load_index, texts_hash
