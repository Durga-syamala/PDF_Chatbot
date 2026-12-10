"""Embed all chunks (resumable, small batches, progress) and build the FAISS index.

Files in the document folder:
  embeddings.npy           final (n_chunks, dim) float32, normalized
  embeddings.meta.json     {model, dim, n, hash, done, complete}
  embeddings.partial.npy   memmap written batch by batch while embedding
  faiss.index              serialized IndexFlatIP
`hash` covers model + every chunk's retrieval text, so any change re-embeds.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from pdfi.config import Settings, get_settings
from pdfi.models import Chunk, ProgressEvent, Word
from pdfi.utils import doc_logger, close_logger

from .chunking import retrieval_text
from .embeddings import DOC_PREFIX, Embedder
from .vector_store import FAISS_FILE, VectorIndex

EMB_FILE, META_FILE, PARTIAL_FILE = "embeddings.npy", "embeddings.meta.json", "embeddings.partial.npy"


def texts_hash(model: str, texts: Sequence[str]) -> str:
    h = hashlib.sha256((model + "\x00" + DOC_PREFIX).encode("utf-8"))
    for t in texts:
        h.update(b"\x00")
        h.update(t.encode("utf-8"))
    return h.hexdigest()


def _save_meta(path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(tmp, path)


def _load_meta(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def build_or_load_index(words: Sequence[Word], chunks: Sequence[Chunk], doc_dir: Path,
                        embedder: Embedder, s: Settings | None = None,
                        progress: Callable[[ProgressEvent], None] | None = None
                        ) -> tuple[np.ndarray, VectorIndex]:
    """Return (vectors, faiss index) for the chunks; reuse or resume work already on disk."""
    s = s or get_settings()
    emit = progress or (lambda e: None)
    n = len(chunks)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32), VectorIndex.build(np.zeros((0, 1), dtype=np.float32))

    doc_dir.mkdir(parents=True, exist_ok=True)
    texts = [retrieval_text(words, c) for c in chunks]
    digest = texts_hash(embedder.model, texts)
    emb_path, meta_path = doc_dir / EMB_FILE, doc_dir / META_FILE
    part_path, faiss_path = doc_dir / PARTIAL_FILE, doc_dir / FAISS_FILE
    meta = _load_meta(meta_path)

    if meta.get("complete") and meta.get("hash") == digest and meta.get("n") == n and emb_path.exists():
        vectors = np.load(emb_path)
        emit(ProgressEvent("embed", n, n))
    else:
        log = doc_logger(doc_dir)
        try:
            resumable = (meta.get("hash") == digest and meta.get("n") == n and not meta.get("complete")
                         and part_path.exists())
            done = int(meta.get("done", 0)) if resumable else 0
            log.info("embed start: chunks=%d model=%s resume_from=%d", n, embedder.model, done)
            emit(ProgressEvent("embed", done, n))
            mm = None
            for start in range(done, n, max(1, s.embed_batch)):
                batch = embedder.embed_documents(texts[start:start + s.embed_batch])
                if mm is None:
                    if resumable:        # model is part of the hash, so dim always matches here
                        mm = np.lib.format.open_memmap(part_path, mode="r+")
                    else:
                        mm = np.lib.format.open_memmap(part_path, mode="w+", dtype=np.float32,
                                                       shape=(n, batch.shape[1]))
                mm[start:start + len(batch)] = batch
                mm.flush()
                done = start + len(batch)
                _save_meta(meta_path, {"model": embedder.model, "dim": int(mm.shape[1]), "n": n,
                                       "hash": digest, "done": done, "complete": False})
                emit(ProgressEvent("embed", done, n))
            if mm is None:                                   # everything was already done
                mm = np.load(part_path, mmap_mode="r")
            vectors = np.array(mm, dtype=np.float32)
            del mm
            np.save(emb_path, vectors)
            _save_meta(meta_path, {"model": embedder.model, "dim": int(vectors.shape[1]), "n": n,
                                   "hash": digest, "done": n, "complete": True})
            try:
                part_path.unlink()
            except OSError:
                pass
            log.info("embed done: chunks=%d dim=%d", n, vectors.shape[1])
        finally:
            close_logger(log)

    index = None
    if faiss_path.exists():
        try:
            index = VectorIndex.load(faiss_path)
            if index.size != n or index.index.d != vectors.shape[1]:
                index = None
        except Exception:
            index = None
    if index is None:
        index = VectorIndex.build(vectors)
        index.save(faiss_path)
    return vectors, index
