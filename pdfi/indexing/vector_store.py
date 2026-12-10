"""FAISS IndexFlatIP over normalized vectors (exact search; fine for one document)."""
from __future__ import annotations
import os
from pathlib import Path

import faiss
import numpy as np

FAISS_FILE = "faiss.index"


class VectorIndex:
    def __init__(self, index: "faiss.Index"):
        self.index = index

    @classmethod
    def build(cls, vectors: np.ndarray) -> "VectorIndex":
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        idx = faiss.IndexFlatIP(vectors.shape[1])
        idx.add(vectors)
        return cls(idx)

    @property
    def size(self) -> int:
        return self.index.ntotal

    def search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Top-k (chunk position, cosine score), best first."""
        if self.size == 0 or k <= 0:
            return []
        q = np.ascontiguousarray(qvec, dtype=np.float32).reshape(1, -1)
        scores, ids = self.index.search(q, min(k, self.size))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    # serialize_index sidesteps faiss's own file API (path-encoding problems on Windows)
    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(faiss.serialize_index(self.index).tobytes())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "VectorIndex":
        return cls(faiss.deserialize_index(np.frombuffer(path.read_bytes(), dtype=np.uint8)))
