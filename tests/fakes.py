import json
import zlib
import numpy as np
from pdfi.indexing import normalize, DOC_PREFIX, QUERY_PREFIX
from pdfi.utils import PdfiError
from pdfi.models import BBox, Chunk, Word, WordRange

DIM = 2048


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder (similar words -> similar vectors)."""
    model = "fake-embed"

    def __init__(self, fail_on_call=None):
        self.calls = 0
        self.texts_seen = []
        self.fail_on_call = fail_on_call

    def _vec(self, text):
        v = np.zeros(DIM, dtype=np.float32)
        for tok in text.lower().replace(DOC_PREFIX, "").replace(QUERY_PREFIX, "").split():
            v[zlib.crc32(tok.encode()) % DIM] += 1
        return v

    def embed_documents(self, texts):
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise PdfiError("boom")
        self.texts_seen += list(texts)
        return normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text):
        return normalize(self._vec(text)[None, :])[0]


def mk_words(sentences):
    words, chunks = [], []
    for i, sent in enumerate(sentences):
        start = len(words)
        words += [Word(t, BBox(0, 0, 1, 1), 1, i, 0, 0, "native") for t in sent.split()]
        r = WordRange(start, len(words))
        chunks.append(Chunk(f"c{i:05d}", r, 1, 1, "text", (r,)))
    return words, chunks


class ScriptedLLM:
    """Replays a fixed model output in small deltas; records whether it was stopped early."""
    model = "scripted"

    def __init__(self, output: str, step: int = 4):
        self.deltas = [output[i:i + step] for i in range(0, len(output), step)]
        self.sent = 0
        self.closed_early = False
        self.messages = []

    def stream(self, messages, schema=None):
        self.messages.append(messages)
        try:
            for d in self.deltas:
                self.sent += 1
                yield d
        except GeneratorExit:
            self.closed_early = self.sent < len(self.deltas)
            raise


def js(evidence, answer, order="evidence_first"):
    ev = [{"chunk_id": c, "quote": q} for c, q in evidence]
    obj = {"evidence": ev, "answer": answer} if order == "evidence_first" else {"answer": answer, "evidence": ev}
    return json.dumps(obj)
