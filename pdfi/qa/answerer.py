"""Evidence-only question answering.

Flow per question (answered on its own; a follow-up only widens retrieval with the previous question):
  retrieve passages (question + controlled expansions, hybrid) -> LLM (JSON, evidence first) ->
  validate every quote verbatim against the retrieved passages -> only then stream the answer,
  checking numbers, names and support against the validated quotes.
If that fails, retrieval is widened (more query variants, deeper pool, combined with the first
candidates) and generation is retried once, only if the new context actually differs.
Any remaining failure ends in the refusal sentence. Citations are the validated word spans.
"""
from __future__ import annotations
import json
import logging
import re
import numpy as np
from typing import Iterator, Sequence

from pdfi.config import Settings, get_settings
from pdfi.models import Word
from pdfi.retrieval import Hit, HybridRetriever

from .llm import LLM
from .prompts import build_messages, context_budget_chars, sent_hits
from .stream_parser import JsonAnswerStream
from .types import REFUSAL, Final, QAResult, Reset, Token, ValidatedEvidence
from .validator import answer_problem, question_gap, unsupported_numbers, validate_quote

MAX_EVIDENCE = 5         # quote entries read from the model (each is verified on its own)
MIN_PREFIX_WORDS = 8     # words buffered and checked before the first token is shown
_ID = re.compile(r"c?0*(\d+)")
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|\u2026)\s*")


def normalize_chunk_id(raw: object) -> str:
    """'c3', '[c00003]', 'C00003' -> 'c00003'. Only the id's spelling is normalized."""
    s = str(raw).strip().strip("[]()<>'\" ").lower()
    m = _ID.fullmatch(s)
    return f"c{int(m.group(1)):05d}" if m else s


def _safe_prefix(text: str) -> str:
    """Longest prefix ending at whitespace, so numbers/words are never cut in half."""
    for i in range(len(text) - 1, -1, -1):
        if text[i].isspace():
            return text[:i + 1]
    return ""


class Answerer:
    def __init__(self, words: Sequence[Word], retriever: HybridRetriever, llm: LLM,
                 s: Settings | None = None, logger: logging.Logger | None = None):
        self.words, self.retriever, self.llm = words, retriever, llm
        self.s = s or get_settings()
        self.log = logger

    # ---- helpers ----
    def _note(self, msg: str, *args) -> None:
        if self.log:
            self.log.info(msg, *args)

    def _refuse(self, question: str, reason: str, hits: Sequence[Hit], raw: str,
                evidence: Sequence[ValidatedEvidence] = ()) -> Final:
        self._note("answer REFUSED q=%r reason=%s raw=%r", question, reason, raw[:600])
        return Final(QAResult(question, REFUSAL, True, reason, list(evidence),
                              [h.chunk.chunk_id for h in hits], raw))

    def _validate(self, entries: list, hits: Sequence[Hit]) -> list[ValidatedEvidence]:
        by_id = {h.chunk.chunk_id: h.chunk for h in hits}
        valid: list[ValidatedEvidence] = []
        for e in entries[:MAX_EVIDENCE]:
            if not isinstance(e, dict):
                continue
            cid, quote = normalize_chunk_id(e.get("chunk_id", "")), str(e.get("quote", ""))
            # "first part ... last part": each part must itself be a verbatim quote
            for part in [p for p in _ELLIPSIS.split(quote) if p.strip()] or [quote]:
                chunk = by_id.get(cid)
                ev = validate_quote(part, chunk, self.words) if chunk else None
                if ev is None:
                    # Small models often name the wrong chunk but quote correctly. The quote is still
                    # checked word for word against the document, so try the other retrieved chunks.
                    for h in hits:
                        if h.chunk.chunk_id != cid:
                            ev = validate_quote(part, h.chunk, self.words)
                            if ev:
                                self._note("evidence re-attributed %s -> %s", cid, h.chunk.chunk_id)
                                break
                self._note("evidence chunk=%s ok=%s method=%s quote=%r", cid, bool(ev),
                           ev.method if ev else "-", part[:200])
                if ev and all(ev.span != v.span for v in valid):
                    valid.append(ev)
        return valid

    def _semantic(self, evidence: Sequence[ValidatedEvidence]):
        """similarity(answer) -> best cosine between the answer and the quotes (0 if no embedder)."""
        embedder = getattr(self.retriever, "embedder", None)
        texts = [e.text for e in evidence] + [" ".join(e.text for e in evidence)]
        cache: dict[str, float] = {}

        def sim(answer: str) -> float:
            if answer in cache or embedder is None:
                return cache.get(answer, 0.0)
            try:
                v = np.asarray(embedder.embed_documents([answer] + texts), dtype=np.float32)
                v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
                cache[answer] = float(np.max(v[1:] @ v[0]))
            except Exception:                         # a failing embedder never loosens validation
                cache[answer] = 0.0
            return cache[answer]
        return sim

    # ---- public API ----
    def stream(self, question: str, context: str = "") -> Iterator[Token | Reset | Final]:
        """Yield Token pieces of the *validated* answer, then one Final. If a check fails after
        some text was shown, Final carries the refusal and the UI must replace the text. If the
        first attempt is refused and a wider retrieval finds new passages, a Reset is yielded (when
        text was already shown) and a second attempt streams; both are fully validated."""
        q = question.strip()
        rq = f"{context} {q}".strip() if context else q      # retrieval-only context (follow-ups)
        first = self.retriever.retrieve(rq) if q else None
        hits = first.hits if first else []
        intent = first.plan.intent if first else "general"
        final, shown = None, False
        for ev in self._attempt(q, hits, intent, retry=False):
            if isinstance(ev, Token):
                shown = True
                yield ev
            else:
                final = ev
        if not q or not final.result.refused or not self.s.fallback_retry:
            yield final
            return

        second = self.retriever.retrieve(rq, deep=True, previous=first.candidates)
        tried = {h.chunk.chunk_id for h in hits}
        fresh = [h.chunk.chunk_id for h in second.hits if h.chunk.chunk_id not in tried]
        if not fresh:                                    # nothing new to read: a retry cannot help
            self._note("fallback skipped q=%r reason=%s: no new passages", q, final.result.reason)
            yield final
            return
        self._note("fallback q=%r first_reason=%s new_chunks=%s", q, final.result.reason, fresh)
        if shown:
            yield Reset()
        for ev in self._attempt(q, second.hits, intent, retry=True):
            yield ev

    def _attempt(self, q: str, hits: Sequence[Hit], intent: str, retry: bool) -> Iterator[Token | Final]:
        """One retrieve-free generate+validate pass over `hits`."""
        if not hits:
            yield self._refuse(q, "no_hits", hits, "")
            return
        words = self.words
        hits = sent_hits(hits, words, context_budget_chars(self.s))
        self._note("question q=%r retry=%s chunks=%s", q, retry, [h.chunk.chunk_id for h in hits])

        parser, evidence, emitted, raw, prefix_ok = JsonAnswerStream(), None, 0, "", False
        sem = None
        gen = self.llm.stream(build_messages(q, hits, words, self.s, intent, retry))
        try:
            for delta in gen:
                raw += delta
                parser.feed(delta)
                if parser.order != "evidence_first":
                    continue                              # undecided, or wrong order: buffer
                if evidence is None:
                    entries = parser.evidence()
                    if entries is None:
                        yield self._refuse(q, "bad_json", hits, raw)
                        return
                    evidence = self._validate(entries, hits)
                    if not evidence:
                        yield self._refuse(q, "no_valid_quote", hits, raw)
                        return
                    sem = self._semantic(evidence)
                    gap = question_gap(q, evidence, sem)
                    if gap:
                        yield self._refuse(q, gap, hits, raw, evidence)
                        return
                text, complete = parser.answer()
                safe = text if complete else _safe_prefix(text)
                if not prefix_ok:
                    if not complete and len(safe.split()) < MIN_PREFIX_WORDS:
                        continue                          # keep buffering: nothing is shown yet
                    problem = answer_problem(safe, evidence, q, sem, partial=not complete)
                    if problem:
                        yield self._refuse(q, problem, hits, raw, evidence)
                        return
                    prefix_ok = True
                new = safe[emitted:]
                if new:
                    if unsupported_numbers(new, evidence):
                        yield self._refuse(q, "number_mismatch", hits, raw, evidence)
                        return
                    emitted = len(safe)
                    yield Token(new)
        finally:
            gen.close()                                   # stops generation early on refusal

        if evidence is not None:                          # normal path: flush the tail
            text, _ = parser.answer()
            rest = text[emitted:]
            if rest:
                if unsupported_numbers(rest, evidence):
                    yield self._refuse(q, "number_mismatch", hits, raw, evidence)
                    return
                yield Token(rest)
            answer = text.strip()
            problem = answer_problem(answer, evidence, q, sem) if answer else None
            if problem:                                   # whole answer failed; UI replaces shown text
                yield self._refuse(q, problem, hits, raw, evidence)
                return
        else:                                             # answer-first or no marker: parse whole
            try:
                obj = json.loads(raw)
                entries, answer = obj.get("evidence", []), str(obj.get("answer", "")).strip()
                if not isinstance(entries, list):
                    raise ValueError
            except (ValueError, AttributeError):
                yield self._refuse(q, "bad_json", hits, raw)
                return
            evidence = self._validate(entries, hits)
            if not evidence:
                yield self._refuse(q, "no_valid_quote", hits, raw)
                return
            sem = self._semantic(evidence)
            gap = question_gap(q, evidence, sem)
            if gap:
                yield self._refuse(q, gap, hits, raw, evidence)
                return
            problem = answer_problem(answer, evidence, q, sem) if answer else None
            if problem:
                yield self._refuse(q, problem, hits, raw, evidence)
                return
            if answer:
                yield Token(answer)

        if not answer:
            yield self._refuse(q, "empty_answer", hits, raw, evidence)
            return
        self._note("answer OK q=%r evidence=%s", q, [(e.chunk_id, e.span.start, e.span.end, e.method) for e in evidence])
        yield Final(QAResult(q, answer, False, "ok", evidence, [h.chunk.chunk_id for h in hits], raw))

    def answer(self, question: str) -> QAResult:
        final = None
        for ev in self.stream(question):
            if isinstance(ev, Final):
                final = ev
        return final.result
