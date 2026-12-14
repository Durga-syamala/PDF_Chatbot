# PDF Intelligence – Architecture

## Layering (imports flow downward only)

```
app.py
  └─ ui            (Streamlit; imports ONLY services)
       └─ services (facade: ingest, ask, summarize, highlight, export)
            ├─ qa ── retrieval ── indexing ── extraction
            ├─ citations ── highlight
            └─ config, models, utils   (leaf-ish: models & utils import no pdfi package)
```

Enforced by `tests/test_architecture.py`.

Multi-user: `pdfi/database` (SQLAlchemy models/engine, leaf package) backs `services/auth_service.py`
(argon2 hashes, hashed server-side session tokens). `services/user_scope.user_settings(user_id)` points
`data_dir` at `data/users/<user_id>/`; the app, dashboards and scripts all use it, so one user's runtime layout
below lives under their own folder.

## Core invariants
1. **Coordinates**: PDF points, top-left origin, original 1-based page numbers, in the *displayed* (rotated) page space. Rotation is applied once, at ingestion (`extraction/native.py`). OCR px -> pt via `pt = px * 72 / dpi` (`models/geometry.py`).
2. **Word is atomic**: `Word{text, bbox, page, block, line, word_no, source, conf}`. Native, OCR and table words share one type.
3. **Chunks/citations are word-index ranges** (`WordRange`, half-open, into the document's global word list), never strings.
4. **Evidence-only Q&A**: LLM returns `{quote, chunk_id}`. Validator checks the quote exists (normalized, word-level) inside that chunk's range. Failure -> "The document does not contain sufficient supporting information."
5. **Exact highlighting**: validated quote -> sentence/table-row `WordRange` -> word bboxes merged per line -> drawn on a page-preview image only. No annotated-PDF export or download. Citations come only from validated quotes mapped to word spans.
6. **Memory**: one page at a time; pixmaps are freed immediately; one OCR worker.
7. **Resumable**: `progress.json` is written after every page (byte offset into `words.jsonl`); an interrupted upload resumes from the last finished page. A completed document is never reprocessed (same sha256).
8. **Stats shown**: Pages, Tables, Images only. OCR use is logged, never displayed.

## Pipeline

Ingest: upload -> sha256 -> `data/documents/<sha256>/` -> validate (size, page limit, password) -> per page: native words (PyMuPDF) -> if fewer than 5 words, OCR (Tesseract, 200 DPI, retry at 300 if confidence < 60, blank pages skipped) -> tables (pdfplumber) -> image count -> checkpoint + progress callback -> chunk -> embed (nomic via Ollama) -> BM25 + FAISS.

Ask: question (answered independently) -> BM25 top-k + FAISS top-k -> RRF fusion -> keyword-overlap rerank -> top 3 chunks -> prompt with chunk ids -> LLM JSON -> validate quote -> citation range -> page + highlight.

## Runtime layout
Per user (`<user-id>` from the login database); `data/auth.db` and `data/auth_audit.log` sit beside `data/users/`.
```
data/users/<user-id>/documents/<sha256>/
  original.pdf  meta.json  progress.json  words.jsonl  processing.log
  tables.jsonl  chunks.json  embeddings.npy  embeddings.meta.json  faiss.index  bm25.json
  chat_history.jsonl
```

## Package responsibilities
| Package | Role | Phase |
|---|---|---|
| config | settings, paths, Ollama/Tesseract validation | 2 |
| models | dataclasses/contracts | 1 |
| extraction | native text, OCR, tables, images | 3–5 |
| indexing | chunking, embeddings, FAISS/BM25 stores | 6–7 |
| retrieval | hybrid search + RRF | 8 |
| qa | prompt, LLM client, validator, summary | 9 |
| citations | quote -> range -> pages/bboxes | 10 |
| highlight | annotate PDF, render page | 11 |
| services | facade for UI | 4–12 |
| ui | Streamlit | 12 |
| utils | hashing, logging | any |
| database | SQLAlchemy models/engine for accounts and sessions (leaf) | multi-user |

## Decisions
- JSONL for words (streamable, page-at-a-time writes); `.npy` + FAISS `IndexFlatIP` on normalized vectors (small corpora, CPU, exact).
- Chunks: sentence-aware text chunks (180 words, 30 overlap, whole sentences, never crossing a table, bare page numbers excluded) + one chunk per table row (header kept as context metadata outside the verbatim range). Sentence boundaries: ". ? !" followed by a capital, with abbreviation, initial, list-marker and decimal guards; a block change is a boundary. Over-long unpunctuated text is split into pieces of at most 80 words.
- Table words are pulled out of the text stream and re-emitted row by row (`source="table"`), so each row is one contiguous word range and a row citation highlights exactly that row. Tables are detected from ruled lines only (pdfplumber); scanned pages are not table-scanned. Images: distinct embedded images >= 20 px per side; OCR (scan) pages count 0.
- Embeddings: Ollama `/api/embed` (batched, default 8 chunks) with nomic task prefixes (`search_document:` / `search_query:`); vectors L2-normalized float32. Written batch by batch into a memmap with a `done` counter, so an interrupted embed resumes; `embeddings.meta.json` holds a hash of model + every chunk's retrieval text, so changed text or model re-embeds. FAISS index is serialized to bytes (avoids Windows path issues) and rebuilt if missing or inconsistent.
- Retrieval: BM25 (`rank_bm25.BM25Plus`, delta=0) over each chunk's retrieval text (table rows carry their header) and FAISS dense search each return top 8; fused with RRF (k=60); reranked by `0.5 * keyword overlap + 0.5 * rrf/best` (query terms minus stopwords, numbers weigh double); the top 3 go to the LLM. Every query, with candidate ids/ranks/scores, is written to `processing.log`.
- Q&A (`pdfi/qa`): the model (qwen2.5:1.5b, temperature 0, 2048 ctx, JSON-schema output) returns `{"evidence": [{chunk_id, quote}], "answer"}` with evidence generated first. Quotes are validated against the claimed chunk (normalized exact match; otherwise strict fuzzy: quotes of 5+ tokens, >= 92 % tokens, tight span; minimum 3 tokens unless the quote is the whole chunk). The validated span is computed from the document's words, so citations never come from LLM text. Only then does the answer stream: the first 8 words are held and checked, every later piece is number-checked, and the full answer is checked again at the end. Checks: every number in the answer is in the quotes (digits match spelled-out numbers in the evidence); the answer is supported by the quotes (>= 50 % of content terms) and is not a "not in the context" statement. Any failure -> the refusal sentence; if text was already shown, the final result replaces it. Number words in an *answer* are not checked, and a correct answer may be refused (conservative by design). Every question, raw model output and decision is in `processing.log`.
- Citations (`pdfi/citations`): built only from validated evidence spans, never LLM text. A table-row chunk cites the whole row (one rectangle per page); a text chunk cites the sentence(s) the quote touches (stored sentence spans), or exactly the quoted words if it touches more than 3 sentences. Touching/overlapping sentence ranges merge; rows never merge. Rectangles are the union of word boxes per (block, line), in displayed-page points. Labels: "Page 12", "Page 3–4" (cross-page), "Page 14 table row"; summary "Evidence found on: Page 12, Page 14 table row". A refused answer has no citations. Citations are saved with the chat as dicts and re-verified against the words on load (text and pages must still match).
- Highlighting (`pdfi/highlight`): preview only. `render_page_preview` renders one page to in-memory PNG bytes (110 dpi, capped at 1600 px) and composites translucent rectangles (citation rects +1 pt) for the requested page only; the PDF is never written to, annotated or exported, and the file is closed afterwards. `build_steps` turns the citations into ordered (citation, page) steps for the previous/next buttons; each step paints only its own citation on its own page. Tests compare highlighted and plain renders pixel by pixel: nothing changes outside the rectangles, and every word outside the cited range is untouched (native, table, OCR and all four rotations).
- Ollama via `httpx` (no extra SDK); qwen2.5:1.5b gets small contexts (top 3 chunks) and JSON output.

## services API (the only thing the UI calls)
`document_service`: `open_document`, `delete_document`, `list_documents`, `ask`, `summarize`. One document is active at a time; replacing it clears the chat view; every document keeps its own `chat_history.jsonl`.

## Configuration
`.env` (see `.env.example`): TESSERACT_CMD, OLLAMA_HOST, LLM_MODEL, EMBED_MODEL, DATA_DIR, OCR_DPI, OCR_LANG. Limits: PAGE_WARN (50), PAGE_LIMIT (200), MAX_FILE_MB (50), MIN_FREE_GB (2).

## Phase 12: services and Streamlit UI

- `pdfi/services/document_service.py` is the only API the UI calls: `health`, `ingest`, `open_document`,
  `list_documents`, `delete_document`, `ask` (streams `AnswerPiece`s then one `AnswerDone`), `summarize`,
  `clear_chat`, `source_preview`. The UI imports `pdfi.services` only (enforced by `test_architecture.py`).
- Per document: `original.pdf`, `meta.json` (`complete` flag), `chat_history.jsonl` next to the extraction and
  index files. A complete document is never reprocessed; an interrupted one resumes from its checkpoint.
- Chat history stores citations as dicts and re-verifies them against the document words on load.
- UI: sidebar (status, upload and progress, Previous PDFs with Open/Delete), one chat column (Pages/Tables/Images
  chips, streamed answers, "Evidence found on:" buttons, Copy, Summarize, Clear chat), and an `st.dialog` source
  preview with Prev/Next and a zoom-to-highlight toggle. A refused answer replaces any text already streamed.
- Summaries use up to 4 evenly spaced excerpts and carry no citations.

## Phase 13: integration tests

`tests/test_integration.py` drives `DocumentService` with real PDFs (text, ruled table, scanned page, rotated page),
a fake embedder and a scripted LLM: exact-sentence highlight pixels, table-row and OCR citations, refusals
(invented quote, wrong number), question independence, restart without re-extract/re-embed, resume after a failed
embed, per-document chats and delete, tampered history, PDF bytes unchanged. `tests/test_ui.py` adds AppTest flows
(clear chat, refusal, Ollama down). `tests/test_integration_live.py` (marker `live`) uses the real models.

## Phase 15: accounts, providers, operations

- Auth: argon2 passwords, SHA-256-hashed server-side session tokens (12 h), lockout after 5 failures / 15 min,
  change password / delete account (also deletes the user's files), audit log with user ids only.
- LLM provider: `LLM_PROVIDER` ollama | groq (`qa/llm.py`), switchable per service from the sidebar.
- Follow-ups: `qa/followup.py` widens retrieval with the previous question; prompts and validation never see it.
- Ops: `run.ps1`, `.github/workflows/tests.yml` (offline suite), `scripts/run_eval.py --min metric=value` as a gate.

## Phase 14: optimization and docs

- Models stay loaded (`keep_alive` 30m on chat and embed calls), so only the first question after idle pays a load.
- Answer validation re-attributes a quote to the retrieved chunk that really contains it when the model names the
  wrong chunk id (the quote is still verified word for word). Quotes found only in non-retrieved chunks are refused.
- Measured on this CPU (12-page dense PDF): ingest about 15-19 s (mostly embedding), retrieval 0.1-2.5 s, answer
  about 12-17 s, dominated by the 1.5B model reading 3 passages. `README.md` documents setup, use and limits.
