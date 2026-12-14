
# PDF Intelligence chatbot

Ask questions about a PDF (DOCX, HTML and Markdown uploads are converted to PDF first). Everything runs on your computer: PyMuPDF and pdfplumber read the text and tables,
Tesseract OCRs scanned pages, Ollama runs the models, FAISS and BM25 find the right passages. Every answer is
checked against the document and shows the pages it came from; clicking a page opens a preview with only the
supporting sentence (or table row) highlighted.

## Setup (Windows)

1. Install Ollama and Tesseract. Keep models on D: (`OLLAMA_MODELS=D:\ollama\models`), then
   `ollama pull qwen2.5:1.5b` and `ollama pull nomic-embed-text`. Models are never downloaded automatically.
   `scripts\check_env.py` checks your hardware and recommends a model (for 8 GB RAM without a GPU:
   `ollama pull qwen2.5:3b`, then `LLM_MODEL=qwen2.5:3b` in `.env`; 16 GB+ RAM with a 6 GB+ GPU: `qwen2.5:7b`).
2. In this folder:
   ```
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   copy .env.example .env      # then edit the paths
   .venv\Scripts\python scripts\check_env.py
   .venv\Scripts\python init_database.py     # creates the login database (data/auth.db)
   .venv\Scripts\streamlit run app.py
   ```

`.\run.ps1` does all of the above in one step (add `-Dashboards` to also start the two dashboards on ports 8502/8503).

`.env` keys: `TESSERACT_CMD`, `OLLAMA_HOST`, `LLM_MODEL`, `EMBED_MODEL`, `DATA_DIR`, `OCR_DPI` (200), `OCR_LANG` (eng),
`LLM_PROVIDER` (`ollama` default, or `groq` with `GROQ_API_KEY` / `GROQ_MODEL`; the sidebar can switch provider; Groq
sends the retrieved passages to a hosted service, so Ollama is the fully local mode), `DATABASE_URL` (login database,
default `data/auth.db`).
Optional tuning: `TOP_K` (12 candidates per retriever), `CONTEXT_CHUNKS` (3 always sent), `ANSWER_CHUNKS` (8 max incl.
relevant extras and neighbours), `LLM_NUM_CTX` (4096), `LLM_MAX_TOKENS` (512), `QUERY_EXPANSION` / `FALLBACK_RETRY` (1).
Use forward slashes or a quoted path for `DATA_DIR`. Limits (page warning at 50, hard limit 200, file size 50 MB,
2 GB free disk) live in `pdfi/config/settings.py`.

## Accounts and data isolation

Register on first launch; each user's PDFs, indexes and chats live in `data/users/<user-id>/`. The evaluation and
monitoring dashboards also require login and show only your own documents. Documents processed before login
existed stay in `data/documents/`; move them to an account with
`python init_database.py --adopt-legacy <username>`. `scripts/run_eval.py` now needs `--user <user-id>`.

## Using it

- The sidebar status must be green before you can upload. Upload shows "Extracting" with a percentage that follows
  the real work and reaches 100 % only when the document is ready; a PDF that was processed before opens
  instantly (matched by SHA-256).
- One PDF is active at a time. **Previous PDFs** lists everything processed, with Open and Delete. Each PDF keeps
  its own chat in `data/documents/<sha256>/`, restored when you reopen it.
- Each question is answered on its own. A short follow-up ("When does it start?", "What about the penalty?") is
  searched together with your previous question, but the answer is still checked against your own wording. **Summarize** gives a short summary built
  only from the document's text. **Clear chat** wipes the chat. **Copy** copies one answer.
- "The document does not contain sufficient supporting information." means the model could not back its answer
  with a verbatim quote from the PDF. That is deliberate.

## How an answer is trusted

1. **Question understanding.** The question's intent (date, amount, who, where, why, how, list...) is detected and a
   few curated synonyms are added *for retrieval only* (the model and the checks always see your original wording).
2. **Retrieval.** BM25 and FAISS each return 12 candidates for the question and its variants; weighted RRF fuses
   them; a rerank blends keyword/synonym overlap, semantic similarity, phrase and intent signals; duplicates are
   dropped. 3 passages are always sent, up to 8 when more are relevant, plus the neighbouring passage of the best hits.
   Table rows carry their header.
3. **Generation.** The model returns 1-5 quotes (each copied word for word from one passage) and then a complete
   answer that may combine them and may use its own wording.
4. **Validation.** Every quote is checked against the document's own words (exact, or a strict fuzzy match; `a ... b`
   quotes are checked part by part). The quotes must address the question (named entities and question terms),
   every number (digits or spelled out) and every name in the answer must be in a quote, and every clause of the
   answer must be supported by the quotes (shared words/synonyms, or a paraphrase with high embedding similarity).
5. **Fallback.** If that fails, retrieval is widened (more synonyms, deeper pool, combined with the first
   candidates) and generation is retried once, only if new passages were found. Otherwise the refusal sentence is shown.

Citations are word ranges mapped to PDF coordinates, so the highlight is exactly the cited sentence or row, and they
come only from validated quotes. The PDF is never modified.

## Known limits

- qwen2.5:1.5b on CPU takes roughly 12-17 s per answer (a failed first attempt adds a second one), and sometimes picks
  the wrong passage; a validated refusal is the result, never a made-up answer. A larger local model (3B/7B)
  improves recall and wording.
- The synonym list is general-purpose; very specialised vocabulary relies on the embedding model for matching.
- Only tables with ruled lines are detected. Table highlights cover the row's text extent, not full cell widths.
- Scanned pages are OCR'd (200 dpi, retried at 300 when confidence is low); poor scans give poor text.
- Initials after words outside the built-in label list (for example "Schedule A.") can make a citation include one
  neighbouring sentence; it never drops the cited one.

## Dashboards, logs and health

- `streamlit run evaluation_dashboard.py` (evaluate a document, compare reports) and
  `streamlit run retrieval_dashboard.py` (processing overview) are separate apps with their own login.
- Auth events (register, login ok/failed/blocked, password change, account deletion) go to `data/auth_audit.log`
  with user ids only, never passwords or usernames. Per-document traces stay in `processing.log`.
- Health: the sidebar shows Ollama/Tesseract status; `scripts/check_env.py` prints it; Streamlit itself serves
  `/_stcore/health` for monitors.

## Tests

`scripts\run_eval.py ... --min hit_rate=0.8` exits 1 when a retrieval metric falls below its minimum (for CI).
`.venv\Scripts\python -m pytest -m "not live"` runs offline (fake embedder and LLM). `pytest` alone also runs the
`live` tests against real Ollama. See `docs/ARCHITECTURE.md` for the layering and design decisions. GitHub Actions (`.github/workflows/tests.yml`)
runs the offline suite on every push.
