"""Benchmark a stored document: python scripts/run_eval.py --user <user-id> <sha256-prefix> <dataset.jsonl> [--answers]
    [--min hit_rate=0.8 --min context_recall=0.7 ...]   exit code 1 when a metric is below its minimum
Retrieval metrics need Ollama for query embeddings; --answers also runs the LLM (slow on CPU).
Reports go to data/eval_reports/. Nothing is downloaded."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdfi.services import user_settings                                 # noqa: E402
from pdfi.evaluation.metrics import check_thresholds                      # noqa: E402
from pdfi.evaluation import load_dataset, run_evaluation, save_report, to_markdown   # noqa: E402
from pdfi.extraction import load_tables, load_words                      # noqa: E402
from pdfi.indexing import CHUNKS_FILE, OllamaEmbedder, build_chunks, load_chunks, save_chunks   # noqa: E402
from pdfi.qa import Answerer, OllamaLLM                                  # noqa: E402
from pdfi.retrieval import build_retriever                               # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[0] != "--user":
        print(__doc__)
        return 2
    s = user_settings(argv[1])
    argv = argv[2:]
    minimums = {}
    while "--min" in argv:
        i = argv.index("--min")
        name, _, val = argv[i + 1].partition("=")
        minimums[name] = float(val)
        del argv[i:i + 2]
    if len(argv) < 2:
        print(__doc__)
        return 2
    matches = [d for d in s.documents_dir.iterdir() if d.name.startswith(argv[0])]
    if len(matches) != 1:
        print(f"Expected exactly one document matching {argv[0]!r}, found {len(matches)}.")
        return 2
    d = matches[0]
    words = load_words(d / "words.jsonl")
    chunks = load_chunks(d / CHUNKS_FILE, s.chunk_words, s.chunk_overlap, len(words)) or \
        build_chunks(words, load_tables(d / "tables.jsonl"), s.chunk_words, s.chunk_overlap)
    retriever = build_retriever(words, chunks, d, OllamaEmbedder(s), s)
    answerer = Answerer(words, retriever, OllamaLLM(s), s) if "--answers" in argv else None
    results, summary = run_evaluation(load_dataset(Path(argv[1])), retriever, words, answerer)
    print(to_markdown(summary, results))
    print("Saved:", save_report(s.data_dir / "eval_reports", summary, results, d.name[:8]))
    failures = check_thresholds(summary, minimums)
    for f in failures:
        print("FAIL", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
