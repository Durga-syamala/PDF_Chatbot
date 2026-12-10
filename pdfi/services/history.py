"""chat_history.jsonl: one JSON line per message. Citations are re-verified against the
document's words on load, so a stale or edited citation is dropped, never highlighted."""
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Sequence

from pdfi.citations import citation_set_from_dicts
from pdfi.models import Word

from .types import ChatMessage, SourceLink

HISTORY_FILE = "chat_history.jsonl"


def _links(cset) -> tuple[SourceLink, ...]:
    return tuple(SourceLink(l.label, 0) for l in cset.links)


def append(doc_dir: Path, messages: Sequence[ChatMessage]) -> None:
    with open(doc_dir / HISTORY_FILE, "a", encoding="utf-8") as f:
        for m in messages:
            f.write(json.dumps({"role": m.role, "text": m.text, "kind": m.kind, "refused": m.refused,
                                "reason": m.reason, "citations": m.citations, "ts": time.time()},
                               ensure_ascii=False) + "\n")


def clear(doc_dir: Path) -> None:
    (doc_dir / HISTORY_FILE).unlink(missing_ok=True)


def load(doc_dir: Path, words: Sequence[Word], attach) -> list[ChatMessage]:
    """`attach(message, citation_set)` fills links/summary/_set on a restored assistant message."""
    path = doc_dir / HISTORY_FILE
    out: list[ChatMessage] = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
            m = ChatMessage(role=d["role"], text=d["text"], kind=d.get("kind", "answer"),
                            refused=bool(d.get("refused")), reason=d.get("reason", ""))
        except (ValueError, KeyError, TypeError):
            continue
        if m.role == "assistant" and d.get("citations") and not m.refused:
            cset = citation_set_from_dicts(d["citations"], words)
            attach(m, cset)
        out.append(m)
    return out
