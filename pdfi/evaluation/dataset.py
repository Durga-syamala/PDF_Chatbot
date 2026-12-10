"""Evaluation dataset: one JSON object per line.

{"id": "q1", "question": "...", "answerable": true,
 "gold": ["verbatim snippet that proves the answer", ...],   # relevance labels (answerable only)
 "answer_contains": ["30 days"]}                              # optional: terms a correct answer must hold
An unanswerable case (answerable=false) must be refused; it has no gold.
"""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    answerable: bool = True
    gold: tuple[str, ...] = ()
    answer_contains: tuple[str, ...] = ()


def load_dataset(path: Path) -> list[EvalCase]:
    cases, seen = [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            d = json.loads(line)
            case = EvalCase(str(d["id"]), str(d["question"]).strip(), bool(d.get("answerable", True)),
                            tuple(d.get("gold", ())), tuple(d.get("answer_contains", ())))
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{path}:{n}: invalid case ({e})") from None
        if not case.question:
            raise ValueError(f"{path}:{n}: empty question")
        if case.answerable and not case.gold:
            raise ValueError(f"{path}:{n}: answerable case {case.id!r} needs at least one gold snippet")
        if case.id in seen:
            raise ValueError(f"{path}:{n}: duplicate id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    return cases


def save_dataset(path: Path, cases: list[EvalCase]) -> None:
    Path(path).write_text("\n".join(json.dumps(asdict(c), ensure_ascii=False) for c in cases) + "\n",
                          encoding="utf-8")
