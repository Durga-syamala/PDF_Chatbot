
"""Persistent storage for per-document evaluation datasets."""

from __future__ import annotations

import re
from pathlib import Path

from pdfi.evaluation.dataset import EvalCase, load_dataset, save_dataset


def dataset_path(data_dir: str | Path, content_hash: str) -> Path:
    """Return the dataset path for a document's extracted-content hash."""
    if not re.fullmatch(r"[a-fA-F0-9]{64}", content_hash):
        raise ValueError("content_hash must be a 64-character SHA-256 hash")

    return (
        Path(data_dir)
        / "evaluation"
        / "datasets"
        / f"{content_hash.lower()}.jsonl"
    )


def load_cached_dataset(
    data_dir: str | Path,
    content_hash: str,
) -> list[EvalCase] | None:
    """Load an existing dataset, or return None if it does not exist."""
    path = dataset_path(data_dir, content_hash)

    if not path.is_file():
        return None

    return load_dataset(path)


def save_cached_dataset(
    data_dir: str | Path,
    content_hash: str,
    cases: list[EvalCase],
) -> Path:
    """Save a dataset for a document, using an atomic file replacement."""
    path = dataset_path(data_dir, content_hash)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    try:
        save_dataset(temporary_path, cases)
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return path
