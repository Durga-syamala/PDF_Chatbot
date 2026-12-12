
import pytest

from pdfi.evaluation.dataset import EvalCase
from pdfi.evaluation.storage import (
    dataset_path,
    load_cached_dataset,
    save_cached_dataset,
)


HASH = "a" * 64


def test_dataset_path_uses_content_hash(tmp_path):
    path = dataset_path(tmp_path, HASH)

    assert path.name == f"{HASH}.jsonl"
    assert path.parent.name == "datasets"


def test_save_and_load_dataset(tmp_path):
    cases = [
        EvalCase(
            id="test_001",
            question="What is machine learning?",
            answerable=True,
            gold=("Machine learning is a type of AI.",),
            answer_contains=("a type of AI",),
        )
    ]

    saved_path = save_cached_dataset(tmp_path, HASH, cases)
    loaded_cases = load_cached_dataset(tmp_path, HASH)

    assert saved_path.exists()
    assert loaded_cases == cases


def test_missing_dataset_returns_none(tmp_path):
    assert load_cached_dataset(tmp_path, HASH) is None


def test_invalid_hash_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        dataset_path(tmp_path, "invalid-hash")


def test_same_hash_reuses_same_path(tmp_path):
    first = dataset_path(tmp_path, HASH)
    second = dataset_path(tmp_path, HASH)

    assert first == second
