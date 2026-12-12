
import json
from types import SimpleNamespace

from pdfi.evaluation.dataset import EvalCase
from pdfi.evaluation.storage import save_cached_dataset
import pdfi.services.document_service as document_service


CONTENT_HASH = "b" * 64


def make_service(tmp_path):
    document_dir = tmp_path / "document"
    document_dir.mkdir()

    (document_dir / "meta.json").write_text(
        json.dumps({"content_hash": CONTENT_HASH}),
        encoding="utf-8",
    )

    doc = SimpleNamespace(
        dir=document_dir,
        words=[],
        chunks=[],
        llm=object(),
    )

    service = document_service.DocumentService.__new__(
        document_service.DocumentService
    )
    service.s = SimpleNamespace(data_dir=tmp_path)
    service._open_doc = lambda sha: doc

    return service


def test_service_reuses_cached_dataset(tmp_path, monkeypatch):
    service = make_service(tmp_path)

    expected = [
        EvalCase(
            id="cached_001",
            question="What is the refund period?",
            gold=("Refunds are accepted within 30 days.",),
        )
    ]

    save_cached_dataset(tmp_path, CONTENT_HASH, expected)

    def unexpected_generation(*args, **kwargs):
        raise AssertionError("Generator should not run for cached data")

    monkeypatch.setattr(
        document_service,
        "generate_dataset",
        unexpected_generation,
    )

    result = service.get_or_generate_evaluation_dataset("document-1")

    assert result == expected


def test_service_generates_and_saves_missing_dataset(tmp_path, monkeypatch):
    service = make_service(tmp_path)

    expected = [
        EvalCase(
            id="generated_0001",
            question="What is the refund period?",
            gold=("Refunds are accepted within 30 days.",),
        )
    ]

    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        return expected

    monkeypatch.setattr(
        document_service,
        "generate_dataset",
        fake_generate,
    )

    result = service.get_or_generate_evaluation_dataset("document-1")

    assert result == expected
    assert len(calls) == 1

    saved = service.get_or_generate_evaluation_dataset("document-1")
    assert saved == expected
    assert len(calls) == 1


def test_force_regenerate_bypasses_cache(tmp_path, monkeypatch):
    service = make_service(tmp_path)

    old_cases = [
        EvalCase(
            id="old_001",
            question="Old question?",
            gold=("Old source evidence.",),
        )
    ]

    new_cases = [
        EvalCase(
            id="generated_0001",
            question="New question?",
            gold=("New source evidence.",),
        )
    ]

    save_cached_dataset(tmp_path, CONTENT_HASH, old_cases)

    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        return new_cases

    monkeypatch.setattr(
        document_service,
        "generate_dataset",
        fake_generate,
    )

    result = service.get_or_generate_evaluation_dataset(
        "document-1",
        force_regenerate=True,
    )

    assert result == new_cases
    assert len(calls) == 1

    saved = service.get_or_generate_evaluation_dataset("document-1")
    assert saved == new_cases
    assert len(calls) == 1
