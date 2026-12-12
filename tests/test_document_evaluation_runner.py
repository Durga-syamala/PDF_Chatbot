
from pathlib import Path
from types import SimpleNamespace

import pdfi.services.document_service as document_service


def make_service(tmp_path):
    doc = SimpleNamespace(
        retriever=object(),
        words=["sample"],
        answerer=object(),
    )

    service = document_service.DocumentService.__new__(
        document_service.DocumentService
    )

    service.s = SimpleNamespace(data_dir=tmp_path)
    service._open_doc = lambda sha: doc
    service.get_or_generate_evaluation_dataset = (
        lambda sha, max_questions=20, force_regenerate=False: ["case-1"]
    )

    return service, doc


def test_evaluate_document_runs_pipeline_and_saves_report(
    tmp_path, monkeypatch
):
    service, doc = make_service(tmp_path)

    expected_results = ["result-1"]
    expected_summary = {"cases": 1, "hit_rate": 1.0}
    calls = {}

    def fake_run_evaluation(**kwargs):
        calls["evaluation"] = kwargs
        return expected_results, expected_summary

    def fake_save_report(**kwargs):
        calls["report"] = kwargs
        return tmp_path / "evaluation-test.json"

    monkeypatch.setattr(
        document_service,
        "run_evaluation",
        fake_run_evaluation,
    )
    monkeypatch.setattr(
        document_service,
        "save_report",
        fake_save_report,
    )

    result = service.evaluate_document("document-1")

    assert result["document_sha"] == "document-1"
    assert result["cases"] == 1
    assert result["summary"] == expected_summary
    assert result["results"] == expected_results
    assert result["report_path"] == tmp_path / "evaluation-test.json"

    assert calls["evaluation"]["retriever"] is doc.retriever
    assert calls["evaluation"]["words"] is doc.words
    assert calls["evaluation"]["answerer"] is doc.answerer

    assert calls["report"]["summary"] == expected_summary
    assert calls["report"]["results"] == expected_results
    assert calls["report"]["name"] == "evaluation"
    assert calls["report"]["dir_"] == (
        tmp_path / "evaluation" / "reports" / "document-1"
    )


def test_evaluate_document_passes_force_regenerate(tmp_path, monkeypatch):
    service, _ = make_service(tmp_path)

    dataset_calls = []

    def fake_dataset(
        sha,
        max_questions=20,
        force_regenerate=False,
    ):
        dataset_calls.append((sha, max_questions, force_regenerate))
        return ["case-1"]

    service.get_or_generate_evaluation_dataset = fake_dataset

    monkeypatch.setattr(
        document_service,
        "run_evaluation",
        lambda **kwargs: ([], {"cases": 1}),
    )
    monkeypatch.setattr(
        document_service,
        "save_report",
        lambda **kwargs: tmp_path / "report.json",
    )

    service.evaluate_document(
        "document-1",
        max_questions=5,
        force_regenerate=True,
    )

    assert dataset_calls == [("document-1", 5, True)]


def test_evaluate_document_passes_progress_callback(tmp_path, monkeypatch):
    service, _ = make_service(tmp_path)

    progress_calls = []

    def progress(current, total):
        progress_calls.append((current, total))

    captured = {}

    def fake_run_evaluation(**kwargs):
        captured.update(kwargs)
        return [], {"cases": 1}

    monkeypatch.setattr(
        document_service,
        "run_evaluation",
        fake_run_evaluation,
    )
    monkeypatch.setattr(
        document_service,
        "save_report",
        lambda **kwargs: tmp_path / "report.json",
    )

    service.evaluate_document("document-1", progress=progress)

    assert captured["progress"] is progress
