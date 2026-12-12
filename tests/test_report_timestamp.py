
from pdfi.evaluation.report import save_report


def test_save_report_creates_unique_files_in_same_second(tmp_path, monkeypatch):
    import pdfi.evaluation.report as report_module

    monkeypatch.setattr(
        report_module.time,
        "strftime",
        lambda *_: "20261212-120000",
    )
    monkeypatch.setattr(
        report_module.time,
        "time_ns",
        iter([100000001, 100000002]).__next__,
    )
    summary = {
    "cases": 1,
    "answerable": 1,
    "unanswerable": 0,
    }

    first = save_report(tmp_path, summary, [], name="evaluation")
    second = save_report(tmp_path, summary, [], name="evaluation")

    assert first != second
    assert first.exists()
    assert second.exists()
    assert first.with_suffix(".md").exists()
    assert second.with_suffix(".md").exists()
