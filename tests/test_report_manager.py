
import json

import pytest

from pdfi.evaluation.report_manager import (
    list_reports,
    load_report,
    compare_reports,
)


def test_list_reports_returns_json_reports(tmp_path):
    report_dir = tmp_path / "reports"
    report_dir.mkdir()

    (report_dir / "eval-1.json").write_text(
        json.dumps({"summary": {"hit_rate": 0.8}, "results": []}),
        encoding="utf-8",
    )
    (report_dir / "eval-1.md").write_text("# Report", encoding="utf-8")

    reports = list_reports(report_dir)

    assert len(reports) == 1
    assert reports[0].name == "eval-1.json"


def test_list_reports_missing_directory(tmp_path):
    reports = list_reports(tmp_path / "missing")

    assert reports == []


def test_load_report_reads_json(tmp_path):
    report_path = tmp_path / "eval.json"
    expected = {"summary": {"hit_rate": 0.9}, "results": []}
    report_path.write_text(json.dumps(expected), encoding="utf-8")

    report = load_report(report_path)

    assert report == expected


def test_load_report_invalid_json(tmp_path):
    report_path = tmp_path / "invalid.json"
    report_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError):
        load_report(report_path)


def test_compare_reports_calculates_metric_changes():
    old = {"summary": {"hit_rate": 0.7, "mrr": 0.6}}
    new = {"summary": {"hit_rate": 0.9, "mrr": 0.5}}

    comparison = compare_reports(old, new)

    assert comparison["hit_rate"]["change"] == pytest.approx(0.2)
    assert comparison["mrr"]["change"] == pytest.approx(-0.1)
