
"""Utilities for managing historical evaluation reports."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def list_reports(report_dir: str | Path) -> list[Path]:
    """Return JSON reports ordered newest first."""
    directory = Path(report_dir)

    if not directory.is_dir():
        return []

    return sorted(
        directory.glob("*.json"),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
        reverse=True,
    )


def load_report(report_path: str | Path) -> dict[str, Any]:
    """Load and validate a JSON evaluation report."""
    path = Path(report_path)

    try:
        with path.open("r", encoding="utf-8") as file:
            report = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to load evaluation report: {path}") from exc

    if not isinstance(report, dict):
        raise ValueError("Evaluation report must contain a JSON object.")

    if not isinstance(report.get("summary"), dict):
        raise ValueError("Evaluation report must contain a summary object.")

    if not isinstance(report.get("results"), list):
        raise ValueError("Evaluation report must contain a results list.")

    return report


def compare_reports(
    old_report: dict[str, Any],
    new_report: dict[str, Any],
) -> dict[str, dict[str, float]]:
    """Compare numeric metrics between two report summaries."""
    old_summary = old_report.get("summary", {})
    new_summary = new_report.get("summary", {})

    if not isinstance(old_summary, dict) or not isinstance(new_summary, dict):
        raise ValueError("Both reports must contain summary objects.")

    comparison = {}

    for key in old_summary.keys() & new_summary.keys():
        old_value = old_summary[key]
        new_value = new_summary[key]

        if (
            isinstance(old_value, (int, float))
            and not isinstance(old_value, bool)
            and isinstance(new_value, (int, float))
            and not isinstance(new_value, bool)
        ):
            comparison[key] = {
                "old": float(old_value),
                "new": float(new_value),
                "change": float(new_value - old_value),
            }

    return comparison
