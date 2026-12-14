"""Enforces layering: ui -> services only; models/utils are leaf packages."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _imports(path: Path):
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            yield from (a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            yield n.module


def _pdfi_deps(pkg: str):
    deps = set()
    for f in (ROOT / "pdfi" / pkg).rglob("*.py"):
        for m in _imports(f):
            parts = m.split(".")
            if parts[0] == "pdfi" and len(parts) > 1:
                deps.add(parts[1])
    return deps - {pkg}


def test_ui_only_imports_services():
    assert _pdfi_deps("ui") <= {"services"}


def test_app_only_imports_ui_and_services():
    deps = {m.split(".")[1] for m in _imports(ROOT / "app.py") if m.startswith("pdfi.")}
    assert deps <= {"ui", "services"}


def test_leaf_packages():
    assert _pdfi_deps("utils") == set()
    assert _pdfi_deps("models") == set()


def test_database_is_a_leaf_below_services():
    assert _pdfi_deps("database") <= {"models", "utils"}
