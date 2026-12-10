"""Environment validation: Ollama server/models, Tesseract binary."""
from __future__ import annotations
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import httpx

from .settings import Settings, get_settings


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def check_ollama(s: Settings | None = None) -> list[CheckResult]:
    s = s or get_settings()
    try:
        r = httpx.get(f"{s.ollama_host}/api/tags", timeout=5)
        r.raise_for_status()
        names = {m.get("name", "") for m in r.json().get("models", [])}
    except Exception as e:
        return [CheckResult("ollama", False, f"cannot reach {s.ollama_host}: {e}")]
    out = [CheckResult("ollama", True, s.ollama_host)]
    for label, model in (("llm_model", s.llm_model), ("embed_model", s.embed_model)):
        # Ollama lists "name:tag"; "nomic-embed-text" matches "nomic-embed-text:latest"
        found = any(n == model or n.split(":")[0] == model for n in names)
        out.append(CheckResult(label, found, model if found else f"{model} missing (run: ollama pull {model})"))
    return out


def check_tesseract(s: Settings | None = None) -> CheckResult:
    s = s or get_settings()
    if not Path(s.tesseract_cmd).is_file():
        return CheckResult("tesseract", False, f"not found: {s.tesseract_cmd}")
    try:
        p = subprocess.run([s.tesseract_cmd, "--version"], capture_output=True, text=True, timeout=10)
        first = (p.stdout or p.stderr).splitlines()[0] if (p.stdout or p.stderr) else ""
        return CheckResult("tesseract", p.returncode == 0, first or "no output")
    except Exception as e:
        return CheckResult("tesseract", False, str(e))


def check_data_dir(s: Settings | None = None) -> CheckResult:
    s = s or get_settings()
    try:
        s.data_dir.mkdir(parents=True, exist_ok=True)
        probe = s.data_dir / ".write_test"
        probe.write_text("x")
        probe.unlink()
        return CheckResult("data_dir", True, str(s.data_dir))
    except Exception as e:
        return CheckResult("data_dir", False, str(e))


def check_disk(s: Settings | None = None) -> CheckResult:
    s = s or get_settings()
    try:
        s.data_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(s.data_dir).free / 1024**3
    except Exception as e:
        return CheckResult("disk", False, str(e))
    ok = free >= s.min_free_gb
    return CheckResult("disk", ok, f"{free:.1f} GB free" if ok else
                       f"only {free:.1f} GB free on the data drive; need {s.min_free_gb:g} GB")


def validate_environment(s: Settings | None = None) -> list[CheckResult]:
    s = s or get_settings()
    return [*check_ollama(s), check_tesseract(s), check_data_dir(s), check_disk(s)]


def all_ok(results: list[CheckResult]) -> bool:
    return all(r.ok for r in results)
