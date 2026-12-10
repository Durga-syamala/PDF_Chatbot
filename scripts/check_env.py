"""Run: python scripts/check_env.py   (checks the environment, shows hardware and a model recommendation;
never downloads anything)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx  # noqa: E402
from pdfi.config import (all_ok, detect_hardware, get_settings, recommend_model,  # noqa: E402
                         validate_environment)

results = validate_environment()
for r in results:
    print(f"[{'OK' if r.ok else 'FAIL'}] {r.name}: {r.detail}")

s = get_settings()
hw = detect_hardware()
print(f"\nHardware: {hw.ram_gb:g} GB RAM, {hw.cpu_threads} CPU threads, "
      + (f"GPU {hw.gpu_name} ({hw.vram_gb:g} GB)" if hw.gpu_name else "no NVIDIA GPU detected"))
try:
    installed = {m["name"] for m in httpx.get(f"{s.ollama_host}/api/tags", timeout=5).json().get("models", [])}
except Exception:
    installed = None
rec = recommend_model(hw, installed)
print(f"Recommended LLM: {rec.model} - {rec.reason}")
print(f"Configured LLM_MODEL: {s.llm_model}")
if rec.model != s.llm_model:
    state = "" if rec.installed is None else (" (already installed)" if rec.installed else " (not installed)")
    print(f"To switch: {rec.pull_command}{state}, then set LLM_MODEL={rec.model} in .env. Nothing was downloaded.")
sys.exit(0 if all_ok(results) else 1)
