"""Per-document log file so wrong citations can be traced. Imports nothing from pdfi.

doc_logger/close_logger are reference counted per file: several stages can hold the same
document log at once, and the file handle is released (needed to delete a document folder
on Windows) only when the last holder closes it.
"""
from __future__ import annotations
import logging
import threading
from pathlib import Path

_lock = threading.Lock()
_refs: dict[str, int] = {}


def doc_logger(doc_dir: Path, name: str = "pdfi") -> logging.Logger:
    doc_dir.mkdir(parents=True, exist_ok=True)
    log_path = str((doc_dir / "processing.log").resolve())
    logger = logging.getLogger(f"{name}.{log_path}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    with _lock:
        if _refs.get(log_path, 0) == 0 or not logger.handlers:
            for h in list(logger.handlers):
                h.close()
                logger.removeHandler(h)
            h = logging.FileHandler(log_path, encoding="utf-8")
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(h)
        _refs[log_path] = _refs.get(log_path, 0) + 1
    logger._pdfi_path = log_path  # type: ignore[attr-defined]
    return logger


def close_logger(logger: logging.Logger) -> None:
    path = getattr(logger, "_pdfi_path", None)
    with _lock:
        if path is not None:
            _refs[path] = max(0, _refs.get(path, 1) - 1)
            if _refs[path] > 0:
                return
        for h in list(logger.handlers):
            h.close()
            logger.removeHandler(h)
