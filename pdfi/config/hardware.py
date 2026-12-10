"""Hardware detection and a local-model recommendation. Nothing here downloads or changes anything:
it only reports what the machine can comfortably run and the `ollama pull` command to use."""
from __future__ import annotations
import ctypes
import os
import shutil
import subprocess
from dataclasses import dataclass

# (ollama tag, approx. memory the 4-bit model needs in GB, label)
MODELS = (("qwen2.5:7b", 6.0, "Qwen 2.5 7B"),
          ("qwen2.5:3b", 3.0, "Qwen 2.5 3B"),
          ("qwen2.5:1.5b", 1.8, "Qwen 2.5 1.5B"))


@dataclass(frozen=True)
class Hardware:
    ram_gb: float
    cpu_threads: int
    gpu_name: str = ""
    vram_gb: float = 0.0


@dataclass(frozen=True)
class Recommendation:
    model: str
    reason: str
    pull_command: str
    installed: bool | None = None       # None when the installed list is unknown


def _ram_gb() -> float:
    try:
        if os.name == "nt":
            class MEM(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                            ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                            ("ext", ctypes.c_ulonglong)]
            m = MEM()
            m.length = ctypes.sizeof(MEM)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.total / 1024**3
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except Exception:
        return 0.0


def _gpu() -> tuple[str, float]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "", 0.0
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        best = ("", 0.0)
        for line in out:
            name, _, mem = line.rpartition(",")
            if float(mem) / 1024 > best[1]:
                best = (name.strip(), float(mem) / 1024)
        return best
    except Exception:
        return "", 0.0


def detect_hardware() -> Hardware:
    name, vram = _gpu()
    return Hardware(round(_ram_gb(), 1), os.cpu_count() or 1, name, round(vram, 1))


def recommend_model(hw: Hardware, installed: set[str] | None = None) -> Recommendation:
    """Largest Qwen 2.5 model that fits comfortably: in GPU memory if there is a GPU, otherwise in
    RAM with headroom for the OS, Streamlit and the embedding model (and still a usable speed on CPU)."""
    if hw.vram_gb >= 6.5:
        tag, why = "qwen2.5:7b", f"{hw.gpu_name or 'GPU'} has {hw.vram_gb:g} GB of VRAM: the 7B model runs fully on the GPU"
    elif hw.vram_gb >= 4:
        tag, why = "qwen2.5:3b", f"{hw.gpu_name or 'GPU'} has {hw.vram_gb:g} GB of VRAM: the 3B model fits on the GPU"
    elif hw.ram_gb >= 32 and hw.cpu_threads >= 12:
        tag, why = "qwen2.5:7b", f"{hw.ram_gb:g} GB RAM and {hw.cpu_threads} threads: 7B is usable on CPU (slower than 3B)"
    elif hw.ram_gb >= 7:          # "8 GB" machines report ~7.9
        tag, why = "qwen2.5:3b", f"{hw.ram_gb:g} GB RAM, no large GPU: 3B is the best accuracy/speed balance on CPU"
    else:
        tag, why = "qwen2.5:1.5b", f"only {hw.ram_gb:g} GB RAM: stay with the 1.5B model"
    known = None
    if installed is not None:
        known = any(n == tag or n.split(":")[0] == tag for n in installed)
    return Recommendation(tag, why, f"ollama pull {tag}", known)
