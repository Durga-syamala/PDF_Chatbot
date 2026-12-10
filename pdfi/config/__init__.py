"""Settings, paths and environment validation (Ollama, Tesseract)."""
from .settings import Settings, get_settings
from .env_check import CheckResult, validate_environment, check_disk, all_ok
from .hardware import Hardware, Recommendation, detect_hardware, recommend_model
