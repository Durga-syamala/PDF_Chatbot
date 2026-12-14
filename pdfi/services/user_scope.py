"""Per-user storage scoping, shared by the app, dashboards and scripts."""
from __future__ import annotations

import re
from dataclasses import replace

from pdfi.config import Settings, get_settings

_USER_ID = re.compile(r"[A-Za-z0-9-]{1,64}")


def user_settings(user_id: str, base: Settings | None = None) -> Settings:
    """Settings whose data_dir is data/users/<user_id> (rejects path-like ids)."""
    if not _USER_ID.fullmatch(user_id or ""):
        raise ValueError("Invalid user id.")
    base = base or get_settings()
    return replace(base, data_dir=base.data_dir / "users" / user_id)
