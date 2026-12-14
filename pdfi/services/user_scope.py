"""Per-user storage scoping, shared by the app, dashboards and scripts."""
from __future__ import annotations

import re
import shutil
from dataclasses import replace

from pdfi.config import Settings, get_settings

_USER_ID = re.compile(r"[A-Za-z0-9-]{1,64}")


def user_settings(user_id: str, base: Settings | None = None) -> Settings:
    """Settings whose data_dir is data/users/<user_id> (rejects path-like ids)."""
    if not _USER_ID.fullmatch(user_id or ""):
        raise ValueError("Invalid user id.")
    base = base or get_settings()
    return replace(base, data_dir=base.data_dir / "users" / user_id)


def delete_user_data(user_id: str) -> None:
    """Remove everything stored for a user (documents, indexes, chats, reports)."""
    shutil.rmtree(user_settings(user_id).data_dir, ignore_errors=True)
