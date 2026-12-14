"""Create the auth database; optionally move pre-login documents to a user.

    python init_database.py
    python init_database.py --adopt-legacy <username>
"""
import argparse
import shutil

from sqlalchemy import select

from pdfi.config import get_settings
from pdfi.database import models
from pdfi.database.base import Base
from pdfi.database.engine import SessionLocal, engine
from pdfi.services import user_settings


def initialize_database():
    Base.metadata.create_all(bind=engine)
    print("Database initialized successfully!")


def adopt_legacy(username: str) -> int:
    """Move data/documents/<sha>/ (single-user layout) into the user's own folder."""
    with SessionLocal() as db:
        user = db.scalar(select(models.User).where(models.User.username == username.strip().lower()))
    if user is None:
        print(f"No such user: {username}. Register first, then re-run.")
        return 1
    legacy = get_settings().documents_dir
    dest = user_settings(user.id).documents_dir
    dest.mkdir(parents=True, exist_ok=True)
    moved = 0
    for d in sorted(p for p in legacy.iterdir() if p.is_dir()) if legacy.exists() else []:
        if (dest / d.name).exists():
            print(f"Skipped (already exists): {d.name[:12]}")
            continue
        shutil.move(str(d), str(dest / d.name))
        moved += 1
    print(f"Moved {moved} document(s) to {dest}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adopt-legacy", metavar="USERNAME")
    args = ap.parse_args()
    initialize_database()
    if args.adopt_legacy:
        raise SystemExit(adopt_legacy(args.adopt_legacy))
