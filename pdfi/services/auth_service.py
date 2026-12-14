"""Accounts and server-side sessions (argon2 passwords, hashed session tokens)."""
from __future__ import annotations

import hashlib
import re
import secrets
from datetime import datetime, timedelta, timezone

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError, VerifyMismatchError
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError

from pdfi.database import ensure_schema
from pdfi.database.engine import SessionLocal
from pdfi.database.models import LoginFailure, User, UserSession

password_hasher = PasswordHasher()
# Verified against when the username is unknown, so response time doesn't reveal which names exist.
_DUMMY_HASH = password_hasher.hash("dummy-password-for-timing")

SESSION_HOURS = 12
MAX_FAILED_LOGINS = 5
LOCKOUT_MINUTES = 15
MAX_PASSWORD_LEN = 128


class AccountLockedError(ValueError):
    """Too many failed logins for this username."""


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _check_password_policy(password: str) -> None:
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    if len(password) > MAX_PASSWORD_LEN:
        raise ValueError(f"Password must be at most {MAX_PASSWORD_LEN} characters.")
    if not (re.search(r"[A-Za-z]", password) and re.search(r"\d", password)):
        raise ValueError("Password must contain at least one letter and one digit.")


class AuthService:
    def __init__(self, session_factory=None):
        if session_factory is None:
            ensure_schema()          # create any missing tables (idempotent)
        self.session_factory = session_factory or SessionLocal

    # ---------------- accounts ----------------
    def register(self, username: str, password: str) -> dict:
        username = username.strip().lower()
        if not re.fullmatch(r"[a-z0-9_]{3,50}", username):
            raise ValueError("Username must contain 3-50 characters: letters, numbers or underscores.")
        _check_password_policy(password)

        with self.session_factory() as db:
            user = User(username=username, password_hash=password_hasher.hash(password))
            db.add(user)
            try:
                db.commit()
                db.refresh(user)
            except IntegrityError:
                db.rollback()
                raise ValueError("Username already exists.")
            return {"id": user.id, "username": user.username}

    def authenticate(self, username: str, password: str):
        """Return the user dict, None for bad credentials; raise AccountLockedError when locked."""
        username = username.strip().lower()
        now = datetime.now(timezone.utc)

        with self.session_factory() as db:
            window = now - timedelta(minutes=LOCKOUT_MINUTES)
            failures = db.scalar(
                select(func.count()).select_from(LoginFailure).where(
                    LoginFailure.username == username, LoginFailure.attempted_at > window)
            )
            if failures >= MAX_FAILED_LOGINS:
                raise AccountLockedError(
                    f"Too many failed attempts. Try again in {LOCKOUT_MINUTES} minutes.")

            user = db.scalar(select(User).where(User.username == username))
            ok = False
            try:
                password_hasher.verify(user.password_hash if user else _DUMMY_HASH, password)
                ok = user is not None and user.is_active
            except (VerifyMismatchError, VerificationError):
                pass

            if not ok:
                db.add(LoginFailure(username=username))
                db.commit()
                return None

            db.execute(delete(LoginFailure).where(LoginFailure.username == username))
            db.commit()
            return {"id": user.id, "username": user.username}

    def change_password(self, user_id: str, old_password: str, new_password: str) -> None:
        """Change the password and revoke every session of the user (caller starts a new one)."""
        _check_password_policy(new_password)
        with self.session_factory() as db:
            user = db.get(User, user_id)
            if not user:
                raise ValueError("Invalid user.")
            try:
                password_hasher.verify(user.password_hash, old_password)
            except (VerifyMismatchError, VerificationError):
                raise ValueError("Current password is incorrect.")
            user.password_hash = password_hasher.hash(new_password)
            db.execute(update(UserSession)
                       .where(UserSession.user_id == user_id, UserSession.revoked_at.is_(None))
                       .values(revoked_at=datetime.now(timezone.utc)))
            db.commit()

    def delete_account(self, user_id: str, password: str) -> None:
        """Delete the user, their sessions and failure records. Files are removed by the caller."""
        with self.session_factory() as db:
            user = db.get(User, user_id)
            if not user:
                raise ValueError("Invalid user.")
            try:
                password_hasher.verify(user.password_hash, password)
            except (VerifyMismatchError, VerificationError):
                raise ValueError("Password is incorrect.")
            db.execute(delete(UserSession).where(UserSession.user_id == user_id))
            db.execute(delete(LoginFailure).where(LoginFailure.username == user.username))
            db.delete(user)
            db.commit()

    # ---------------- sessions ----------------
    def create_session(self, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        with self.session_factory() as db:
            user = db.get(User, user_id)
            if not user or not user.is_active:
                raise ValueError("Invalid user.")
            db.add(UserSession(
                user_id=user_id,
                token_hash=_token_hash(token),
                expires_at=datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS),
            ))
            db.commit()
        self.purge_expired_sessions()
        # The raw token is returned once and never stored.
        return token

    def get_session_user(self, token: str):
        if not token:
            return None
        with self.session_factory() as db:
            user = db.scalar(
                select(User)
                .join(UserSession, User.id == UserSession.user_id)
                .where(
                    UserSession.token_hash == _token_hash(token),
                    UserSession.expires_at > datetime.now(timezone.utc),
                    UserSession.revoked_at.is_(None),
                    User.is_active.is_(True),
                )
            )
            return {"id": user.id, "username": user.username} if user else None

    def revoke_session(self, token: str) -> bool:
        if not token:
            return False
        with self.session_factory() as db:
            result = db.execute(
                update(UserSession)
                .where(UserSession.token_hash == _token_hash(token), UserSession.revoked_at.is_(None))
                .values(revoked_at=datetime.now(timezone.utc))
            )
            db.commit()
            return result.rowcount > 0

    def purge_expired_sessions(self, keep_days: int = 7) -> int:
        """Delete sessions expired or revoked more than keep_days ago, and old login failures."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=keep_days)
        with self.session_factory() as db:
            r = db.execute(delete(UserSession).where(
                (UserSession.expires_at < cutoff) | (UserSession.revoked_at < cutoff)))
            db.execute(delete(LoginFailure).where(LoginFailure.attempted_at < cutoff))
            db.commit()
            return r.rowcount
