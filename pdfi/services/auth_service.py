
import re

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, VerificationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from pdfi.database.engine import SessionLocal
from pdfi.database.models import User
import hashlib
import secrets

from datetime import datetime, timedelta, timezone
from sqlalchemy import select, update

from pdfi.database.models import User, UserSession

password_hasher = PasswordHasher()


class AuthService:
    def __init__(self, session_factory=None):
            self.session_factory = session_factory or SessionLocal
    def register(self, username: str, password: str) -> dict:
        username = username.strip().lower()

        if not re.fullmatch(r"[a-z0-9_]{3,50}", username):
            raise ValueError(
                "Username must contain 3-50 characters: "
                "letters, numbers or underscores."
            )

        if len(password) < 8:
            raise ValueError("Password must be at least 8 characters.")

        password_hash = password_hasher.hash(password)
        with self.session_factory() as db:
            user = User(
                username=username,
                password_hash=password_hash,
            )

            db.add(user)

            try:
                db.commit()
                db.refresh(user)
            except IntegrityError:
                db.rollback()
                raise ValueError("Username already exists.")

            return {
                "id": user.id,
                "username": user.username,
            }

    def authenticate(self, username: str, password: str):
        username = username.strip().lower()

        with self.session_factory() as db:
            user = db.scalar(
                select(User).where(User.username == username)
            )

            if not user or not user.is_active:
                return None

            try:
                password_hasher.verify(user.password_hash, password)
            except (VerifyMismatchError, VerificationError):
                return None

            return {
                "id": user.id,
                "username": user.username,
            }

    def create_session(self, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode()).hexdigest()

        with self.session_factory() as db:
            user = db.get(User, user_id)

            if not user or not user.is_active:
                raise ValueError("Invalid user.")

            session = UserSession(
                user_id=user_id,
                token_hash=token_hash,
                expires_at=datetime.now(timezone.utc)
                + timedelta(hours=12),
            )

            db.add(session)
            db.commit()

        # Return raw token only once. Never store it in the database.
        return token

    def get_session_user(self, token: str):
        if not token:
            return None

        token_hash = hashlib.sha256(token.encode()).hexdigest()
        now = datetime.now(timezone.utc)

        with self.session_factory() as db:
            user = db.scalar(
                select(User)
                .join(UserSession, User.id == UserSession.user_id)
                .where(
                    UserSession.token_hash == token_hash,
                    UserSession.expires_at > now,
                    UserSession.revoked_at.is_(None),
                    User.is_active.is_(True),
                )
            )

            if not user:
                return None

            return {
                "id": user.id,
                "username": user.username,
            }

    def revoke_session(self, token: str) -> bool:
        if not token:
            return False

        token_hash = hashlib.sha256(token.encode()).hexdigest()

        with self.session_factory() as db:
            result = db.execute(
                update(UserSession)
                .where(
                    UserSession.token_hash == token_hash,
                    UserSession.revoked_at.is_(None),
                )
                .values(revoked_at=datetime.now(timezone.utc))
            )

            db.commit()
            return result.rowcount > 0
