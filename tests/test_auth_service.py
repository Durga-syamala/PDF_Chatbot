
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from pdfi.database.base import Base
from pdfi.database import models
from pdfi.services.auth_service import AuthService


@pytest.fixture
def auth(tmp_path):
    db_path = tmp_path / "test_auth.db"

    test_engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    Base.metadata.create_all(bind=test_engine)

    TestSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
    )

    yield AuthService(session_factory=TestSessionLocal)

    test_engine.dispose()


def test_register_user(auth):
    user = auth.register("testuser01", "Test@12345")

    assert user["username"] == "testuser01"
    assert user["id"]


def test_duplicate_username_rejected(auth):
    auth.register("testuser02", "Test@12345")

    with pytest.raises(ValueError, match="already exists"):
        auth.register("testuser02", "Test@12345")


def test_login_success(auth):
    auth.register("testuser03", "Test@12345")

    user = auth.authenticate("testuser03", "Test@12345")

    assert user is not None
    assert user["username"] == "testuser03"


def test_wrong_password_rejected(auth):
    auth.register("testuser04", "Test@12345")

    user = auth.authenticate("testuser04", "Wrong@123")

    assert user is None


def test_invalid_username_rejected(auth):
    with pytest.raises(ValueError):
        auth.register("ab", "Test@12345")


def test_short_password_rejected(auth):
    with pytest.raises(ValueError):
        auth.register("testuser05", "123")

def test_create_and_validate_session(auth):
    user = auth.register("sessionuser01", "Test@12345")

    token = auth.create_session(user["id"])

    assert token
    assert auth.get_session_user(token)["username"] == "sessionuser01"


def test_invalid_session_rejected(auth):
    assert auth.get_session_user("invalid-token") is None


def test_logout_revokes_session(auth):
    user = auth.register("sessionuser02", "Test@12345")
    token = auth.create_session(user["id"])

    assert auth.revoke_session(token) is True
    assert auth.get_session_user(token) is None


def test_session_cannot_access_another_user(auth):
    user1 = auth.register("sessionuser03", "Test@12345")
    user2 = auth.register("sessionuser04", "Test@12345")

    token = auth.create_session(user1["id"])

    authenticated_user = auth.get_session_user(token)

    assert authenticated_user["id"] == user1["id"]
    assert authenticated_user["id"] != user2["id"]


# ---------------------------------------------------------------- P1 hardening
from datetime import datetime, timedelta, timezone

from sqlalchemy import update

from pdfi.database.models import UserSession
from pdfi.services.auth_service import AccountLockedError, MAX_FAILED_LOGINS


def test_password_policy_requires_letter_and_digit(auth):
    with pytest.raises(ValueError):
        auth.register("policyuser1", "onlyletters")
    with pytest.raises(ValueError):
        auth.register("policyuser2", "12345678")


def test_lockout_after_repeated_failures_then_blocks_even_correct_password(auth):
    auth.register("lockuser01", "Test@12345")
    for _ in range(MAX_FAILED_LOGINS):
        assert auth.authenticate("lockuser01", "wrong-pass1") is None
    with pytest.raises(AccountLockedError):
        auth.authenticate("lockuser01", "Test@12345")


def test_success_clears_failures(auth):
    auth.register("lockuser02", "Test@12345")
    for _ in range(MAX_FAILED_LOGINS - 1):
        auth.authenticate("lockuser02", "wrong-pass1")
    assert auth.authenticate("lockuser02", "Test@12345")
    for _ in range(MAX_FAILED_LOGINS - 1):
        assert auth.authenticate("lockuser02", "wrong-pass1") is None


def test_unknown_user_counts_failures_without_error(auth):
    assert auth.authenticate("nobody_here", "whatever1") is None


def test_expired_session_rejected_and_purged(auth):
    user = auth.register("expireuser", "Test@12345")
    token = auth.create_session(user["id"])
    with auth.session_factory() as db:
        db.execute(update(UserSession).values(expires_at=datetime.now(timezone.utc) - timedelta(days=8)))
        db.commit()
    assert auth.get_session_user(token) is None
    assert auth.purge_expired_sessions() == 1


def test_change_password_revokes_sessions(auth):
    user = auth.register("changeuser", "Test@12345")
    token = auth.create_session(user["id"])
    with pytest.raises(ValueError):
        auth.change_password(user["id"], "wrong-old1", "NewPass@123")
    auth.change_password(user["id"], "Test@12345", "NewPass@123")
    assert auth.get_session_user(token) is None
    assert auth.authenticate("changeuser", "NewPass@123")
    assert auth.authenticate("changeuser", "Test@12345") is None


def test_delete_account(auth):
    user = auth.register("deleteuser", "Test@12345")
    token = auth.create_session(user["id"])
    with pytest.raises(ValueError):
        auth.delete_account(user["id"], "wrong-pass1")
    auth.delete_account(user["id"], "Test@12345")
    assert auth.get_session_user(token) is None
    assert auth.authenticate("deleteuser", "Test@12345") is None
