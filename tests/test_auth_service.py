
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
