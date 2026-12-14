"""Auth database. ensure_schema() creates missing tables (safe to call repeatedly)."""


def ensure_schema() -> None:
    from pdfi.database import models  # noqa: F401  (registers the tables)
    from pdfi.database.base import Base
    from pdfi.database.engine import engine

    Base.metadata.create_all(bind=engine)
