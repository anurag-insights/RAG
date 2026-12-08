"""SQLAlchemy engine, session factory and declarative base.

SQLite is used as the metadata store. The connection string is taken from the
``DATABASE_URL`` environment variable so it can be pointed at a test database
during automated tests.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings

logger = logging.getLogger(__name__)

settings = get_settings()


class Base(DeclarativeBase):
    """Declarative base class for all ORM models."""


def _build_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine, handling SQLite specifics."""
    connect_args: dict[str, object] = {}

    if database_url.startswith("sqlite"):
        # ``check_same_thread`` must be disabled for SQLite used by FastAPI's
        # threadpool. For file based databases we also make sure the directory
        # exists so the engine can create the file lazily.
        connect_args["check_same_thread"] = False
        if ":///" in database_url and ":memory:" not in database_url:
            db_path = database_url.split(":///", 1)[1]
            if db_path:
                Path(db_path).expanduser().resolve().parent.mkdir(
                    parents=True, exist_ok=True
                )

    return create_engine(
        database_url,
        connect_args=connect_args,
        future=True,
        pool_pre_ping=True,
    )


engine = _build_engine(settings.database_url)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
    class_=Session,
)


if engine.dialect.name == "sqlite":

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:  # type: ignore[no-untyped-def]
        """Enable foreign key enforcement for SQLite connections."""
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def init_db() -> None:
    """Create all tables that do not exist yet."""
    # Importing models registers them on ``Base.metadata``.
    from app.db import models  # noqa: F401  (import for side effects)

    Base.metadata.create_all(bind=engine)
    logger.info("Database initialised at %s", settings.database_url)


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a scoped database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional scope for use outside of request handlers."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
