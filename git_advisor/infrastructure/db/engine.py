"""SQLAlchemy engine factory and SQLite pragmas (the only database URL construction point)."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine

from git_advisor.infrastructure.config.settings import Settings
from git_advisor.infrastructure.db.models import Base


def database_url(path: Path | str) -> str:
    target = Path(path).resolve()
    return "sqlite+pysqlite:///" + target.as_posix()


def create_db_engine(path: Path | str, *, read_only: bool = False, echo: bool = False) -> Engine:
    target = Path(path)
    if read_only and not target.is_file():
        raise FileNotFoundError(f"Index database not found: {target}")
    engine = create_engine(
        database_url(target),
        echo=echo,
        connect_args={"timeout": 5.0, "check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _configure(dbapi_connection, _connection_record):  # pragma: no cover - driver callback
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA temp_store=MEMORY")
        cursor.execute("PRAGMA cache_size=-32000")
        cursor.execute("PRAGMA mmap_size=134217728")
        if read_only:
            cursor.execute("PRAGMA query_only=ON")
        else:
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()

    return engine


def ensure_schema(engine: Engine) -> None:
    Base.metadata.create_all(engine)


def open_legacy_sqlite(database: Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Raw SQLite connection used only by legacy adapters during migration to UoW."""
    if read_only:
        connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        connection.execute("PRAGMA query_only=ON")
    else:
        connection = sqlite3.connect(database)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("PRAGMA cache_size=-32000")
    connection.execute("PRAGMA mmap_size=134217728")
    connection.row_factory = sqlite3.Row
    return connection


def engine_from_settings(settings: Settings | None = None) -> Engine:
    settings = settings or Settings()
    if settings.database is None:
        raise ValueError("No database configured; pass --db or set GIT_ADVISOR_DATABASE.")
    return create_db_engine(settings.database)
