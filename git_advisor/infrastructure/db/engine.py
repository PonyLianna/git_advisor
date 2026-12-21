"""SQLAlchemy engine factory and SQLite pragmas (the only database URL construction point)."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine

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
