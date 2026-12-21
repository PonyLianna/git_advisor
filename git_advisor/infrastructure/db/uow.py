"""Repository implementations (SQLAlchemy) and Unit of Work with explicit transactions."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any, Iterator

from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from git_advisor.core.index import Index
from git_advisor.domain.entities import FreshnessReport, GraphEdge, GraphNode
from git_advisor.infrastructure.db.engine import create_db_engine, ensure_schema
from git_advisor.infrastructure.db.memory import DictRow, InMemoryUoW  # noqa: F401
from git_advisor.infrastructure.db.models import (
    IndexStateORM,
    OutcomeORM,
    RankerCacheORM,
    SnapshotORM,
    VerificationORM,
)


def _row_mapping(row: SnapshotORM) -> dict[str, Any]:
    return {
        "position": row.position,
        "sha": row.sha,
        "commit_record": row.commit_record,
        "changes": row.changes,
        "graph": row.graph,
        "lineages": row.lineages,
        "vector": row.vector,
    }



class SqlAlchemySnapshotRepository:
    def __init__(self, session: Session):
        self.session = session

    def rows(self) -> list[dict[str, Any]]:
        result = self.session.execute(select(SnapshotORM).order_by(SnapshotORM.position))
        return [DictRow(_row_mapping(row)) for row in result.scalars()]

    def find(self, revision: str | None = None) -> dict[str, Any]:
        if revision is None or revision == "HEAD":
            row = self.session.execute(
                select(SnapshotORM).order_by(SnapshotORM.position.desc()).limit(1)
            ).scalars().first()
            if row is None:
                raise ValueError("The index has no snapshots.")
            return DictRow(_row_mapping(row))
        result = self.session.execute(
            select(SnapshotORM).where(SnapshotORM.sha.startswith(revision.lower())).limit(2)
        ).scalars().all()
        if not result:
            raise ValueError(f"Revision {revision!r} is outside the index. Use an indexed commit SHA.")
        if len(result) != 1:
            raise ValueError(f"Revision prefix {revision!r} is ambiguous.")
        return DictRow(_row_mapping(result[0]))

    def settings(self) -> dict[str, Any]:
        import json

        row = self.session.get(IndexStateORM, 1)
        return json.loads(row.settings) if row is not None and row.settings else {}


class SqlAlchemyVerificationRepository:
    def __init__(self, session: Session):
        self.session = session

    def list(self, *, base_sha: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        import json

        query = select(VerificationORM).order_by(VerificationORM.recorded_at.desc()).limit(limit)
        if base_sha is not None:
            query = query.where(VerificationORM.base_sha == base_sha)
        return [json.loads(row.record) for row in self.session.execute(query).scalars()]

    def add(self, record: dict[str, Any]) -> str:
        import json
        from datetime import datetime, timezone

        verification_id = str(record.get("packet_sha256", ""))[:16]
        self.session.merge(
            VerificationORM(
                verification_id=verification_id,
                base_sha=str(record.get("base_sha", "")),
                scope=str(record.get("scope", ".")),
                candidate_id=record.get("candidate_id"),
                kind=str(record.get("kind", "refactor")),
                verdict=str(record.get("verdict", "")),
                recorded_at=str(record.get("generated_at", datetime.now(timezone.utc).isoformat())),
                record=json.dumps(record, separators=(",", ":"), sort_keys=True),
            )
        )
        return verification_id


class SqlAlchemyOutcomeRepository:
    def __init__(self, session: Session):
        self.session = session

    def count(self, scope: str = ".", horizon: int = 10) -> int:
        result = self.session.execute(
            text(
                "SELECT COUNT(*) FROM git_advisor_outcomes WHERE scope = :scope AND horizon = :horizon"
            ),
            {"scope": scope, "horizon": horizon},
        )
        return int(result.scalar_one())


class SqlAlchemyUoW:
    """Context-managed SQLAlchemy session with commit/rollback and legacy Index adapter."""

    def __init__(self, database: Path | str, *, read_only: bool = False):
        self.database = Path(database)
        self.read_only = read_only
        self._engine = create_db_engine(self.database, read_only=read_only)
        if not read_only:
            ensure_schema(self._engine)
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)
        self.session: Session | None = None
        self._transaction = None
        self._index: Index | None = None
        self._graph_repo: SqlAlchemySnapshotRepository | None = None

    def __enter__(self) -> "SqlAlchemyUoW":
        self.session = self._session_factory()
        self._transaction = self.session.begin()
        raw = self.session.connection().connection.driver_connection
        import sqlite3

        raw.row_factory = sqlite3.Row
        self._index = Index(raw)
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        try:
            if exc_type is not None:
                self.rollback()
        finally:
            self.close()
        return False

    @property
    def snapshots(self) -> SqlAlchemySnapshotRepository:
        if self.session is None:
            self.__enter__()
        assert self.session is not None
        if self._graph_repo is None:
            self._graph_repo = SqlAlchemySnapshotRepository(self.session)
        return self._graph_repo

    @property
    def graph(self) -> SqlAlchemySnapshotRepository:
        return self.snapshots

    @property
    def verifications(self) -> SqlAlchemyVerificationRepository:
        if self.session is None:
            self.__enter__()
        assert self.session is not None
        return SqlAlchemyVerificationRepository(self.session)

    @property
    def outcomes(self) -> SqlAlchemyOutcomeRepository:
        if self.session is None:
            self.__enter__()
        assert self.session is not None
        return SqlAlchemyOutcomeRepository(self.session)

    @property
    def index(self) -> Index:
        if self._index is None:
            self.__enter__()
        assert self._index is not None
        return self._index

    @property
    def connection(self):
        return self.index.connection

    def commit(self) -> None:
        if self.session is not None:
            self.session.commit()
            self._transaction = self.session.begin()

    def rollback(self) -> None:
        if self.session is not None:
            self.session.rollback()

    def close(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None
        self._engine.dispose()

