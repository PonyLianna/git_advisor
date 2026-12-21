"""Zero-dependency in-memory UnitOfWork for fast unit tests (no SQLAlchemy, no disk)."""

from __future__ import annotations

from typing import Any


class DictRow(dict):
    """dict usable like sqlite3.Row (string key indexing) for legacy consumers."""

    def __getitem__(self, key):  # type: ignore[override]
        return super().__getitem__(key)


class _InMemorySnapshotRepository:
    def __init__(self, rows: list[dict[str, Any]], settings: dict[str, Any]):
        self._rows = rows
        self._settings = settings

    def rows(self) -> list[dict[str, Any]]:
        return [DictRow(row) for row in self._rows]

    def find(self, revision: str | None = None) -> dict[str, Any]:
        if not self._rows:
            raise ValueError("The index has no snapshots.")
        if revision is None or revision == "HEAD":
            return DictRow(self._rows[-1])
        matches = [row for row in self._rows if row["sha"].startswith(revision.lower())]
        if len(matches) != 1:
            raise ValueError(f"Revision {revision!r} is not uniquely indexed.")
        return DictRow(matches[0])

    def settings(self) -> dict[str, Any]:
        return dict(self._settings)


class _InMemoryVerificationRepository:
    def __init__(self, storage: list[dict[str, Any]]):
        self._storage = storage

    def list(self, *, base_sha: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        rows = self._storage
        if base_sha is not None:
            rows = [row for row in rows if row.get("base_sha") == base_sha]
        return rows[-limit:]

    def add(self, record: dict[str, Any]) -> str:
        self._storage.append(record)
        return str(record.get("packet_sha256", ""))[:16]


class _InMemoryOutcomeRepository:
    def __init__(self, storage: dict[tuple[str, int], list[dict[str, Any]]]):
        self._storage = storage

    def count(self, scope: str = ".", horizon: int = 10) -> int:
        return len(self._storage.get((scope, horizon), []))


class InMemoryUoW:
    """Fast in-memory UnitOfWork used by unit tests (no DB, no git subprocess)."""

    def __init__(
        self,
        snapshots: list[dict[str, Any]] | None = None,
        settings: dict[str, Any] | None = None,
        index: Any | None = None,
    ):
        self._snapshots = list(snapshots or [])
        self._settings = dict(settings or {})
        self._index = index
        self._verifications: list[dict[str, Any]] = []
        self._outcomes: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self._committed = True

    def __enter__(self) -> "InMemoryUoW":
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        return False

    @property
    def snapshots(self) -> _InMemorySnapshotRepository:
        return _InMemorySnapshotRepository(self._snapshots, self._settings)

    @property
    def graph(self) -> _InMemorySnapshotRepository:
        return self.snapshots

    @property
    def verifications(self) -> _InMemoryVerificationRepository:
        return _InMemoryVerificationRepository(self._verifications)

    @property
    def outcomes(self) -> _InMemoryOutcomeRepository:
        return _InMemoryOutcomeRepository(self._outcomes)

    @property
    def index(self):
        return self._index

    def commit(self) -> None:
        self._committed = True

    def rollback(self) -> None:
        self._committed = False

    def close(self) -> None:
        pass
