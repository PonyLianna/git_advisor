"""Interfaces (Protocols) for infrastructure adapters and domain services.

Services depend only on these contracts and receive concrete adapters through their
constructors (dependency inversion).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from git_advisor.domain.entities import GraphEdge, GraphNode


@runtime_checkable
class Clock(Protocol):
    def now(self) -> datetime: ...


@runtime_checkable
class GitClient(Protocol):
    @property
    def path(self) -> Path: ...

    def resolve(self, ref: str) -> str: ...

    def history(self, tip: str, start: str | None = None, limit: int | None = None) -> list[str]: ...

    def commit(self, sha: str) -> Any: ...

    def files(self, sha: str, prefixes: tuple[str, ...]) -> dict[str, Any]: ...

    def changes(self, commit: Any, parent_available: bool) -> list[Any]: ...



@runtime_checkable
class LanguageExtractor(Protocol):
    language: str

    def supports(self, path: str) -> bool: ...

    def extract(self, source: dict[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class AuditRule(Protocol):
    kind: str

    def analyze(self, context: Any) -> list[dict[str, Any]]: ...


@runtime_checkable
class SnapshotRepository(Protocol):
    def find(self, revision: str | None = None) -> Any: ...

    def rows(self) -> Sequence[Any]: ...

    def settings(self) -> dict[str, Any]: ...

    def graph(self, snapshot: Any, scope: str | None = None, hops: int = 0) -> Any: ...


@runtime_checkable
class IndexView(Protocol):
    """Minimal read interface exposed to advisory services (implemented by UoW repos)."""

    def snapshot(self, revision: str | None = None) -> Any: ...

    def graph(self, snapshot: Any, scope: str | None = None, hops: int = 0) -> Any: ...

    def settings(self) -> dict[str, Any]: ...

    def inventory(self, revision: str | None = None) -> dict[str, Any]: ...


@runtime_checkable
class UnitOfWork(Protocol):
    snapshots: SnapshotRepository
    graph: Any
    verifications: Any
    outcomes: Any

    def __enter__(self) -> "UnitOfWork": ...

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool | None: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...

    def close(self) -> None: ...

    @property
    def index(self) -> IndexView: ...

class ExploreQuery(BaseModel):
    """Validated read-only request contract for the composite `git_advisor_explore` use case."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    query: str = ""
    symbol: str | None = None
    file: str | None = None
    revision: str | None = None
    scope: str = "."
    max_tokens: int = Field(default=2400, ge=200, le=18000)
    databases: tuple[str, ...] = ()
    workspace: str | None = None

