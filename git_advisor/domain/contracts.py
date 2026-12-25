"""Interfaces (Protocols) for infrastructure adapters and domain services.

Services depend only on these contracts and receive concrete adapters through their
constructors (dependency inversion).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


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

class QueryModel(BaseModel):
    """Base request contract shared across domain services, FastAPI, and MCP."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class AdviseQuery(QueryModel):
    intent: str = Field(min_length=1, description="Natural-language description of the planned change or issue.")
    revision: str | None = None
    scope: str = "."
    top_k: int = Field(default=5, ge=1, le=20)
    anchors: list[str] = Field(default_factory=list)
    llm_context: bool = False
    include_snippets: bool = False
    max_tokens: int = Field(default=18000, ge=100, le=18000)


class ExploreQuery(QueryModel):
    """Validated read-only request contract for the composite `git_advisor_explore` use case."""

    query: str = Field(default="", description="Natural-language query, symbol, or file:symbol.")
    symbol: str | None = Field(default=None, description="Exact symbol or file:symbol to explore.")
    file: str | None = Field(default=None, description="Optional repository-relative file filter.")
    revision: str | None = None
    scope: str = "."
    max_tokens: int = Field(default=2400, ge=200, le=18000)
    databases: list[str] = Field(default_factory=list)
    workspace: str | None = None


class OptimizeQuery(QueryModel):
    revision: str | None = None
    scope: str = "."
    scopes: list[str] = Field(default_factory=list, description="Optional list of repository-relative scopes to audit in one call.")
    exclude: list[str] = Field(default_factory=list, description="Optional glob/directory patterns to exclude from audit candidates.")
    frozen_paths: list[str] = Field(default_factory=list, description="Optional frozen/archive paths whose clones are flagged instead of retired.")
    profile: str | None = Field(default=None, description="Optional static perf rulepack profile (e.g. 'perf', 'pytorch', or 'off').")
    limit: int = Field(default=10, ge=1, le=30)
    llm_context: bool = False


class SelectTestsQuery(QueryModel):
    touched_files: list[str] = Field(default_factory=list)
    touched_symbols: list[str] = Field(default_factory=list)
    candidate_id: str | None = None
    intent: str = ""
    revision: str | None = None
    scope: str = "."
    limit: int = Field(default=5, ge=1, le=50)


class GateQuery(QueryModel):
    staged: bool = False
    files: list[str] | None = None
    revision: str | None = None
    scope: str = "."
    threshold: int = Field(default=10, ge=0)
    blast_radius_threshold: int | None = Field(default=None, ge=0)
    risk: Literal["low", "medium", "high"] | None = None
    strict_api: bool = False


class VerifyRefactorQuery(QueryModel):
    revision: str | None = None
    scope: str = "."
    candidate_id: str | None = None
    edits: list[dict[str, Any]] | None = None
    intent: str | None = None
    test_cmd: list[str] | None = None
    timeout: int = Field(default=120, ge=1, le=600)
    record: bool = False
    strict_api: bool = False
    extra_pythonpath: list[str] = Field(default_factory=list)

