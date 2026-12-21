"""Pure domain entities (validated, frozen, no I/O or persistence imports)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DomainModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


class RepoId(DomainModel):
    source: str
    first_revision: str = ""
    extractor: str = ""
    paths: tuple[str, ...] = ()


class CommitRecord(DomainModel):
    sha: str
    tree: str
    parents: tuple[str, ...]
    author_timestamp: int
    timestamp: int
    subject: str
    action: str | None = None
    reverts: str | None = None
    fixes: tuple[str, ...] = ()
    position: int = 0
    boundary: bool = False
    parent_available: bool = True


class FileChange(DomainModel):
    status: str
    path: str
    previous_path: str | None = None


class GraphNode(DomainModel):
    id: str
    kind: str
    name: str
    path: str
    line: int


class GraphEdge(DomainModel):
    source: str
    relation: str
    target: str
    path: str
    line: int
    method: str

    @property
    def key(self) -> tuple[str, str, str]:
        return self.source, self.relation, self.target


class Diagnostic(DomainModel):
    path: str
    line: int
    kind: str
    detail: str


class FreshnessReport(DomainModel):
    commits_behind: int = 0
    stale_focus_files: tuple[str, ...] = ()
    worktree_mismatch: bool = False
    diverged: bool = False

    @property
    def stale(self) -> bool:
        return bool(
            self.commits_behind
            or self.stale_focus_files
            or self.worktree_mismatch
            or self.diverged
        )


class Workspace(DomainModel):
    """Validated entry point for a user-supplied repository path."""

    target: str
    revision: str = "HEAD"
    limits: tuple[str, ...] = ()
    kind: Literal["repository", "index"] = "repository"
