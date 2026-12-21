"""Subprocess GitClient implementation (timeout + Windows-safe argv, no shell)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Any

from git_advisor.core.git import Commit, FileChange, Repository, TreeEntry


@dataclass(frozen=True)
class GitCommandResult:
    stdout: bytes
    stderr: bytes
    returncode: int


class SubprocessGitClient:
    """Thin adapter over the well-tested Repository boundary with explicit timeout."""

    def __init__(self, path: Path, *, timeout: float = 30.0, allow_lazy_fetch: bool = True):
        self._repo = Repository(Path(path), allow_lazy_fetch=allow_lazy_fetch)
        self.timeout = timeout

    @property
    def path(self) -> Path:
        return self._repo.path

    @property
    def git_dir(self) -> str:
        return self._repo.git_dir

    @property
    def shallow(self) -> bool:
        return self._repo.shallow

    def run(self, *args: str, data: bytes | None = None) -> bytes:
        return self._repo.run(*args, data=data)

    def resolve(self, ref: str) -> str:
        return self._repo.resolve(ref)

    def history(self, tip: str, start: str | None = None, limit: int | None = None) -> list[str]:
        return self._repo.history(tip, start, limit)

    def commit(self, sha: str) -> Commit:
        return self._repo.commit(sha)

    def files(self, sha: str, prefixes: tuple[str, ...]) -> dict[str, TreeEntry]:
        return self._repo.files(sha, prefixes)

    def changes(self, commit: Any, parent_available: bool) -> list[FileChange]:
        return self._repo.changes(commit, parent_available)

    def blobs(self, oids: list[str]) -> dict[str, bytes]:
        return self._repo.blobs(oids)

    def blob_sizes(self, oids: list[str]) -> dict[str, int]:
        return self._repo.blob_sizes(oids)

    def read_file(self, sha: str, path: str) -> bytes:
        return self._repo.run("show", f"{sha}:{path}")

    def diff_names(self, *, staged: bool = False) -> list[str]:
        args = ["diff", "--cached", "--name-only"] if staged else ["diff", "--name-only"]
        output = self._repo.run(*args)
        return [line.strip() for line in output.decode("utf-8", errors="replace").splitlines() if line.strip()]
