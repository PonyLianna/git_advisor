"""Test doubles for unit layer (no disk, no DB, no git subprocess)."""

from git_advisor.infrastructure.db.uow import InMemoryUoW
from git_advisor.infrastructure.git.subprocess_git import SubprocessGitClient


class FakeGitClient:
    """Minimal in-memory GitClient double for service tests."""

    def __init__(self, path="/tmp/fake", history=("a" * 40,)):
        from pathlib import Path

        self.path = Path(path)
        self._history = list(history)

    def resolve(self, ref):
        return self._history[-1]

    def history(self, tip, start=None, limit=None):
        return self._history[:limit] if limit else list(self._history)

    def commit(self, sha):
        return {"sha": sha, "subject": "fake", "parents": []}

    def files(self, sha, prefixes):
        return {}

    def changes(self, commit, parent_available):
        return []

    def blobs(self, oids):
        return {oid: b"" for oid in oids}

    def blob_sizes(self, oids):
        return {oid: 0 for oid in oids}


__all__ = ["FakeGitClient", "InMemoryUoW", "SubprocessGitClient"]
