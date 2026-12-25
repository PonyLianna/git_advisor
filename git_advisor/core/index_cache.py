"""Centralized per-repository SQLite index cache under ~/.git-advisor/indexes."""

from hashlib import sha256
import os
from pathlib import Path
import re


def cache_dir() -> Path:
    override = os.environ.get("GIT_ADVISOR_INDEX_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".git-advisor" / "indexes"


def cache_path(target: Path) -> Path:
    resolved = Path(target).expanduser().resolve()
    normalized = str(resolved).replace("\\", "/")
    digest = sha256(normalized.encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", resolved.name).strip("-") or "repo"
    return cache_dir() / f"{slug}-{digest}.sqlite"


def resolve_database(explicit: Path | None, command: str, repo: str | None = None) -> Path:
    """Use explicit --db, else local .git-advisor.sqlite, else the centralized cache location."""
    if explicit is not None:
        return explicit
    local = Path(".git-advisor.sqlite")
    if local.is_file() and (not repo or Path(repo).expanduser().resolve() == Path.cwd().resolve()):
        return local
    target = repo if command in {"index", "sync"} and repo else "."
    if str(target).startswith("file://"):
        from git_advisor.core.source import file_uri_path

        target = file_uri_path(str(target)) or target
    path = Path(target).expanduser()
    if not path.exists():
        path = Path.cwd()
    return cache_path(path)
