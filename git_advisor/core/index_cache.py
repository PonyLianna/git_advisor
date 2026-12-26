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


def _cache_path_from_name(name: str, normalized: str) -> Path:
    digest = sha256(normalized.encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "repo"
    return cache_dir() / f"{slug}-{digest}.sqlite"


def cache_path(target: Path) -> Path:
    resolved = Path(target).expanduser().resolve()
    normalized = str(resolved).replace("\\", "/")
    return _cache_path_from_name(resolved.name, normalized)


def cache_path_for_source(target: str | Path) -> Path:
    """Deterministic cache path for a local path, file:// URI, or remote Git URL."""
    raw = str(target).strip()
    if raw.lower().startswith("file://"):
        from git_advisor.core.source import file_uri_path

        local = file_uri_path(raw)
        if local is not None:
            candidate = Path(local).expanduser()
            if candidate.exists():
                return cache_path(candidate)
            raw = str(candidate)
    candidate = Path(raw).expanduser()
    if candidate.exists():
        return cache_path(candidate)
    normalized = raw.replace("\\", "/").rstrip("/")
    name = normalized.rsplit("/", 1)[-1].rsplit(":", 1)[-1] or "repo"
    if name.endswith(".git"):
        name = name[:-4]
    return _cache_path_from_name(name, normalized)


def resolve_database(explicit: Path | None, command: str, repo: str | None = None) -> Path:
    """Use explicit --db, else local .git-advisor.sqlite, else the centralized cache location."""
    if explicit is not None:
        return explicit
    local = Path(".git-advisor.sqlite")
    if local.is_file() and (not repo or Path(repo).expanduser().resolve() == Path.cwd().resolve()):
        return local
    target = repo if command in {"index", "sync"} and repo else "."
    return cache_path_for_source(target)
