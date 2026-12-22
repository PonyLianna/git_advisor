"""IndexingService: indexing, census, and incremental reuse through source adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from git_advisor.application.base import DomainService


class IndexingService(DomainService):
    def index(self, repository: Path | str, *, ref: str = "HEAD", start: str | None = None,
              limit: int | None = None, paths: tuple[str, ...] = (), excludes: tuple[str, ...] = (),
              scip: Path | None = None, allow_scip_downgrade: bool = False,
              database: Path | None = None) -> dict[str, Any]:
        from git_advisor.core.source import index_source, source_path_filters

        target = Path(database or (Path(repository) / ".git-advisor.sqlite"))
        return index_source(
            target, str(repository), ref, start, limit, source_path_filters(list(paths)),
            excludes=tuple(excludes), scip=scip, allow_scip_downgrade=allow_scip_downgrade,
        )

    def census(self, repository: Path | str, *, ref: str = "HEAD", write_config: bool = False,
               database: Path | None = None) -> dict[str, Any]:
        from git_advisor.core.census import census, write_config as persist_config
        from git_advisor.core.source import file_uri_path, open_source

        with open_source(str(repository), ref, 1) as (repo, _target, _tmp, _shas):
            result = census(repo, ref)
        if write_config:
            local = file_uri_path(str(repository)) or str(repository)
            root = Path(local).expanduser()
            if not root.is_dir():
                raise ValueError("census --write-config requires a local repository path.")
            result["config_file"] = str(persist_config(root, result["recommended_excludes"]).resolve())
        return result


    def sync(self, database: Path | str, repository: Path | str | None = None, *,
             ref: str = "HEAD", scip: Path | None = None,
             cache_outcomes: bool = False) -> dict[str, Any]:
        """Incrementally sync an existing local index with new commits (idempotent fast path)."""
        from contextlib import closing
        from hashlib import sha256
        import json
        import sqlite3
        import subprocess

        from git_advisor.core.git import Repository, decode
        from git_advisor.core.index import write_index

        db = Path(database)
        old_settings: dict[str, Any] = {}
        old_tip: str | None = None
        if db.is_file():
            try:
                uri = db.resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True)) as connection:
                    connection.row_factory = sqlite3.Row
                    settings_row = connection.execute(
                        "SELECT settings FROM git_advisor_index WHERE id = 1"
                    ).fetchone()
                    old_settings = json.loads(settings_row[0]) if settings_row else {}
                    last_row = connection.execute(
                        "SELECT sha FROM git_advisor_snapshots ORDER BY position DESC LIMIT 1"
                    ).fetchone()
                    old_tip = str(last_row["sha"]) if last_row else None
            except sqlite3.Error:
                old_settings, old_tip = {}, None
        source = str(repository) if repository is not None else None
        if source is None:
            configured = old_settings.get("source_name") or old_settings.get("source_key")
            if configured and not str(configured).startswith("remote:"):
                source = str(configured)
        if not source:
            raise ValueError("sync requires a repository path or an existing index with a local source_name")
        source_path = Path(source).expanduser()
        scip_digest = sha256(Path(scip).read_bytes()).hexdigest() if scip is not None else None
        scip_same = scip is None or old_settings.get("scip_sha256") == scip_digest

        def _status(repo_path: Path, tip_sha: str, synced: int) -> dict[str, Any]:
            if db.is_file():
                digest = sha256()
                with db.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                db_sha = digest.hexdigest()
                size = db.stat().st_size
            else:
                db_sha, size = "", 0
            return {
                "schema": "sync-status-v1",
                "database": str(db.resolve()),
                "repo": str(repo_path),
                "synced_commits": int(synced),
                "tip_sha": tip_sha,
                "db_sha256": db_sha,
                "db_size_bytes": size,
            }

        # Idempotent fast path: one lightweight `git rev-parse`, read-only metadata, no DB write.
        if old_tip is not None and db.is_file() and scip_same:
            try:
                result = subprocess.run(
                    ["git", "--no-optional-locks", "-C", str(source_path), "rev-parse", "--verify",
                     "--end-of-options", f"{ref}^{{commit}}"],
                    capture_output=True, check=False, timeout=10,
                )
                if result.returncode == 0:
                    tip = decode(result.stdout).strip()
                    if tip == old_tip:
                        if cache_outcomes:
                            from git_advisor.application.outcomes import cache_outcomes as _cache
                            try:
                                _cache(db, ".", through=tip, horizon=10)
                            except (OSError, ValueError, sqlite3.Error):
                                pass
                        return _status(source_path, tip, 0)
            except Exception:
                pass

        repo = Repository(source_path, allow_lazy_fetch=False)
        tip = repo.resolve(ref)
        if old_tip == tip and scip_same:
            if cache_outcomes:
                from git_advisor.application.outcomes import cache_outcomes as _cache
                try:
                    _cache(db, ".", through=tip, horizon=10)
                except (OSError, ValueError, sqlite3.Error):
                    pass
            return _status(repo.path, tip, 0)
        if old_tip is None:
            result = write_index(db, repo, ref, None, None, (), source_name=str(repo.path), scip=scip)
            return _status(repo.path, tip, int(result.get("commits", 0)))
        try:
            result = write_index(
                db, repo, ref, old_tip, None, tuple(old_settings.get("paths", [])),
                source_key=old_settings.get("source_key"),
                source_name=old_settings.get("source_name"),
                excludes=tuple(old_settings.get("excludes", [])),
                scip=scip,
            )
            synced = int(result.get("indexed", 0))
        except ValueError:
            result = write_index(
                db, repo, ref, None, None, tuple(old_settings.get("paths", [])),
                source_key=old_settings.get("source_key"),
                source_name=old_settings.get("source_name"),
                excludes=tuple(old_settings.get("excludes", [])),
                scip=scip, allow_scip_downgrade=scip is None,
            )
            synced = int(result.get("commits", 0))
        if cache_outcomes:
            from git_advisor.application.outcomes import cache_outcomes as _cache
            try:
                _cache(db, ".", through=tip, horizon=10)
            except (OSError, ValueError, sqlite3.Error):
                pass
        return _status(repo.path, tip, synced)
