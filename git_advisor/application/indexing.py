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
