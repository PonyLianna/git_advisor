"""GateService: deterministic PASS/WARN/BLOCK pre-commit evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from git_advisor.application.base import DomainService


class GateService(DomainService):
    def gate(self, *, staged: bool = False, files: tuple[str, ...] = (), revision: str | None = None,
             scope: str = ".", threshold: int = 10, risk: str | None = None, strict_api: bool = False,
             repository: Path | None = None) -> dict[str, Any]:
        from git_advisor.advisor.gate import gate

        with self.uow_factory() as uow:
            return gate(
                uow.index,  # type: ignore[arg-type]
                staged=staged,
                files=tuple(files),
                revision=revision,
                scope=scope,
                blast_radius_threshold=threshold,
                risk=risk,
                strict_api=strict_api,
                repo_path_override=repository,
            )

    def graph_report(self, *, revision: str | None = None, scope: str = ".", limit: int = 20) -> dict[str, Any]:
        from git_advisor.advisor.audit.topology import build_graph_report

        with self.uow_factory() as uow:
            return build_graph_report(uow.index, revision=revision, scope=scope, limit=limit)  # type: ignore[arg-type]
