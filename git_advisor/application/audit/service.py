"""AuditService: runs a registered list of AuditRule implementations and aggregates candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from git_advisor.application.base import DomainService
from git_advisor.domain.contracts import AuditRule


@dataclass
class AuditContext:
    index: Any
    graph: Any
    scope: str = "."
    scope_sources: dict[str, str] = field(default_factory=dict)
    all_sources: dict[str, str] = field(default_factory=dict)
    history: Any = None


class AuditService(DomainService):
    def __init__(self, uow_factory, *, rules: list[AuditRule] | None = None, **kwargs):
        super().__init__(uow_factory, **kwargs)
        if rules is None:
            from git_advisor.application.audit.rules import default_rules

            rules = default_rules()
        self.rules: list[AuditRule] = list(rules)

    def register(self, rule: AuditRule) -> None:
        self.rules.append(rule)

    def candidates(self, *, revision: str | None = None, scope: str = ".") -> dict[str, list[dict[str, Any]]]:
        from git_advisor.application.audit.shared import _load_repo_sources
        from git_advisor.application.grounding import CoChangeHistory

        with self.uow_factory() as uow:
            base = uow.index.find(revision)
            graph = uow.index.graph(base, scope)
            scoped_sources, all_sources = _load_repo_sources(uow.index, base["sha"], scope, None)
            context = AuditContext(
                index=uow.index,
                graph=graph,
                scope=scope,
                scope_sources=scoped_sources,
                all_sources=all_sources,
                history=CoChangeHistory.from_index(uow.index, base["position"], scope),
            )
            return {rule.kind: list(rule.analyze(context)) for rule in self.rules}

    def optimize(self, *, revision: str | None = None, scope: str = ".",
                 scopes: tuple[str, ...] = (), exclude: tuple[str, ...] = (),
                 frozen_paths: tuple[str, ...] = (), profile: str | None = None,
                 horizon: int = 10, limit: int = 10,
                 include_llm_context: bool = False) -> dict[str, Any]:
        from git_advisor.application.audit import optimize_structure

        with self.uow_factory() as uow:
            return optimize_structure(
                uow.index,  # type: ignore[arg-type]
                revision=revision,
                scope=scope,
                scopes=scopes,
                exclude=exclude,
                frozen_paths=frozen_paths,
                profile=profile,
                horizon=horizon,
                limit=limit,
                include_llm_context=include_llm_context,
            )
