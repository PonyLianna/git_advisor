"""AdviseService: grounding, impact ranking, blast radius, snippets, and persistent ranker cache."""

from __future__ import annotations

from typing import Any

from git_advisor.application.base import DomainService


class AdviseService(DomainService):
    def advise(self, intent: str, *, revision: str | None = None, scope: str = ".",
               top_k: int = 5, horizon: int = 10, anchors: tuple[str, ...] = (),
               train_ranker: bool = True, include_llm_context: bool = False,
               include_snippets: bool = False, max_tokens: int = 18000,
               ollama_model: str | None = None, ollama_port: int = 11434,
               ollama_timeout: int = 120) -> dict[str, Any]:
        from git_advisor.advisor.advise import advise

        with self.uow_factory() as uow:
            return advise(
                uow.index,  # type: ignore[arg-type]
                intent,
                revision=revision,
                scope=scope,
                top_k=top_k,
                horizon=horizon,
                anchors=tuple(anchors),
                train_ranker=train_ranker,
                include_llm_context=include_llm_context,
                include_snippets=include_snippets,
                max_tokens=max_tokens,
                ollama_model=ollama_model,
                ollama_port=ollama_port,
                ollama_timeout=ollama_timeout,
            )

    def optimize_structure(self, *, revision: str | None = None, scope: str = ".", horizon: int = 10,
                           limit: int = 10, include_llm_context: bool = False) -> dict[str, Any]:
        from git_advisor.advisor.audit import optimize_structure

        with self.uow_factory() as uow:
            return optimize_structure(
                uow.index,  # type: ignore[arg-type]
                revision=revision,
                scope=scope,
                horizon=horizon,
                limit=limit,
                include_llm_context=include_llm_context,
            )

    def mine_outcomes(self, *, scope: str = ".", through: str | None = None, horizon: int = 10,
                      cache: bool = False) -> dict[str, Any]:
        from git_advisor.advisor.outcomes import load_or_mine, mine

        with self.uow_factory() as uow:
            result = mine(uow.index, scope, through, horizon=horizon) if not cache else load_or_mine(
                uow.index, scope, through, horizon=horizon
            )
            return result
