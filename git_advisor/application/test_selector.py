"""TestSelectorService: multi-signal targeted regression test selection."""

from __future__ import annotations

from typing import Any

from git_advisor.application.base import DomainService


class TestSelectorService(DomainService):
    def select(self, *, touched_files: tuple[str, ...] = (), touched_symbols: tuple[str, ...] = (),
               candidate_id: str | None = None, intent: str = "", revision: str | None = None,
               scope: str = ".", limit: int = 5) -> dict[str, Any]:
        from git_advisor.advisor.test_selector import select_tests

        with self.uow_factory() as uow:
            return select_tests(
                uow.index,  # type: ignore[arg-type]
                touched_files=tuple(touched_files),
                touched_symbols=tuple(touched_symbols),
                candidate_id=candidate_id,
                intent=intent,
                revision=revision,
                scope=scope,
                limit=limit,
            )
