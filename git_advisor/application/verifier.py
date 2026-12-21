"""VerifyService: isolated git-archive sandbox verification and outcome recording."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from git_advisor.application.base import DomainService


class VerifyService(DomainService):
    def verify(self, *, revision: str | None = None, scope: str = ".", candidate_id: str | None = None,
               edits: list[dict] | None = None, intent: str | None = None, strict_api: bool = False,
               test_cmd: list[str] | None = None, timeout: int = 120, record: bool = False,
               repository: Path | None = None, extra_pythonpath: list[str] | None = None,
               auto_select_tests: bool = True, max_selected_tests: int = 5) -> dict[str, Any]:
        from git_advisor.advisor.verifier import verify_refactor

        with self.uow_factory() as uow:
            report = verify_refactor(
                uow.index,  # type: ignore[arg-type]
                revision=revision,
                scope=scope,
                candidate_id=candidate_id,
                edits=edits,
                intent=intent,
                strict_api=strict_api,
                test_cmd=test_cmd,
                timeout=timeout,
                repo_path_override=repository,
                extra_pythonpath=tuple(extra_pythonpath or ()),
                auto_select_tests=auto_select_tests,
                max_selected_tests=max_selected_tests,
            )
            if record:
                report["verification_id"] = uow.verifications.add(report)
                uow.commit()
            return report

    def agent_loop(self, *, revision: str | None = None, scope: str = ".", candidate_id: str | None = None,
                   ollama_model: str | None = None, ollama_port: int = 11434, ollama_timeout: int = 120,
                   max_attempts: int = 3, test_cmd: list[str] | None = None, timeout: int = 120,
                   record: bool = False, repository: Path | None = None,
                   extra_pythonpath: list[str] | None = None,
                   auto_select_tests: bool = True, max_selected_tests: int = 5) -> dict[str, Any]:
        from git_advisor.advisor.agent_loop import run_agent_loop

        with self.uow_factory() as uow:
            report = run_agent_loop(
                uow.index,  # type: ignore[arg-type]
                revision=revision,
                scope=scope,
                candidate_id=candidate_id,
                ollama_model=ollama_model,
                ollama_port=ollama_port,
                ollama_timeout=ollama_timeout,
                max_attempts=max_attempts,
                test_cmd=test_cmd,
                timeout=timeout,
                repo_path_override=repository,
                extra_pythonpath=tuple(extra_pythonpath or ()),
                auto_select_tests=auto_select_tests,
                max_selected_tests=max_selected_tests,
            )
            if record and report.get("final_verification") is not None:
                report["final_verification"]["verification_id"] = uow.verifications.add(
                    report["final_verification"]
                )
                uow.commit()
            return report
