"""Application services: dependency-injected use cases over UnitOfWork and GitClient."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from git_advisor.domain.contracts import Clock, GitClient, UnitOfWork


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


@dataclass(frozen=True)
class ServiceDependencies:
    uow_factory: Callable[[], UnitOfWork]
    git_client_factory: Callable[..., GitClient] | None = None
    clock: Clock | None = None


class DomainService:
    def __init__(self, uow_factory: Callable[[], UnitOfWork], *,
                 git_client_factory: Callable[..., GitClient] | None = None,
                 clock: Clock | None = None):
        self.uow_factory = uow_factory
        self.git_client_factory = git_client_factory
        self.clock: Clock = clock or SystemClock()
