"""Pydantic request/response schemas for the FastAPI interface (derived from domain contracts)."""

from __future__ import annotations

from pydantic import Field

from git_advisor.domain.contracts import (
    AdviseQuery,
    ExploreQuery,
    GateQuery,
    OptimizeQuery,
    QueryModel,
    SelectTestsQuery,
    VerifyRefactorQuery,
)


class ApiModel(QueryModel):
    pass


class AdviseRequest(AdviseQuery):
    horizon: int = Field(default=10, ge=1)
    train_ranker: bool = True


class OptimizeRequest(OptimizeQuery):
    horizon: int = Field(default=10, ge=1)


class SelectTestsRequest(SelectTestsQuery):
    pass


class ExploreRequest(ExploreQuery):
    pass


class GateRequest(GateQuery):
    repo: str | None = None


class VerifyRefactorRequest(VerifyRefactorQuery):
    async_run: bool = Field(default=False, alias="async")


class ExcludeRequest(ApiModel):
    exclude: list[str] = Field(default_factory=list)
    dry_run: bool = False


class ConnectRequest(ApiModel):
    source: str = Field(min_length=1)
    ref: str = "HEAD"
    paths: list[str] = Field(default_factory=list)
    limit: int | None = Field(default=None, ge=1)


class IndexSelectRequest(ApiModel):
    database: str = Field(min_length=1)


class HealthResponse(ApiModel):
    status: str = "ok"
    service: str = "git-advisor"
    version: str = "1.1.0"
