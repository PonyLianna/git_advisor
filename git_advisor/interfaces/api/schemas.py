"""Pydantic request/response schemas for the FastAPI interface (single source of truth)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class AdviseRequest(ApiModel):
    intent: str = Field(min_length=1)
    revision: str | None = None
    scope: str = "."
    top_k: int = Field(default=5, ge=1, le=20)
    horizon: int = Field(default=10, ge=1)
    anchors: list[str] = Field(default_factory=list)
    train_ranker: bool = True
    llm_context: bool = False
    include_snippets: bool = False
    max_tokens: int = Field(default=18000, ge=100, le=18000)


class OptimizeRequest(ApiModel):
    revision: str | None = None
    scope: str = "."
    horizon: int = Field(default=10, ge=1)
    limit: int = Field(default=10, ge=1, le=30)
    llm_context: bool = False


class SelectTestsRequest(ApiModel):
    touched_files: list[str] = Field(default_factory=list)
    touched_symbols: list[str] = Field(default_factory=list)
    candidate_id: str | None = None
    intent: str = ""
    revision: str | None = None
    scope: str = "."
    limit: int = Field(default=5, ge=1, le=50)


class GateRequest(ApiModel):
    staged: bool = False
    files: list[str] | None = None
    revision: str | None = None
    scope: str = "."
    threshold: int = Field(default=10, ge=0)
    blast_radius_threshold: int | None = Field(default=None, ge=0)
    risk: Literal["low", "medium", "high"] | None = None
    strict_api: bool = False
    repo: str | None = None


class VerifyRefactorRequest(ApiModel):
    revision: str | None = None
    scope: str = "."
    candidate_id: str | None = None
    edits: list[dict] | None = None
    intent: str | None = None
    test_cmd: list[str] | None = None
    timeout: int = Field(default=120, ge=1, le=600)
    record: bool = False
    strict_api: bool = False
    extra_pythonpath: list[str] = Field(default_factory=list)
    async_run: bool = Field(default=False, alias="async")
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
