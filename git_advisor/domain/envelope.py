"""Typed response envelope (Pydantic v2), plus compatibility builders for legacy callers."""

from __future__ import annotations

from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from git_advisor.domain.entities import DomainModel, FreshnessReport


SCHEMA = "response-envelope-v1"
TIERS = ("high", "medium", "low", "speculative")
Tier = Literal["high", "medium", "low", "speculative"]
T = TypeVar("T")


class ConfidenceFactor(DomainModel):
    factor: str
    status: str
    impact: Literal["positive", "negative", "neutral"] = "neutral"


class TruncationInfo(DomainModel):
    degraded_units: tuple[str, ...] = ()
    dropped_units: tuple[str, ...] = ()
    tokens_used: int = 0
    max_tokens: int = 0
    next_call: dict | str | None = None


class SuggestedCall(DomainModel):
    tool: str = ""
    arguments: dict = Field(default_factory=dict)
    action: str = ""


class ResponseEnvelope(BaseModel, Generic[T]):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    schema_version: str = Field(default=SCHEMA, alias="schema", serialization_alias="schema")
    data: T | None = None
    confidence_tier: Tier = "low"
    confidence_factors: list[ConfidenceFactor] = Field(default_factory=list)
    freshness: FreshnessReport | dict | None = None
    truncation: TruncationInfo | dict | None = None
    next_calls: list[SuggestedCall | dict] = Field(default_factory=list, serialization_alias="next_calls")

    def to_dict(self) -> dict:
        return self.model_dump(by_alias=True, exclude_none=True)


# Compatibility helpers used by existing advisory code; their output is the validated model dump.
def confidence_tier(
    *,
    confidence_gate: dict | None = None,
    grounding_confidence: str | None = None,
    problem_risk: dict | None = None,
    coverage_gaps: int = 0,
) -> str:
    gate_status = (confidence_gate or {}).get("status")
    reasons = set((confidence_gate or {}).get("reasons") or ())
    risk_level = (problem_risk or {}).get("level")
    if gate_status == "confident":
        return "high" if risk_level != "high" and coverage_gaps == 0 else "medium"
    if gate_status == "caution":
        if grounding_confidence in {"none", "low"} or len(reasons) >= 2:
            return "low"
        return "medium"
    if gate_status == "abstain":
        return "low" if grounding_confidence == "high" else "speculative"
    if grounding_confidence == "high":
        return "medium" if coverage_gaps else "high"
    if grounding_confidence == "low":
        return "low" if coverage_gaps or reasons else "medium"
    if grounding_confidence == "none":
        return "speculative"
    return "low"


def confidence_factors(
    *,
    confidence_gate: dict | None = None,
    grounding_confidence: str | None = None,
    coverage_gaps: int = 0,
    risk_level: str | None = None,
    freshness: dict | None = None,
) -> list[dict]:
    factors: list[dict] = []
    if grounding_confidence is not None:
        status = {"high": "ok", "low": "weak", "none": "missing"}.get(grounding_confidence, "weak")
        factors.append(
            {
                "factor": "grounding",
                "status": status,
                "impact": "positive" if status == "ok" else "negative",
            }
        )
    for reason in (confidence_gate or {}).get("reasons") or ():
        factors.append({"factor": reason, "status": "gap", "impact": "negative"})
    if coverage_gaps:
        factors.append({"factor": "parser_coverage_gap", "status": "degraded", "impact": "negative"})
    if risk_level:
        factors.append(
            {
                "factor": "problem_risk",
                "status": risk_level,
                "impact": "negative" if risk_level == "high" else "neutral",
            }
        )
    if freshness and (
        freshness.get("commits_behind", 0) > 0
        or freshness.get("diverged")
        or freshness.get("stale_focus_files")
        or freshness.get("worktree_mismatch")
    ):
        factors.append({"factor": "index_freshness", "status": "stale", "impact": "negative"})
    return factors


def build_envelope(
    *,
    confidence_gate: dict | None = None,
    grounding_confidence: str | None = None,
    problem_risk: dict | None = None,
    coverage_gaps: int = 0,
    freshness: dict | None = None,
    truncation: dict | None = None,
    suggested_next_calls: list[dict] | None = None,
) -> dict:
    factors = [ConfidenceFactor(**item) for item in confidence_factors(
        confidence_gate=confidence_gate,
        grounding_confidence=grounding_confidence,
        coverage_gaps=coverage_gaps,
        risk_level=(problem_risk or {}).get("level"),
        freshness=freshness,
    )]
    fresh_payload = None
    if freshness and (
        freshness.get("commits_behind", 0) > 0
        or freshness.get("diverged")
        or freshness.get("stale_focus_files")
        or freshness.get("worktree_mismatch")
    ):
        fresh_payload = {key: value for key, value in freshness.items() if key != "status" and value}
    calls: list[dict] = list(suggested_next_calls or [])
    if truncation and isinstance(truncation.get("next_call"), (dict, str)):
        next_call = truncation["next_call"]
        if not calls:
            calls.append(next_call if isinstance(next_call, dict) else {"action": next_call})
    envelope = ResponseEnvelope[dict](
        schema_version=SCHEMA,
        confidence_tier=confidence_tier(  # type: ignore[arg-type]
            confidence_gate=confidence_gate,
            grounding_confidence=grounding_confidence,
            problem_risk=problem_risk,
            coverage_gaps=coverage_gaps,
        ),
        confidence_factors=factors,
        freshness=fresh_payload,
        truncation=TruncationInfo(**truncation) if isinstance(truncation, dict) else None,
        next_calls=calls,
    )
    payload = envelope.to_dict()
    # Legacy contract: absent optional sections and `data` are omitted from dict responses.
    payload.pop("data", None)
    if calls:
        payload["suggested_next_calls"] = calls
    payload.pop("next_calls", None)
    return payload
