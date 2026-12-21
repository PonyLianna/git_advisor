"""Unified response metadata envelope: confidence tier/factors, freshness, truncation hints."""

SCHEMA = "response-envelope-v1"
TIERS = ("high", "medium", "low", "speculative")


def confidence_tier(*, confidence_gate: dict | None = None, grounding_confidence: str | None = None,
                    problem_risk: dict | None = None, coverage_gaps: int = 0) -> str:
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


def confidence_factors(*, confidence_gate: dict | None = None, grounding_confidence: str | None = None,
                       coverage_gaps: int = 0, risk_level: str | None = None,
                       freshness: dict | None = None) -> list[dict]:
    factors: list[dict] = []
    if grounding_confidence is not None:
        status = {"high": "ok", "low": "weak", "none": "missing"}.get(grounding_confidence, "weak")
        factors.append({"factor": "grounding", "status": status,
                        "impact": "positive" if status == "ok" else "negative"})
    for reason in (confidence_gate or {}).get("reasons") or ():
        factors.append({"factor": reason, "status": "gap", "impact": "negative"})
    if coverage_gaps:
        factors.append({"factor": "parser_coverage_gap", "status": "degraded", "impact": "negative"})
    if risk_level:
        impact = "negative" if risk_level == "high" else "neutral"
        factors.append({"factor": "problem_risk", "status": risk_level, "impact": impact})
    if freshness and (freshness.get("commits_behind", 0) > 0 or freshness.get("diverged")
                      or freshness.get("stale_focus_files") or freshness.get("worktree_mismatch")):
        factors.append({"factor": "index_freshness", "status": "stale", "impact": "negative"})
    return factors


def build_envelope(*, confidence_gate: dict | None = None, grounding_confidence: str | None = None,
                   problem_risk: dict | None = None, coverage_gaps: int = 0,
                   freshness: dict | None = None, truncation: dict | None = None,
                   suggested_next_calls: list[dict] | None = None) -> dict:
    tier = confidence_tier(
        confidence_gate=confidence_gate,
        grounding_confidence=grounding_confidence,
        problem_risk=problem_risk,
        coverage_gaps=coverage_gaps,
    )
    envelope = {
        "schema": SCHEMA,
        "confidence_tier": tier,
        "confidence_factors": confidence_factors(
            confidence_gate=confidence_gate,
            grounding_confidence=grounding_confidence,
            coverage_gaps=coverage_gaps,
            risk_level=(problem_risk or {}).get("level"),
            freshness=freshness,
        ),
    }
    if freshness and (freshness.get("commits_behind", 0) > 0 or freshness.get("diverged")
                      or freshness.get("stale_focus_files") or freshness.get("worktree_mismatch")):
        envelope["freshness"] = {key: value for key, value in freshness.items() if key != "status" and value}
    if truncation:
        envelope["truncation"] = truncation
    calls = list(suggested_next_calls or [])
    if truncation and isinstance(truncation.get("next_call"), (dict, str)):
        next_call = truncation["next_call"]
        if not calls:
            calls.append(next_call if isinstance(next_call, dict) else {"action": next_call})
    if calls:
        envelope["suggested_next_calls"] = calls
    return envelope
