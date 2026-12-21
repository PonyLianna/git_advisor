"""Compatibility facade: typed envelope lives in the domain layer."""

from git_advisor.domain.envelope import (
    SCHEMA,
    TIERS,
    ConfidenceFactor,
    ResponseEnvelope,
    SuggestedCall,
    TruncationInfo,
    build_envelope,
    confidence_factors,
    confidence_tier,
)

__all__ = ["SCHEMA", "TIERS", "ConfidenceFactor", "ResponseEnvelope", "SuggestedCall",
           "TruncationInfo", "build_envelope", "confidence_factors", "confidence_tier"]
