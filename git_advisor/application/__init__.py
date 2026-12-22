"""Application layer: use-case facades, advisory engine, audit rules, and support services."""

from __future__ import annotations

from git_advisor.application.advise import SCHEMA as ADVISORY_SCHEMA, advise
from git_advisor.application.agent_loop import (
    SCHEMA as AGENT_LOOP_SCHEMA,
    build_edit_prompt_context,
    ollama_edit_proposer,
    run_agent_loop,
)
from git_advisor.application.calibration import LogCQRHurdle, abstention_status, fit_log_cqr_hurdle
from git_advisor.application.context_pack import estimate_tokens, pack_llm_context, render_prompt_text
from git_advisor.application.grounding import (
    BM25Index,
    CoChangeHistory,
    build_candidate_pool,
    ground_from_index,
    rollup_hierarchy,
)
from git_advisor.application.impact_ranker import (
    FEATURE_NAMES,
    HybridImpactRanker,
    candidate_features,
    feature_matrix,
    fit_optional_gbdt,
)
from git_advisor.application.outcomes import (
    DEFAULT_HORIZON,
    cache_outcomes,
    causal_file_risk,
    load_cached_outcomes,
    load_or_mine,
    mine,
)
from git_advisor.application.risk_model import (
    RISK_FEATURE_NAMES,
    CommitRiskModel,
    bayesian_risk_estimate,
    benchmark_outcomes,
    churn_risk_estimate,
    shift_aware_risk,
)
from git_advisor.application.audit import (
    LLM_PLAN_SCHEMA,
    SCHEMA as STRUCTURE_OPT_SCHEMA,
    detect_cycles,
    detect_dead_code,
    detect_duplicates,
    detect_misplacements,
    optimize_structure,
)
from git_advisor.application.test_selector import (
    SCHEMA as TEST_SELECTION_SCHEMA,
    build_test_command,
    is_runnable_test_file,
    select_tests,
)
from git_advisor.application.verifier import (
    SCHEMA as VERIFICATION_SCHEMA,
    apply_edits,
    edits_for_candidate,
    load_verifications,
    record_verification,
    verify_refactor,
)

__all__ = [
    "ADVISORY_SCHEMA", "AGENT_LOOP_SCHEMA", "BM25Index", "CoChangeHistory", "CommitRiskModel",
    "DEFAULT_HORIZON", "FEATURE_NAMES", "HybridImpactRanker", "LLM_PLAN_SCHEMA", "LogCQRHurdle",
    "RISK_FEATURE_NAMES", "STRUCTURE_OPT_SCHEMA", "TEST_SELECTION_SCHEMA", "VERIFICATION_SCHEMA",
    "abstention_status", "advise", "apply_edits", "bayesian_risk_estimate", "benchmark_outcomes",
    "build_candidate_pool", "build_edit_prompt_context", "build_test_command", "cache_outcomes",
    "candidate_features", "causal_file_risk", "churn_risk_estimate", "detect_cycles",
    "detect_dead_code", "detect_duplicates", "detect_misplacements", "edits_for_candidate",
    "estimate_tokens", "feature_matrix", "fit_log_cqr_hurdle", "fit_optional_gbdt",
    "ground_from_index", "is_runnable_test_file", "load_cached_outcomes", "load_or_mine",
    "load_verifications", "mine", "ollama_edit_proposer", "optimize_structure", "pack_llm_context",
    "record_verification", "render_prompt_text", "rollup_hierarchy", "run_agent_loop",
    "select_tests", "shift_aware_risk", "verify_refactor",
]
