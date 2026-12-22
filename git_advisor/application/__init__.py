"""Application layer: use-case facades, advisory engine, audit rules, and support services."""

from __future__ import annotations

import importlib
import sys
import types

_EXPORTS = {
    "ADVISORY_SCHEMA": ("git_advisor.application.advise", "SCHEMA"),
    "advise": ("git_advisor.application.advise", "advise"),
    "EXPLORE_SCHEMA": ("git_advisor.application.explore", "SCHEMA"),
    "explore": ("git_advisor.application.explore", "explore"),
    "FEDERATION_SCHEMA": ("git_advisor.application.federation", "SCHEMA"),
    "cross_repo_impact": ("git_advisor.application.federation", "cross_repo_impact"),
    "resolve_databases": ("git_advisor.application.federation", "resolve_databases"),
    "AGENT_LOOP_SCHEMA": ("git_advisor.application.agent_loop", "SCHEMA"),
    "build_edit_prompt_context": ("git_advisor.application.agent_loop", "build_edit_prompt_context"),
    "ollama_edit_proposer": ("git_advisor.application.agent_loop", "ollama_edit_proposer"),
    "run_agent_loop": ("git_advisor.application.agent_loop", "run_agent_loop"),
    "LogCQRHurdle": ("git_advisor.application.calibration", "LogCQRHurdle"),
    "abstention_status": ("git_advisor.application.calibration", "abstention_status"),
    "fit_log_cqr_hurdle": ("git_advisor.application.calibration", "fit_log_cqr_hurdle"),
    "estimate_tokens": ("git_advisor.application.context_pack", "estimate_tokens"),
    "pack_llm_context": ("git_advisor.application.context_pack", "pack_llm_context"),
    "render_prompt_text": ("git_advisor.application.context_pack", "render_prompt_text"),
    "BM25Index": ("git_advisor.application.grounding", "BM25Index"),
    "CoChangeHistory": ("git_advisor.application.grounding", "CoChangeHistory"),
    "build_candidate_pool": ("git_advisor.application.grounding", "build_candidate_pool"),
    "ground_from_index": ("git_advisor.application.grounding", "ground_from_index"),
    "rollup_hierarchy": ("git_advisor.application.grounding", "rollup_hierarchy"),
    "FEATURE_NAMES": ("git_advisor.application.impact_ranker", "FEATURE_NAMES"),
    "HybridImpactRanker": ("git_advisor.application.impact_ranker", "HybridImpactRanker"),
    "candidate_features": ("git_advisor.application.impact_ranker", "candidate_features"),
    "feature_matrix": ("git_advisor.application.impact_ranker", "feature_matrix"),
    "fit_optional_gbdt": ("git_advisor.application.impact_ranker", "fit_optional_gbdt"),
    "DEFAULT_HORIZON": ("git_advisor.application.outcomes", "DEFAULT_HORIZON"),
    "cache_outcomes": ("git_advisor.application.outcomes", "cache_outcomes"),
    "causal_file_risk": ("git_advisor.application.outcomes", "causal_file_risk"),
    "load_cached_outcomes": ("git_advisor.application.outcomes", "load_cached_outcomes"),
    "load_or_mine": ("git_advisor.application.outcomes", "load_or_mine"),
    "mine": ("git_advisor.application.outcomes", "mine"),
    "RISK_FEATURE_NAMES": ("git_advisor.application.risk_model", "RISK_FEATURE_NAMES"),
    "CommitRiskModel": ("git_advisor.application.risk_model", "CommitRiskModel"),
    "bayesian_risk_estimate": ("git_advisor.application.risk_model", "bayesian_risk_estimate"),
    "benchmark_outcomes": ("git_advisor.application.risk_model", "benchmark_outcomes"),
    "churn_risk_estimate": ("git_advisor.application.risk_model", "churn_risk_estimate"),
    "shift_aware_risk": ("git_advisor.application.risk_model", "shift_aware_risk"),
    "LLM_PLAN_SCHEMA": ("git_advisor.application.audit", "LLM_PLAN_SCHEMA"),
    "STRUCTURE_OPT_SCHEMA": ("git_advisor.application.audit", "SCHEMA"),
    "detect_cycles": ("git_advisor.application.audit", "detect_cycles"),
    "detect_dead_code": ("git_advisor.application.audit", "detect_dead_code"),
    "detect_duplicates": ("git_advisor.application.audit", "detect_duplicates"),
    "detect_misplacements": ("git_advisor.application.audit", "detect_misplacements"),
    "optimize_structure": ("git_advisor.application.audit", "optimize_structure"),
    "TEST_SELECTION_SCHEMA": ("git_advisor.application.test_selector", "SCHEMA"),
    "build_test_command": ("git_advisor.application.test_selector", "build_test_command"),
    "is_runnable_test_file": ("git_advisor.application.test_selector", "is_runnable_test_file"),
    "select_tests": ("git_advisor.application.test_selector", "select_tests"),
    "VERIFICATION_SCHEMA": ("git_advisor.application.verifier", "SCHEMA"),
    "apply_edits": ("git_advisor.application.verifier", "apply_edits"),
    "edits_for_candidate": ("git_advisor.application.verifier", "edits_for_candidate"),
    "load_verifications": ("git_advisor.application.verifier", "load_verifications"),
    "record_verification": ("git_advisor.application.verifier", "record_verification"),
    "verify_refactor": ("git_advisor.application.verifier", "verify_refactor"),
}

__all__ = sorted(_EXPORTS)


def _resolve_export(name: str):
    module_name, attribute = _EXPORTS[name]
    return getattr(importlib.import_module(module_name), attribute)


def __getattr__(name: str):
    if name in _EXPORTS:
        value = _resolve_export(name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _ApplicationModule(types.ModuleType):
    """Keep package-level exported callables intact despite colliding submodule names."""

    def __getattribute__(self, name):
        if name in _EXPORTS:
            return _resolve_export(name)
        return super().__getattribute__(name)


sys.modules[__name__].__class__ = _ApplicationModule
