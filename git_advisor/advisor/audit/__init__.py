"""Structural audit package: clones, dead code, misplacement, cycles, and ranking."""

import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import math
from pathlib import Path

import numpy as np

from git_advisor.core.dependency_paths import adjacency
from git_advisor.core.git import Repository
from git_advisor.core.graph import Graph
from git_advisor.core.index import Index
from git_advisor.research.jepa_data import index_identity
from git_advisor.research.placement import repo_path
from git_advisor.research.project_space import words
from git_advisor.core.snapshots import json_sha256
from git_advisor.advisor.calibration import fit_log_cqr_hurdle
from git_advisor.advisor.context_pack import estimate_tokens
from git_advisor.advisor.grounding import CoChangeHistory, subsystem_for
from git_advisor.advisor.outcomes import DEFAULT_HORIZON, causal_file_risk, load_or_mine
from git_advisor.advisor.risk_model import shift_aware_risk
from .shared import (
    IGNORE_SYMBOL_NAMES,
    NON_SYMBOL_KINDS,
    PROTECTED_FILENAMES,
    OPTION_REG_CALLS,
    STACK_SENSITIVE_CALLS,
    FRAMEWORK_DECORATOR_KEYWORDS,
    _is_test_path,
    _normalize_symbol,
    _under_scope,
    _load_repo_sources,
    _norm_ast_tokens,
    _ast_shingles,
    _call_names,
    _decorator_info,
    _is_option_registration,
    _collect_graph_call_info,
)

from .clones import _detect_duplicates_ast, detect_duplicates
from .dead_code import _module_all_exports, detect_dead_code
from .misplacement import _file_architectural_roles, detect_misplacements
from .cycles import _tarjan_sccs, detect_cycles

SCHEMA = "structure-optimization-v2"

LLM_PLAN_SCHEMA = "llm-structure-plan-v2"



def _pareto_front(candidates: list[dict]) -> list[str]:
    """Find non-dominated candidates maximizing benefit while minimizing risk and caller churn."""
    front = []
    for i, cand in enumerate(candidates):
        dominated = False
        b_i = cand["predicted_outcome"]["structural_benefit"]
        r_i = cand["predicted_outcome"]["problem_risk"]
        c_i = cand["predicted_outcome"]["caller_churn_files"]
        for j, other in enumerate(candidates):
            if i == j:
                continue
            b_j = other["predicted_outcome"]["structural_benefit"]
            r_j = other["predicted_outcome"]["problem_risk"]
            c_j = other["predicted_outcome"]["caller_churn_files"]
            if (b_j >= b_i and r_j <= r_i and c_j <= c_i) and (b_j > b_i or r_j < r_i or c_j < c_i):
                dominated = True
                break
        if not dominated:
            front.append(cand["id"])
    return front



def optimize_structure(index: Index, *, revision: str | None = None, scope: str = ".",
                       horizon: int = DEFAULT_HORIZON, limit: int = 10,
                       include_llm_context: bool = False,
                       sources: dict[str, str] | None = None) -> dict:
    """Detect clones, dead code, misplacements, and import cycles, then predict risk-adjusted refactoring outcomes."""
    scope = repo_path(scope)
    base = index.find(revision)
    graph = index.graph(base, scope)
    mined = load_or_mine(index, scope, base["sha"], horizon=horizon)
    risk_report = causal_file_risk(mined, base["position"])
    history = CoChangeHistory.from_index(index, base["position"], scope)
    scoped_sources, all_sources = _load_repo_sources(index, base["sha"], scope, sources)

    # Fit calibrated blast-radius hurdle once if moving transitions exist
    outcomes = [row for row in mined["outcomes"] if row["position"] > 0]
    totals = np.array([float(row["changed_facts"]) for row in outcomes], dtype=float) if outcomes else np.zeros(0)
    hurdle = fit_log_cqr_hurdle([row["subject"] for row in outcomes], totals) if np.any(totals > 0) else None

    duplicates = detect_duplicates(graph, history, scope=scope, sources=scoped_sources or None)
    dead_code = detect_dead_code(graph, scoped_sources, all_sources)
    misplacements = detect_misplacements(graph, history, scope=scope, sources=scoped_sources or None)
    all_cycles = detect_cycles(graph, scope=scope, include_lazy=True)
    hard_cycles = [c for c in all_cycles if c["severity"] == "high"]
    lazy_sccs = [c for c in all_cycles if c["severity"] != "high"]

    raw_proposals = []
    for idx, item in enumerate(duplicates, 1):
        raw_proposals.append((f"dedup-{idx}", item))
    for idx, item in enumerate(dead_code, 1):
        raw_proposals.append((f"dead-{idx}", item))
    for idx, item in enumerate(misplacements, 1):
        raw_proposals.append((f"move-{idx}", item))
    for idx, item in enumerate(hard_cycles, 1):
        raw_proposals.append((f"cycle-{idx}", item))

    evaluated = []
    for cand_id, prop in raw_proposals:
        touched = prop["touched_files"]
        ranked_stub = [{"path": p, "probability": 0.9 if i < 2 else 0.5} for i, p in enumerate(touched)]
        risk_info = shift_aware_risk(ranked_stub, risk_report)
        size_pred = hurdle.predict(prop["intent"]) if hurdle is not None else None

        if prop["kind"] == "duplicate_symbol":
            size_bonus = math.log2(2.0 + prop["keep"].get("stmts", 5) + prop["retire"].get("stmts", 5)) * 0.35
            cluster_bonus = 0.25 * max(0, prop.get("cluster_size", 2) - 2)
            benefit = round(2.5 * prop["similarity"] + size_bonus + cluster_bonus + 0.4 * prop["cochange_affinity"], 3)
            caller_churn = len(touched)
            extra = " [stack-sensitive: verify tests]" if prop.get("stack_sensitive") else ""
            gain_summary = f"Consolidates {prop.get('cluster_size', 2)} cloned functions ({prop['retire']['name']}, sim={prop['similarity']}){extra}"
        elif prop["kind"] == "dead_symbol":
            benefit = round(1.5 + 0.6 * math.log2(2.0 + prop["lines"]), 3)
            caller_churn = 1
            gain_summary = f"Removes {prop['lines']} lines of unreferenced dead code ({prop['name']})"
        elif prop["kind"] == "misplaced_file":
            benefit = round(float(prop["cross_boundary_edges_reduced"]) + prop.get("weighted_pull_ratio", prop["external_pull_ratio"]), 3)
            caller_churn = len(touched)
            gain_summary = f"Cuts {prop['cross_boundary_edges_reduced']} cross-subsystem edges ({prop['current_subsystem']} -> {prop['recommended_subsystem']})"
        else:
            benefit = round(3.0 / max(1.0, prop["weakest_edge"]["occurrences"] ** 0.5) + 0.5 * prop["cycle_size"], 3)
            caller_churn = len(touched)
            gain_summary = f"Breaks {prop['cycle_size']}-file import cycle at weakest link ({prop['weakest_edge']['occurrences']} refs)"

        prob_risk = risk_info["blended_risk"]
        # Risk-adjusted net utility: penalize regression risk, blast radius, and stack-sensitive behavioral traps
        stack_penalty = 0.55 if prop.get("stack_sensitive") else 0.0
        utility = round(benefit / (1.0 + 3.0 * prob_risk + 0.25 * max(0, caller_churn - 2) + stack_penalty), 4)

        evaluated.append({
            "id": cand_id,
            "kind": prop["kind"],
            "intent": prop["intent"],
            "gain_summary": gain_summary,
            "details": prop,
            "predicted_outcome": {
                "structural_benefit": benefit,
                "caller_churn_files": caller_churn,
                "problem_risk": prob_risk,
                "shift_regime": risk_info["shift_regime"],
                "maturity_trust": risk_info["maturity_trust"],
                "estimated_size_interval": size_pred["size_interval"] if size_pred else None,
                "requires_test_verification": bool(prop.get("stack_sensitive")) or prop["kind"] in {"duplicate_symbol", "misplaced_file"},
                "net_utility": utility,
            },
        })

    evaluated.sort(key=lambda row: (-row["predicted_outcome"]["net_utility"], row["id"]))
    top_candidates = evaluated[:limit]
    pareto_ids = _pareto_front(top_candidates)

    # Close the World Model feedback loop: attach any recorded isolated-worktree verifications for this revision
    verified_by_cand: dict[str, dict] = {}
    verified_rows: list[dict] = []
    has_verif = index.connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'git_advisor_verifications'"
    ).fetchone()
    if has_verif:
        for row in index.connection.execute(
            "SELECT verification_id, candidate_id, kind, verdict, recorded_at "
            "FROM git_advisor_verifications WHERE base_sha = ? ORDER BY recorded_at DESC LIMIT 25",
            (base["sha"],),
        ).fetchall():
            item = {"verification_id": row[0], "candidate_id": row[1], "kind": row[2], "verdict": row[3], "recorded_at": row[4]}
            verified_rows.append(item)
            if row[1] and row[1] not in verified_by_cand:
                verified_by_cand[row[1]] = item

    for row in top_candidates:
        row["pareto_optimal"] = row["id"] in pareto_ids
        if row["id"] in verified_by_cand:
            row["last_verification"] = verified_by_cand[row["id"]]

    payload = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "index": index_identity(index),
        "base_sha": base["sha"],
        "base_graph_sha256": sha256(str(base["graph"]).encode()).hexdigest(),
        "scope": scope,
        "analysis_mode": "ast_and_graph" if scoped_sources else "graph_only",
        "summary": {
            "duplicate_candidates": len(duplicates),
            "dead_code_candidates": len(dead_code),
            "misplaced_files": len(misplacements),
            "dependency_cycles": len(hard_cycles),
            "lazy_coupling_sccs": len(lazy_sccs),
            "evaluated_candidates": len(evaluated),
            "verified_outcomes": len(verified_rows),
            "pareto_optimal_ids": pareto_ids,
            "recommended_first": top_candidates[0]["id"] if top_candidates else None,
        },
        "candidates": top_candidates,
        "lazy_coupling_notes": lazy_sccs,
        "verified_outcomes": verified_rows,
    }
    if payload["analysis_mode"] == "ast_and_graph":
        gate = {"status": "confident", "reasons": []}
        grounding = "high"
        gaps = 0
    else:
        gate = {"status": "caution", "reasons": ["graph_only_fallback"]}
        grounding = "low"
        gaps = 1
    from git_advisor.advisor.envelope import build_envelope

    payload["envelope"] = build_envelope(confidence_gate=gate, grounding_confidence=grounding,
                                         problem_risk=None, coverage_gaps=gaps)
    if include_llm_context:
        compact = {
            "schema": LLM_PLAN_SCHEMA,
            "base": base["sha"][:12],
            "analysis_mode": payload["analysis_mode"],
            "summary": payload["summary"],
            "top_actions": [{
                "id": c["id"], "kind": c["kind"], "pareto": c["pareto_optimal"],
                "intent": c["intent"], "gain": c["gain_summary"],
                "risk": c["predicted_outcome"]["problem_risk"],
                "churn_files": c["predicted_outcome"]["caller_churn_files"],
                "utility": c["predicted_outcome"]["net_utility"],
                "warning": c["details"].get("behavioral_warning"),
                "files": c["details"]["touched_files"][:6],
            } for c in top_candidates[:6]],
        }
        compact["tokens_est"] = estimate_tokens(str(compact))
        payload["llm_context"] = compact
    return payload | {"packet_sha256": json_sha256(payload)}

