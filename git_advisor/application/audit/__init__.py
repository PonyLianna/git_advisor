"""Structural audit package: clones, dead code, misplacement, cycles, and ranking."""

import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import math
from pathlib import Path

import numpy as np

from git_advisor.core.census import detect_pinned_frozen_paths, is_excluded
from git_advisor.core.dependency_paths import adjacency
from git_advisor.core.git import Repository
from git_advisor.core.graph import Graph
from git_advisor.core.index import Index, index_identity
from git_advisor.core.source import file_uri_path
from git_advisor.domain.normalization import repo_path
from git_advisor.domain.normalization import words
from git_advisor.core.snapshots import json_sha256
from git_advisor.application.calibration import fit_log_cqr_hurdle
from git_advisor.application.context_pack import estimate_tokens
from git_advisor.application.grounding import CoChangeHistory, subsystem_for
from git_advisor.application.outcomes import DEFAULT_HORIZON, causal_file_risk, load_or_mine
from git_advisor.application.risk_model import shift_aware_risk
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
from .rules.clone_drift import annotate_clone_drift
from .rules.perf import detect_perf_hotspots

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



def _resolve_repo_dir(index: Index) -> Path | None:
    settings = index.settings()
    source = str(settings.get("source_name") or settings.get("source_key") or "")
    if not source or source.startswith("remote:"):
        return None
    local = file_uri_path(source)
    candidate = Path(local if local is not None else source).expanduser()
    return candidate if candidate.is_dir() else None


def _matches_scopes(path: str, scopes: tuple[str, ...]) -> bool:
    if not scopes or "." in scopes:
        return True
    return any(_under_scope(path, sc) for sc in scopes)


def optimize_structure(index: Index, *, revision: str | None = None, scope: str = ".",
                       scopes: tuple[str, ...] | list[str] = (),
                       exclude: tuple[str, ...] | list[str] = (),
                       frozen_paths: tuple[str, ...] | list[str] = (),
                       profile: str | None = None,
                       horizon: int = DEFAULT_HORIZON, limit: int = 10,
                       include_llm_context: bool = False,
                       sources: dict[str, str] | None = None) -> dict:
    """Detect clones, dead code, misplacements, import cycles, and perf hotspots, then predict risk-adjusted outcomes."""
    norm_scopes = tuple(dict.fromkeys(repo_path(s) for s in scopes if s and str(s).strip()))
    scope = repo_path(scope) if not norm_scopes else (norm_scopes[0] if len(norm_scopes) == 1 else ".")
    effective_scopes = norm_scopes if norm_scopes else (scope,)
    exclude_patterns = tuple(str(p).strip() for p in exclude if str(p).strip())

    base = index.find(revision)
    graph = index.graph(base, scope)
    mined = load_or_mine(index, scope, base["sha"], horizon=horizon)
    risk_report = causal_file_risk(mined, base["position"])
    history = CoChangeHistory.from_index(index, base["position"], scope)
    scoped_sources, all_sources = _load_repo_sources(index, base["sha"], scope, sources)

    if len(effective_scopes) > 1 or exclude_patterns:
        scoped_sources = {
            p: txt for p, txt in (all_sources if len(effective_scopes) > 1 else scoped_sources).items()
            if _matches_scopes(p, effective_scopes) and not (exclude_patterns and is_excluded(p, exclude_patterns))
        }

    all_graph_paths = {n.path for n in graph.nodes.values() if n.kind == "file"} | set(all_sources)
    frozen_set = detect_pinned_frozen_paths(
        all_graph_paths,
        repo_dir=_resolve_repo_dir(index),
        explicit_frozen=tuple(str(p).strip() for p in frozen_paths if str(p).strip()),
    )

    # Fit calibrated blast-radius hurdle once if moving transitions exist
    outcomes = [row for row in mined["outcomes"] if row["position"] > 0]
    totals = np.array([float(row["changed_facts"]) for row in outcomes], dtype=float) if outcomes else np.zeros(0)
    hurdle = fit_log_cqr_hurdle([row["subject"] for row in outcomes], totals) if np.any(totals > 0) else None

    duplicates = detect_duplicates(graph, history, scope=scope, sources=scoped_sources or None)
    annotate_clone_drift(duplicates, scoped_sources or all_sources)
    dead_code = detect_dead_code(graph, scoped_sources, all_sources)
    misplacements = detect_misplacements(graph, history, scope=scope, sources=scoped_sources or None)
    all_cycles = detect_cycles(graph, scope=scope, include_lazy=True)
    hard_cycles = [c for c in all_cycles if c["severity"] == "high"]
    lazy_sccs = [c for c in all_cycles if c["severity"] != "high"]
    perf_hotspots = detect_perf_hotspots(scoped_sources, profile=profile)

    def _keep_candidate(prop: dict) -> bool:
        touched = prop.get("touched_files") or []
        if exclude_patterns and touched and all(is_excluded(p, exclude_patterns) for p in touched):
            return False
        if len(effective_scopes) > 1 and touched and not any(_matches_scopes(p, effective_scopes) for p in touched):
            return False
        return True

    duplicates = [item for item in duplicates if _keep_candidate(item)]
    dead_code = [item for item in dead_code if _keep_candidate(item)]
    misplacements = [item for item in misplacements if _keep_candidate(item)]
    hard_cycles = [item for item in hard_cycles if _keep_candidate(item)]
    perf_hotspots = [item for item in perf_hotspots if _keep_candidate(item)]

    raw_proposals = []
    for idx, item in enumerate(duplicates, 1):
        raw_proposals.append((f"dedup-{idx}", item))
    for idx, item in enumerate(dead_code, 1):
        raw_proposals.append((f"dead-{idx}", item))
    for idx, item in enumerate(misplacements, 1):
        raw_proposals.append((f"move-{idx}", item))
    for idx, item in enumerate(hard_cycles, 1):
        raw_proposals.append((f"cycle-{idx}", item))
    for idx, item in enumerate(perf_hotspots, 1):
        raw_proposals.append((f"perf-{idx}", item))

    evaluated = []
    for cand_id, prop in raw_proposals:
        touched = prop["touched_files"]
        ranked_stub = [{"path": p, "probability": 0.9 if i < 2 else 0.5} for i, p in enumerate(touched)]
        risk_info = shift_aware_risk(ranked_stub, risk_report)
        size_pred = hurdle.predict(prop["intent"]) if hurdle is not None else None

        # Detect whether this proposal would modify/retire a SHA-256 pinned or frozen archive file
        primary_target_paths: list[str] = []
        if prop["kind"] == "duplicate_symbol":
            primary_target_paths = [prop.get("retire", {}).get("path", ""), prop.get("keep", {}).get("path", "")]
        elif prop.get("path"):
            primary_target_paths = [str(prop["path"])]
        else:
            primary_target_paths = list(touched[:2])
        is_frozen = bool(frozen_set and any(p in frozen_set for p in primary_target_paths if p))
        if is_frozen:
            prop["frozen_archive"] = True

        if prop["kind"] == "duplicate_symbol":
            size_bonus = math.log2(2.0 + prop["keep"].get("stmts", 5) + prop["retire"].get("stmts", 5)) * 0.35
            cluster_bonus = 0.25 * max(0, prop.get("cluster_size", 2) - 2)
            benefit = round(2.5 * prop["similarity"] + size_bonus + cluster_bonus + 0.4 * prop["cochange_affinity"], 3)
            caller_churn = len(touched)
            extra = " [stack-sensitive: verify tests]" if prop.get("stack_sensitive") else ""
            drift = prop.get("contract_diff")
            drift_note = f" [contract drift: {drift['summary']}]" if drift else ""
            gain_summary = f"Consolidates {prop.get('cluster_size', 2)} cloned functions ({prop['retire']['name']}, sim={prop['similarity']}){extra}{drift_note}"
        elif prop["kind"] == "dead_symbol":
            benefit = round(1.5 + 0.6 * math.log2(2.0 + prop["lines"]), 3)
            caller_churn = 1
            gain_summary = f"Removes {prop['lines']} lines of unreferenced dead code ({prop['name']})"
        elif prop["kind"] == "misplaced_file":
            benefit = round(float(prop["cross_boundary_edges_reduced"]) + prop.get("weighted_pull_ratio", prop["external_pull_ratio"]), 3)
            caller_churn = len(touched)
            gain_summary = f"Cuts {prop['cross_boundary_edges_reduced']} cross-subsystem edges ({prop['current_subsystem']} -> {prop['recommended_subsystem']})"
        elif prop["kind"] == "perf_hotspot":
            benefit = 3.2 if prop.get("severity") == "high" else 2.2
            caller_churn = 1
            gain_summary = f"Perf hotspot ({prop['rule']}): {prop['detail']}"
        else:
            benefit = round(3.0 / max(1.0, prop["weakest_edge"]["occurrences"] ** 0.5) + 0.5 * prop["cycle_size"], 3)
            caller_churn = len(touched)
            gain_summary = f"Breaks {prop['cycle_size']}-file import cycle at weakest link ({prop['weakest_edge']['occurrences']} refs)"

        if is_frozen:
            gain_summary = f"[frozen archive] {gain_summary}"

        prob_risk = risk_info["blended_risk"]
        # Risk-adjusted net utility: penalize regression risk, blast radius, and stack-sensitive behavioral traps
        stack_penalty = 0.55 if prop.get("stack_sensitive") else 0.0
        utility = round(benefit / (1.0 + 3.0 * prob_risk + 0.25 * max(0, caller_churn - 2) + stack_penalty), 4)
        if is_frozen:
            utility = round(utility * 0.05, 4)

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
        "scopes": list(effective_scopes),
        "frozen_paths_detected": sorted(frozen_set),
        "analysis_mode": "ast_and_graph" if scoped_sources else "graph_only",
        "summary": {
            "duplicate_candidates": len(duplicates),
            "dead_code_candidates": len(dead_code),
            "misplaced_files": len(misplacements),
            "dependency_cycles": len(hard_cycles),
            "lazy_coupling_sccs": len(lazy_sccs),
            "perf_hotspots": len(perf_hotspots),
            "frozen_candidates": sum(1 for row in evaluated if row["details"].get("frozen_archive")),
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
    from git_advisor.domain.envelope import build_envelope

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
                "frozen_archive": bool(c["details"].get("frozen_archive")),
                "contract_diff": c["details"].get("contract_diff"),
                "warning": c["details"].get("behavioral_warning"),
                "files": c["details"]["touched_files"][:6],
            } for c in top_candidates[:6]],
        }
        compact["tokens_est"] = estimate_tokens(str(compact))
        payload["llm_context"] = compact
    return payload | {"packet_sha256": json_sha256(payload)}

