"""Directional hub-penalized TF-IDF misplacement analysis."""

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
from git_advisor.core.index import Index, index_identity
from git_advisor.domain.normalization import repo_path
from git_advisor.domain.normalization import words
from git_advisor.core.snapshots import json_sha256
from git_advisor.application.calibration import fit_log_cqr_hurdle
from git_advisor.application.context_pack import estimate_tokens
from git_advisor.application.grounding import CoChangeHistory, subsystem_for
from git_advisor.application.outcomes import DEFAULT_HORIZON, causal_file_risk, load_or_mine
from git_advisor.application.risk_model import shift_aware_risk

NON_ARCHITECTURAL_ROOTS = frozenset({"benchmarks", "scripts"})


def _is_non_architectural_path(path: str) -> bool:
    """Consumer-only roots (benchmarks/scripts) and notebooks are not misplaced product modules."""
    normalized = path.replace("\\", "/").casefold()
    return normalized.endswith(".ipynb") or path.split("/", 1)[0].casefold() in NON_ARCHITECTURAL_ROOTS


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


def _file_architectural_roles(sources: dict[str, str] | None) -> tuple[set[str], set[str]]:
    """Detect re-export shim files (no defs) and dynamically loaded plugin files (pytest_* hooks)."""
    shims: set[str] = set()
    plugins: set[str] = set()
    if not sources:
        return shims, plugins
    for path, text in sources.items():
        if not path.endswith(".py"):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        has_def = False
        has_hook = False
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                has_def = True
                dec_names, _ = _decorator_info(node)
                if node.name.startswith("pytest_") or any("hook" in d for d in dec_names):
                    has_hook = True
            elif isinstance(node, ast.ClassDef):
                has_def = True
        if not has_def:
            shims.add(path)
        if has_hook:
            plugins.add(path)
    return shims, plugins


def detect_misplacements(graph: Graph, history: CoChangeHistory | None,
                         *, scope: str = ".", limit: int = 10,
                         sources: dict[str, str] | None = None) -> list[dict]:
    """Identify genuinely misplaced files using directional, hub-penalized (TF-IDF) coupling.

    Protects shared core libraries (high inbound fan-in across subsystems), pure leaf utilities,
    public entrypoints/re-export shims, dynamically registered plugin roots, and domain subpackages
    importing generic parent/root utilities.
    """
    tracked = {n.path for n in graph.nodes.values() if n.kind == "file"}
    sub_of = {p: subsystem_for(p, scope) for p in tracked}
    links = adjacency(graph, tracked)
    shims, plugins = _file_architectural_roles(sources)

    # Global inbound fan-in per file for hub-penalized (TF-IDF) edge weighting
    file_fan_in: Counter[str] = Counter()
    for p, hops in links.items():
        for hop in hops:
            if hop.direction == "dependent":
                file_fan_in[p] += 1

    def hub_weight(target_path: str) -> float:
        return 1.0 / math.log2(2.0 + file_fan_in.get(target_path, 0))

    findings = []
    for path in sorted(tracked):
        basename = path.rsplit("/", 1)[-1]
        if (_is_test_path(path) or _is_non_architectural_path(path)
                or basename in PROTECTED_FILENAMES or path in shims):
            continue
        home = sub_of[path]
        hops = links.get(path, ())
        if not hops:
            continue

        in_subs: Counter[str] = Counter()
        out_subs: Counter[str] = Counter()
        weighted_by_sub: dict[str, float] = defaultdict(float)
        raw_by_sub: Counter[str] = Counter()
        neighbors_by_sub: dict[str, list[str]] = defaultdict(list)
        inbound_files: set[str] = set()

        for hop in hops:
            if _is_test_path(hop.target) or _is_non_architectural_path(hop.target):
                continue
            target_sub = sub_of.get(hop.target, ".")
            w = hub_weight(hop.target)
            raw_by_sub[target_sub] += 1
            weighted_by_sub[target_sub] += w
            neighbors_by_sub[target_sub].append(hop.target)
            if hop.direction == "dependent":
                in_subs[target_sub] += 1
                inbound_files.add(hop.target)
            else:
                out_subs[target_sub] += 1

        in_total = sum(in_subs.values())
        out_total = sum(out_subs.values())

        # Guard 1: Dynamically loaded flat plugin file with 0 static inbound callers (e.g. pytest built-in plugins)
        if path in plugins and in_total == 0:
            continue
        # Guard 2: Shared multi-subsystem core library (high inbound spread across >= 2 external subsystems)
        external_in_subs = set(in_subs) - {home}
        if len(external_in_subs) >= 2:
            continue
        # Guard 3: Pure leaf utility library (0 outbound dependencies, only provides utilities to others)
        if out_total == 0:
            continue

        total_raw = sum(raw_by_sub.values())
        total_w = sum(weighted_by_sub.values())
        home_raw = raw_by_sub.get(home, 0)
        home_w = weighted_by_sub.get(home, 0.0)

        external = [(sub, weighted_by_sub[sub]) for sub in weighted_by_sub if sub != home and sub != "."]
        if not external:
            continue
        best_sub, best_w = max(external, key=lambda kv: (kv[1], raw_by_sub[kv[0]], kv[0]))
        best_raw = raw_by_sub[best_sub]

        # Guard 4: Private helper called EXCLUSIVELY by its own home subsystem belongs in home!
        if in_subs and set(in_subs) == {home}:
            continue
        # Guard 5: Never break inbound callers in an unrelated third subsystem
        if set(in_subs) - {home, best_sub}:
            continue
        # Guard 6: Root/parent utility layer gravity — never flatten a specialized child subpackage
        # back into its parent package unless the parent is the sole consumer and home has 0 inbound refs
        if home.startswith(best_sub + "/") and (in_subs.get(home, 0) > 0 or in_subs.get(best_sub, 0) == 0):
            continue
        # Guard 7: Parent -> child subpackage cycle guard — never push a parent-package module down
        # into a child subpackage while the parent package itself still imports it (creates parent<->child cycle)
        if best_sub.startswith(home + "/") and in_subs.get(home, 0) > 0:
            continue

        weighted_ratio = best_w / total_w if total_w > 0 else 0.0
        raw_ratio = best_raw / total_raw if total_raw > 0 else 0.0
        net_reduction = best_raw - home_raw

        if best_raw < 2 or net_reduction <= 0 or weighted_ratio < 0.60 or best_w <= 1.25 * home_w:
            continue

        cochange_to_target = 0.0
        if history is not None:
            cc = history.cochange_scores((path,), tracked)
            target_cc = [cc.get(p, 0.0) for p in neighbors_by_sub[best_sub]]
            cochange_to_target = max(target_cc, default=0.0)

        findings.append({
            "kind": "misplaced_file",
            "path": path,
            "current_subsystem": home,
            "recommended_subsystem": best_sub,
            "edges_to_current": home_raw,
            "edges_to_recommended": best_raw,
            "inbound_by_subsystem": dict(in_subs),
            "outbound_by_subsystem": dict(out_subs),
            "total_dependency_edges": total_raw,
            "external_pull_ratio": round(raw_ratio, 4),
            "weighted_pull_ratio": round(weighted_ratio, 4),
            "cross_boundary_edges_reduced": net_reduction,
            "cochange_affinity": round(cochange_to_target, 4),
            "inbound_dependents": sorted(inbound_files)[:8],
            "touched_files": sorted({path, *inbound_files}),
            "intent": f"Move {path} from {home} into {best_sub} to reduce cross-subsystem coupling",
        })

    findings.sort(key=lambda row: (-row["cross_boundary_edges_reduced"], -row["weighted_pull_ratio"], row["path"]))
    return findings[:limit]

