"""AST-body structural clone detection and clustering."""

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


def _detect_duplicates_ast(graph: Graph, history: CoChangeHistory | None, sources: dict[str, str],
                           *, scope: str = ".", limit: int = 12, min_stmts: int = 5,
                           min_jaccard: float = 0.50) -> list[dict]:
    """AST-body normalized-shingle clone detector with connected-component clustering and risk flags."""
    _, direct_calls, _, callers_by_id, _ = _collect_graph_call_info(graph)
    node_by_loc: dict[tuple[str, str], str] = {}
    for n in graph.nodes.values():
        if n.kind not in NON_SYMBOL_KINDS:
            node_by_loc[(n.path, n.name)] = n.id
            node_by_loc.setdefault((n.path, n.name.rsplit(".", 1)[-1]), n.id)

    funcs: list[dict] = []
    for path, text in sorted(sources.items()):
        if not path.endswith(".py") or _is_test_path(path):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue

        def walk_body(body: list[ast.stmt], owner: str | None = None) -> None:
            for node in body:
                if isinstance(node, ast.ClassDef):
                    walk_body(node.body, node.name)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = node.name
                    if (name.startswith("__") and name.endswith("__")) or name.startswith("test_"):
                        continue
                    stmts = sum(1 for ch in ast.walk(node) if isinstance(ch, ast.stmt))
                    end_line = node.end_lineno or node.lineno
                    lines = max(1, end_line - node.lineno + 1)
                    calls = _call_names(node)
                    if _is_option_registration(name, calls):
                        continue
                    dec_names, _ = _decorator_info(node)
                    is_hook = name.startswith("pytest_") or any("hook" in d for d in dec_names)
                    is_fixture = any("fixture" in d for d in dec_names)
                    is_property = any(d in {"property", "cached_property"} for d in dec_names)
                    stack_sensitive = any(c in STACK_SENSITIVE_CALLS for c in calls)
                    tokens = _norm_ast_tokens(node)
                    shingles = _ast_shingles(tokens, 4)
                    qname = f"{owner}.{name}" if owner else name
                    nid = node_by_loc.get((path, qname)) or node_by_loc.get((path, name)) or f"ast:{path}::{qname}"
                    funcs.append({
                        "id": nid,
                        "path": path,
                        "owner": owner,
                        "name": name,
                        "qname": qname,
                        "norm": _normalize_symbol(name),
                        "line": node.lineno,
                        "end_line": end_line,
                        "lines": lines,
                        "stmts": stmts,
                        "calls": set(calls),
                        "tokens": tuple(tokens),
                        "shingles": shingles,
                        "is_hook": is_hook,
                        "is_fixture": is_fixture,
                        "is_property": is_property,
                        "stack_sensitive": stack_sensitive,
                        "caller_count": len(callers_by_id.get(nid, ())),
                        "callers": callers_by_id.get(nid, ()),
                    })

        walk_body(tree.body)

    # 1. Substantial AST-shingle pairs (cross-file and within-file)
    eligible_idx = [i for i, f in enumerate(funcs) if f["stmts"] >= min_stmts and len(f["shingles"]) >= 10]
    sfreq = Counter(s for i in eligible_idx for s in funcs[i]["shingles"])
    inv: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i in eligible_idx:
        for s in funcs[i]["shingles"]:
            if 2 <= sfreq[s] <= 40:
                inv[s].append(i)

    pair_hits: Counter[tuple[int, int]] = Counter()
    for idxs in inv.values():
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                pair_hits[(idxs[a], idxs[b])] += 1

    qualifying_edges: dict[tuple[int, int], float] = {}
    for (i, j), _ in pair_hits.most_common(4000):
        fa, fb = funcs[i], funcs[j]
        # Skip nested functions within the same file
        if fa["path"] == fb["path"] and not (fa["end_line"] < fb["line"] or fb["end_line"] < fa["line"]):
            continue
        # Skip direct delegation wrappers
        if (fa["id"], fb["id"]) in direct_calls or (fb["id"], fa["id"]) in direct_calls:
            continue
        if fb["name"] in fa["calls"] or fa["name"] in fb["calls"]:
            continue
        # Skip distinct pluggy hooks on the same class/file (required distinct hook names)
        if fa["is_hook"] and fb["is_hook"] and fa["path"] == fb["path"] and fa["name"] != fb["name"]:
            continue
        union = fa["shingles"] | fb["shingles"]
        jacc = len(fa["shingles"] & fb["shingles"]) / len(union) if union else 0.0
        min_s = min(fa["stmts"], fb["stmts"])
        min_l = min(fa["lines"], fb["lines"])
        if min_s >= 8:
            if jacc < min_jaccard:
                continue
        else:
            # Tight gate for short 5-7 statement pairs to avoid tiny low-ROI helpers like hasinit/hasnew
            if jacc < max(0.75, min_jaccard) or min_l < 6:
                continue
        qualifying_edges[(i, j)] = jacc

    # 2. Short exact-AST cross-file utility clones (2 <= stmts < min_stmts, exact normalized name + identical AST)
    short_by_norm: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(funcs):
        if 2 <= f["stmts"] < min_stmts and not f["is_hook"] and not f["is_property"] and f["calls"]:
            if f["name"] not in IGNORE_SYMBOL_NAMES and len(f["name"]) >= 4:
                short_by_norm[f["norm"]].append(i)
    for idxs in short_by_norm.values():
        if not (2 <= len(idxs) <= 10):
            continue
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                i, j = idxs[a], idxs[b]
                fa, fb = funcs[i], funcs[j]
                if fa["path"] == fb["path"]:
                    continue
                if (fa["id"], fb["id"]) in direct_calls or (fb["id"], fa["id"]) in direct_calls:
                    continue
                if fb["name"] in fa["calls"] or fa["name"] in fb["calls"]:
                    continue
                if fa["tokens"] == fb["tokens"]:
                    qualifying_edges[(min(i, j), max(i, j))] = 1.0

    # 3. Cluster pairs into connected components to prevent N-choose-2 clique inflation
    adj_clones: dict[int, set[int]] = defaultdict(set)
    for i, j in qualifying_edges:
        adj_clones[i].add(j)
        adj_clones[j].add(i)

    visited: set[int] = set()
    tracked = {n.path for n in graph.nodes.values() if n.kind == "file"}
    findings: list[dict] = []

    for start in sorted(adj_clones):
        if start in visited:
            continue
        comp: list[int] = []
        queue = [start]
        visited.add(start)
        while queue:
            cur = queue.pop()
            comp.append(cur)
            for nxt in sorted(adj_clones[cur]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        comp.sort()

        # Select strongest pair inside the component as representative
        comp_pairs = [
            (qualifying_edges[(min(a, b), max(a, b))], a, b)
            for idx_a, a in enumerate(comp)
            for b in comp[idx_a + 1:]
            if (min(a, b), max(a, b)) in qualifying_edges
        ]
        best_jacc, ia, ib = max(comp_pairs, key=lambda t: (t[0], funcs[t[1]]["stmts"] + funcs[t[2]]["stmts"]))
        fa, fb = funcs[ia], funcs[ib]
        keep, retire = (fa, fb) if (fa["caller_count"], fa["stmts"], fa["path"]) >= (fb["caller_count"], fb["stmts"], fb["path"]) else (fb, fa)

        members = [funcs[idx] for idx in comp]
        distinct_paths = sorted({m["path"] for m in members})
        clone_scope = "cross_file" if len(distinct_paths) > 1 else "within_file"
        any_fixture = any(m["is_fixture"] for m in members)
        any_hook = any(m["is_hook"] for m in members)
        stack_sensitive = any(m["stack_sensitive"] for m in members)

        shared_calls = sorted(keep["calls"] & retire["calls"])[:6]
        callee_union = keep["calls"] | retire["calls"]
        callee_j = len(keep["calls"] & retire["calls"]) / len(callee_union) if callee_union else 0.0
        cochange = 0.0
        if history is not None and keep["path"] != retire["path"]:
            cochange = history.cochange_scores((keep["path"],), tracked).get(retire["path"], 0.0)

        warnings_list: list[str] = []
        if stack_sensitive:
            warnings_list.append("Calls stack/warning-sensitive APIs (warnings.warn/traceback/frame); verify exact warning lines & tracebacks under test suite.")
        if any_fixture:
            warnings_list.append("Public pytest fixture wrappers; keep distinct fixture names and extract only a shared internal helper.")
        strategy = "extract_shared_helper" if (any_fixture or any_hook or len(comp) > 2 or stack_sensitive) else "consolidate_and_retire"

        touched = sorted({*distinct_paths, *(c["path"] for c in retire["callers"])})
        intent = (
            f"Extract shared helper for {len(comp)} cloned functions ({', '.join(m['qname'] for m in members[:3])})"
            if strategy == "extract_shared_helper"
            else f"Consolidate duplicate function {retire['qname']} in {retire['path']} into {keep['qname']} in {keep['path']}"
        )

        findings.append({
            "kind": "duplicate_symbol",
            "detection_mode": "ast_body_shingles",
            "clone_scope": clone_scope,
            "similarity": round(best_jacc, 4),
            "body_jaccard": round(best_jacc, 4),
            "exact_name_match": keep["norm"] == retire["norm"],
            "callee_jaccard": round(callee_j, 4),
            "shared_callees": shared_calls,
            "cochange_affinity": round(cochange, 4),
            "cluster_size": len(comp),
            "cluster_members": [
                {"name": m["qname"], "path": m["path"], "line": m["line"], "stmts": m["stmts"], "lines": m["lines"]}
                for m in members[:8]
            ],
            "stack_sensitive": stack_sensitive,
            "refactor_strategy": strategy,
            "behavioral_warning": " ".join(warnings_list) if warnings_list else None,
            "keep": {"id": keep["id"], "name": keep["qname"], "path": keep["path"], "line": keep["line"], "callers": keep["caller_count"], "stmts": keep["stmts"]},
            "retire": {"id": retire["id"], "name": retire["qname"], "path": retire["path"], "line": retire["line"], "callers": retire["caller_count"], "stmts": retire["stmts"]},
            "affected_call_sites": retire["callers"][:8],
            "touched_files": touched,
            "intent": intent,
        })

    # Rank safe high-impact clones first; demote stack-sensitive ones slightly
    findings.sort(key=lambda r: (
        r["stack_sensitive"],
        -round(r["body_jaccard"] * math.log2(2 + r["keep"]["stmts"] + r["retire"]["stmts"]), 4),
        -r["cluster_size"],
        r["retire"]["path"],
        r["retire"]["name"],
    ))
    return findings[:limit]


def detect_duplicates(graph: Graph, history: CoChangeHistory | None,
                      *, scope: str = ".", limit: int = 12,
                      sources: dict[str, str] | None = None,
                      min_stmts: int = 5, min_jaccard: float = 0.50) -> list[dict]:
    """Find structural code clones via normalized AST-body shingles (or hardened graph fallback)."""
    if sources:
        return _detect_duplicates_ast(
            graph, history, sources, scope=scope, limit=limit,
            min_stmts=min_stmts, min_jaccard=min_jaccard,
        )

    # Hardened graph-only fallback when source blobs are unavailable
    outgoing, direct_calls, class_bases, callers, owner_of = _collect_graph_call_info(graph)
    symbols = []
    for node in graph.nodes.values():
        if node.kind in NON_SYMBOL_KINDS:
            continue
        leaf = node.name.rsplit(".", 1)[-1]
        if leaf in IGNORE_SYMBOL_NAMES or leaf.lower() in IGNORE_SYMBOL_NAMES or leaf.startswith(("test_", "pytest_")) or len(leaf) < 4:
            continue
        if _is_test_path(node.path):
            continue
        tokens = set(words(leaf))
        if not tokens:
            continue
        symbols.append({
            "id": node.id, "name": node.name, "leaf": leaf, "norm": _normalize_symbol(leaf),
            "kind": node.kind, "path": node.path, "line": node.line,
            "tokens": tokens, "callees": outgoing.get(node.id, set()),
            "caller_count": len(callers.get(node.id, ())), "callers": callers.get(node.id, ()),
        })

    by_norm: dict[str, list[dict]] = defaultdict(list)
    for sym in symbols:
        by_norm[sym["norm"]].append(sym)
    pos_by_id = {sym["id"]: idx for idx, sym in enumerate(symbols)}
    candidate_pairs: set[tuple[int, int]] = set()
    for group in by_norm.values():
        if 2 <= len(group) <= 12:
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    if group[i]["path"] != group[j]["path"] and group[i]["kind"] == group[j]["kind"]:
                        a, b = pos_by_id[group[i]["id"]], pos_by_id[group[j]["id"]]
                        candidate_pairs.add((min(a, b), max(a, b)))

    tracked = {n.path for n in graph.nodes.values() if n.kind == "file"}
    findings = []
    for i, j in sorted(candidate_pairs):
        left, right = symbols[i], symbols[j]
        if (left["id"], right["id"]) in direct_calls or (right["id"], left["id"]) in direct_calls:
            continue
        left_owner, right_owner = owner_of.get(left["id"]), owner_of.get(right["id"])
        if left_owner and right_owner:
            if (class_bases.get(left_owner, set()) & class_bases.get(right_owner, set())) or (left_owner in class_bases.get(right_owner, set())) or (right_owner in class_bases.get(left_owner, set())):
                continue
        callee_union = left["callees"] | right["callees"]
        callee_j = (len(left["callees"] & right["callees"]) / len(callee_union)) if callee_union else 0.0
        if callee_j < 0.25:
            continue
        cochange = history.cochange_scores((left["path"],), tracked).get(right["path"], 0.0) if history is not None else 0.0
        similarity = 0.45 + 0.35 * callee_j + 0.20 * cochange
        keep, retire = (left, right) if (left["caller_count"], left["path"]) >= (right["caller_count"], right["path"]) else (right, left)
        findings.append({
            "kind": "duplicate_symbol",
            "detection_mode": "graph_fallback",
            "clone_scope": "cross_file",
            "similarity": round(min(1.0, similarity), 4),
            "body_jaccard": None,
            "exact_name_match": True,
            "callee_jaccard": round(callee_j, 4),
            "shared_callees": sorted(left["callees"] & right["callees"])[:6],
            "cochange_affinity": round(cochange, 4),
            "cluster_size": 2,
            "cluster_members": [
                {"name": keep["name"], "path": keep["path"], "line": keep["line"]},
                {"name": retire["name"], "path": retire["path"], "line": retire["line"]},
            ],
            "stack_sensitive": False,
            "refactor_strategy": "consolidate_and_retire",
            "behavioral_warning": None,
            "keep": {"id": keep["id"], "name": keep["name"], "path": keep["path"], "line": keep["line"], "callers": keep["caller_count"]},
            "retire": {"id": retire["id"], "name": retire["name"], "path": retire["path"], "line": retire["line"], "callers": retire["caller_count"]},
            "affected_call_sites": retire["callers"][:8],
            "touched_files": sorted({keep["path"], retire["path"], *(c["path"] for c in retire["callers"])}),
            "intent": f"Consolidate duplicate {retire['kind']} {retire['name']} in {retire['path']} into {keep['name']} in {keep['path']}",
        })
    findings.sort(key=lambda row: (-row["similarity"], -row["callee_jaccard"], row["retire"]["path"], row["retire"]["name"]))
    return findings[:limit]

