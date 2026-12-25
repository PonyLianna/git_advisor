"""AST-body structural clone detection and clustering."""

import ast
from collections import Counter, defaultdict
import math

import networkx as nx

from git_advisor.application.grounding import CoChangeHistory
from git_advisor.core.graph import Graph

from .shared import (
    IGNORE_SYMBOL_NAMES,
    NON_SYMBOL_KINDS,
    STACK_SENSITIVE_CALLS,
    _ast_shingles,
    _call_names,
    _collect_graph_call_info,
    _decorator_info,
    _is_option_registration,
    _is_test_path,
    _norm_ast_tokens,
    _normalize_symbol,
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
    clone_graph = nx.Graph()
    clone_graph.add_edges_from(qualifying_edges.keys())
    tracked = {n.path for n in graph.nodes.values() if n.kind == "file"}
    findings: list[dict] = []

    for comp in sorted((sorted(c) for c in nx.connected_components(clone_graph)), key=lambda c: c[0]):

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
    """Find structural code clones via normalized AST-body shingles (requires source blobs)."""
    if not sources:
        return []
    return _detect_duplicates_ast(
        graph, history, sources, scope=scope, limit=limit,
        min_stmts=min_stmts, min_jaccard=min_jaccard,
    )

