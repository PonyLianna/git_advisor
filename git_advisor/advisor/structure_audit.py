"""Structure-optimization v2: AST-body clone clustering, decorator-aware dead-code detection,
directional TF-IDF misplacement analysis, and import-vs-lazy cycle separation."""

import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import math
from pathlib import Path

import numpy as np

from ..dependency_paths import adjacency
from ..git import Repository
from ..graph import Graph
from ..index import Index
from ..jepa_data import index_identity
from ..placement import repo_path
from ..project_space import words
from ..snapshots import json_sha256
from .calibration import fit_log_cqr_hurdle
from .context_pack import estimate_tokens
from .grounding import CoChangeHistory, subsystem_for
from .outcomes import DEFAULT_HORIZON, causal_file_risk, load_or_mine
from .risk_model import shift_aware_risk


SCHEMA = "structure-optimization-v2"
LLM_PLAN_SCHEMA = "llm-structure-plan-v2"

IGNORE_SYMBOL_NAMES = frozenset({
    "__init__", "__repr__", "__str__", "__eq__", "__hash__", "__len__", "__iter__",
    "__enter__", "__exit__", "main", "setUp", "tearDown", "run", "get", "set",
    "load", "save", "onsubmit", "onclick", "onchange", "render", "close", "open",
})
NON_SYMBOL_KINDS = frozenset({"module", "file", "symlink", "submodule", "table", "endpoint", "request", "router"})
PROTECTED_FILENAMES = frozenset({"__init__.py", "__main__.py", "conftest.py", "setup.py"})
OPTION_REG_CALLS = frozenset({"addoption", "add_argument", "add_option", "addini", "getgroup", "add_argument_group"})
STACK_SENSITIVE_CALLS = frozenset({
    "warn", "warn_explicit", "currentframe", "_getframe", "format_exception",
    "format_stack", "extract_stack", "exc_info",
})
FRAMEWORK_DECORATOR_KEYWORDS = (
    "hookimpl", "hookspec", "fixture", "route", "command", "group", "option",
    "argument", "register", "singledispatch", "overload", "abstractmethod",
    "property", "cached_property", "contextmanager", "asynccontextmanager",
    "receiver", "signal", "task", "job", "endpoint", "api_view", "validator",
    "field_validator", "model_validator", "on_event", "middleware",
    "get", "post", "put", "delete", "patch",
)


def _is_test_path(path: str) -> bool:
    norm = f"/{path.strip('/')}/"
    name = path.rsplit("/", 1)[-1]
    return (
        "/tests/" in norm
        or "/testing/" in norm
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def _tarjan_sccs(nodes: set[str], edges: dict[str, set[str]]) -> list[list[str]]:
    """Find all non-trivial strongly connected components (cycles) deterministically."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(edges.get(v, ())):
            if w not in nodes:
                continue
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for v in sorted(nodes):
        if v not in indices:
            strongconnect(v)
    return sccs


def _normalize_symbol(name: str) -> str:
    return name.rsplit(".", 1)[-1].lstrip("_").lower()


def _under_scope(path: str, scope: str) -> bool:
    scope = scope.strip("/")
    if not scope or scope == ".":
        return True
    return path == scope or path.startswith(scope + "/")


def _load_repo_sources(index: Index, sha: str, scope: str,
                       sources: dict[str, str] | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """Load Python source text at `sha` for AST-body & dead-code verification.

    Returns `(scoped_py_sources, all_py_sources)`. Falls back cleanly to `({}, {})`
    when the underlying Git repository is not accessible on disk.
    """
    if sources is not None:
        all_py = {p: txt for p, txt in sources.items() if p.endswith(".py")}
        scoped_py = {p: txt for p, txt in all_py.items() if _under_scope(p, scope)}
        return scoped_py, all_py

    settings = index.settings()
    candidates = [settings.get("source_name"), settings.get("source_key")]
    for raw in candidates:
        if not raw:
            continue
        candidate = Path(str(raw))
        if not candidate.exists():
            continue
        try:
            repo = Repository(candidate, allow_lazy_fetch=False)
            entries = repo.files(sha, ())
            py_entries = {p: e for p, e in entries.items() if e.kind == "file" and p.endswith(".py")}
            if not py_entries:
                return {}, {}
            blobs = repo.blobs(sorted({e.oid for e in py_entries.values()}))
            all_py = {p: blobs[e.oid].decode("utf-8", errors="replace") for p, e in py_entries.items()}
            scoped_py = {p: txt for p, txt in all_py.items() if _under_scope(p, scope)}
            return scoped_py, all_py
        except (OSError, ValueError):
            continue
    return {}, {}


# ---------------------------------------------------------------------------
# AST normalization helpers for clone & dead-code detection
# ---------------------------------------------------------------------------

def _norm_ast_tokens(node: ast.AST) -> list[str]:
    """Normalize function AST into rename-invariant structural tokens."""
    tokens: list[str] = []
    for child in ast.walk(node):
        kind = type(child).__name__
        if isinstance(child, ast.Constant):
            tokens.append(f"Const:{type(child.value).__name__}")
        elif isinstance(child, ast.Attribute):
            tokens.append(f"Attr:{child.attr}")
        elif isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            tokens.append(f"Call:{child.func.id}")
        elif isinstance(child, ast.Name):
            tokens.append("Var")
        elif kind not in {"Load", "Store", "Del", "alias", "arg", "arguments"}:
            tokens.append(kind)
    return tokens


def _ast_shingles(tokens: list[str], k: int = 4) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + k]) for i in range(len(tokens) - k + 1)} if len(tokens) >= k else set()


def _call_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Name):
                names.append(child.func.id)
            elif isinstance(child.func, ast.Attribute):
                names.append(child.func.attr)
    return names


def _decorator_info(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[list[str], set[str]]:
    """Extract decorator names and any explicit string aliases like `@fixture(name='LineMatcher')`."""
    dec_names: list[str] = []
    aliases: set[str] = set()
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name):
            dec_names.append(target.id.lower())
        elif isinstance(target, ast.Attribute):
            dec_names.append(target.attr.lower())
        if isinstance(dec, ast.Call):
            for kw in dec.keywords:
                if kw.arg in {"name", "alias", "endpoint", "rule"} and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    aliases.add(kw.value.value)
            if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
                # e.g. @click.command("foo") or @register("bar")
                if any(k in (dec_names[-1] if dec_names else "") for k in ("command", "register", "fixture", "option")):
                    aliases.add(dec.args[0].value)
    return dec_names, aliases


def _is_option_registration(func_name: str, calls: list[str]) -> bool:
    if func_name in {"pytest_addoption", "add_arguments", "add_options"}:
        return True
    if not calls:
        return False
    reg_hits = sum(1 for c in calls if c in OPTION_REG_CALLS)
    return reg_hits >= 3 and (reg_hits / len(calls)) >= 0.50


def _collect_graph_call_info(graph: Graph) -> tuple[dict[str, set[str]], set[tuple[str, str]], dict[str, set[str]], dict[str, list[dict]], dict[str, str]]:
    outgoing: dict[str, set[str]] = defaultdict(set)
    direct_calls: set[tuple[str, str]] = set()
    class_bases: dict[str, set[str]] = defaultdict(set)
    callers: dict[str, list[dict]] = defaultdict(list)
    owner_of: dict[str, str] = {}
    for edge in graph.edges.values():
        if edge.relation == "CONTAINS":
            owner_of[edge.target] = edge.source
        elif edge.relation == "INHERITS":
            class_bases[edge.source].add(edge.target)
        if edge.relation in {"CALLS", "IMPORTS", "USES_MODEL", "REFERENCES"}:
            target_node = graph.nodes.get(edge.target)
            if target_node is not None:
                outgoing[edge.source].add(target_node.name)
            if edge.relation == "CALLS":
                direct_calls.add((edge.source, edge.target))
                src_node = graph.nodes.get(edge.source)
                if src_node is not None:
                    callers[edge.target].append({"path": edge.path, "line": edge.line, "caller": src_node.name})
    return outgoing, direct_calls, class_bases, callers, owner_of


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


# ---------------------------------------------------------------------------
# Detector #2: Decorator- & Whole-Repo-Aware Dead-Code Detection
# ---------------------------------------------------------------------------

def _module_all_exports(tree: ast.Module) -> set[str]:
    exports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                    for elt in node.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            exports.add(elt.value)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        exports.add(elt.value)
    return exports


def detect_dead_code(graph: Graph, scoped_sources: dict[str, str],
                     all_sources: dict[str, str] | None = None,
                     *, limit: int = 10, min_lines: int = 3) -> list[dict]:
    """Find genuinely unreferenced top-level functions while respecting decorators, aliases, __all__, and tests."""
    if not scoped_sources:
        return []
    corpus = all_sources if all_sources is not None else scoped_sources

    # Static callers from graph
    static_called: set[tuple[str, str]] = set()
    for edge in graph.edges.values():
        if edge.relation in {"CALLS", "REFERENCES", "HANDLED_BY"}:
            dst = graph.nodes.get(edge.target)
            if dst is not None:
                static_called.add((dst.path, dst.name.rsplit(".", 1)[-1]))

    # Index all AST identifier & parameter & string references across the ENTIRE repository (including tests!)
    ident_files: dict[str, set[str]] = defaultdict(set)
    string_files: dict[str, set[str]] = defaultdict(set)
    parsed_scoped: dict[str, ast.Module] = {}

    for path, text in corpus.items():
        if not path.endswith(".py"):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        if path in scoped_sources:
            parsed_scoped[path] = tree
        # Collect every referenced identifier (Names, Attributes, Import aliases, function arg names for fixtures!)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                ident_files[node.id].add(path)
            elif isinstance(node, ast.Attribute):
                ident_files[node.attr].add(path)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    ident_files[alias.name].add(path)
            elif isinstance(node, ast.arg):
                ident_files[node.arg].add(path)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 80:
                if node.value.isidentifier():
                    string_files[node.value].add(path)

    findings: list[dict] = []
    for path, tree in sorted(parsed_scoped.items()):
        if _is_test_path(path):
            continue
        exports = _module_all_exports(tree)
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            name = node.name
            if name in IGNORE_SYMBOL_NAMES or (name.startswith("__") and name.endswith("__")) or name.startswith(("test_", "pytest_")):
                continue
            if name in exports or (path, name) in static_called:
                continue
            end_line = node.end_lineno or node.lineno
            lines = end_line - node.lineno + 1
            if lines < min_lines:
                continue

            dec_names, aliases = _decorator_info(node)
            # Exclude framework-registered entrypoints / hooks / routes / fixtures
            if any(any(kw in d for kw in FRAMEWORK_DECORATOR_KEYWORDS) for d in dec_names):
                # If decorator registers a fixture or explicit alias, treat as live if alias/name is used OR bare fixture
                if any("fixture" in d for d in dec_names):
                    reg_names = aliases or {name}
                    if any((ident_files.get(rn, set()) - {path}) or (string_files.get(rn, set()) - {path}) for rn in reg_names):
                        continue
                    # Even unreferenced public fixtures are public plugin APIs (e.g. pytester fixtures)
                    if not name.startswith("_"):
                        continue
                else:
                    continue

            # Check cross-file references to the function name (or any decorator alias) across ALL repo files
            lookup_names = {name} | aliases
            other_file_refs = set()
            for ln in lookup_names:
                other_file_refs |= (ident_files.get(ln, set()) - {path})
                other_file_refs |= (string_files.get(ln, set()) - {path})
            if other_file_refs:
                continue

            # Check same-file references OUTSIDE the function's own body (excludes self-recursion)
            same_file_refs = 0
            for other in tree.body:
                if other is node:
                    continue
                for ch in ast.walk(other):
                    if isinstance(ch, ast.Name) and ch.id in lookup_names:
                        same_file_refs += 1
                    elif isinstance(ch, ast.Attribute) and ch.attr in lookup_names:
                        same_file_refs += 1
                    elif isinstance(ch, ast.Constant) and isinstance(ch.value, str) and ch.value in lookup_names:
                        same_file_refs += 1
            if same_file_refs > 0:
                continue

            findings.append({
                "kind": "dead_symbol",
                "name": name,
                "path": path,
                "line": node.lineno,
                "end_line": end_line,
                "lines": lines,
                "is_private": name.startswith("_"),
                "other_file_refs": 0,
                "same_file_refs": 0,
                "touched_files": [path],
                "intent": f"Remove unreferenced dead function {name} ({lines} lines) in {path}",
            })

    findings.sort(key=lambda r: (-r["lines"], r["path"], r["line"]))
    return findings[:limit]


# ---------------------------------------------------------------------------
# Detector #3: Directional Hub-Penalized (TF-IDF) Misplacement Analysis
# ---------------------------------------------------------------------------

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
        if _is_test_path(path) or basename in PROTECTED_FILENAMES or path in shims:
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
            if _is_test_path(hop.target):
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


# ---------------------------------------------------------------------------
# Detector #4: Import-Time vs. Lazy-Import Cycle Separation
# ---------------------------------------------------------------------------

def detect_cycles(graph: Graph, *, scope: str = ".", limit: int = 8,
                  include_lazy: bool = False) -> list[dict]:
    """Detect file-level dependency cycles, separating hard import-time cycles from lazy runtime-call back-edges."""
    tracked = {n.path for n in graph.nodes.values() if n.kind == "file"}
    import_edges: dict[str, set[str]] = defaultdict(set)
    all_edges: dict[str, set[str]] = defaultdict(set)
    edge_counts: Counter[tuple[str, str]] = Counter()
    import_counts: Counter[tuple[str, str]] = Counter()
    edge_evidence: dict[tuple[str, str], dict] = {}

    for edge in graph.edges.values():
        if edge.relation not in {"CALLS", "IMPORTS", "INHERITS"}:
            continue
        src = graph.nodes[edge.source].path
        dst = graph.nodes[edge.target].path
        if src != dst and src in tracked and dst in tracked:
            all_edges[src].add(dst)
            edge_counts[(src, dst)] += 1
            if edge.relation in {"IMPORTS", "INHERITS"}:
                import_edges[src].add(dst)
                import_counts[(src, dst)] += 1
                edge_evidence[(src, dst)] = {"from": src, "to": dst, "relation": edge.relation, "path": edge.path, "line": edge.line}
            else:
                edge_evidence.setdefault((src, dst), {"from": src, "to": dst, "relation": edge.relation, "path": edge.path, "line": edge.line})

    findings: list[dict] = []
    covered_hard: set[frozenset[str]] = set()

    # 1. Hard import-time cycles (IMPORTS / INHERITS only) — severity = high
    for comp in _tarjan_sccs(tracked, import_edges):
        comp_set = set(comp)
        covered_hard.add(frozenset(comp))
        internal_edges = [(u, v) for u in comp for v in import_edges.get(u, ()) if v in comp_set]
        if not internal_edges:
            continue
        weakest = min(internal_edges, key=lambda uv: (import_counts[uv], edge_counts[uv], uv))
        findings.append({
            "kind": "dependency_cycle",
            "cycle_kind": "import_cycle",
            "severity": "high",
            "cycle_size": len(comp),
            "files": comp,
            "internal_edge_count": len(internal_edges),
            "weakest_edge": edge_evidence[weakest] | {"occurrences": edge_counts[weakest]},
            "lazy_back_edges": [],
            "touched_files": sorted({weakest[0], weakest[1]}),
            "intent": f"Break import-time cycle between {weakest[0]} and {weakest[1]} via shared interface or inversion",
        })

    # 2. Optional lazy runtime-call SCCs (coupled only via function-body lazy imports / CALLS edges) — severity = info
    if include_lazy:
        for comp in _tarjan_sccs(tracked, all_edges):
            if frozenset(comp) in covered_hard:
                continue
            comp_set = set(comp)
            internal_all = [(u, v) for u in comp for v in all_edges.get(u, ()) if v in comp_set]
            lazy_back = [
                edge_evidence[(u, v)] | {"occurrences": edge_counts[(u, v)]}
                for u, v in internal_all
                if import_counts[(u, v)] == 0
            ]
            if not internal_all:
                continue
            weakest = min(internal_all, key=lambda uv: (import_counts[uv] > 0, edge_counts[uv], uv))
            findings.append({
                "kind": "dependency_cycle",
                "cycle_kind": "lazy_runtime_coupling",
                "severity": "info",
                "cycle_size": len(comp),
                "files": comp,
                "internal_edge_count": len(internal_all),
                "weakest_edge": edge_evidence[weakest] | {"occurrences": edge_counts[weakest]},
                "lazy_back_edges": lazy_back[:6],
                "touched_files": sorted({weakest[0], weakest[1]}),
                "intent": f"Review lazy runtime back-edge between {weakest[0]} and {weakest[1]} coupling {len(comp)}-file SCC",
            })

    findings.sort(key=lambda row: (row["severity"] != "high", row["cycle_size"], row["weakest_edge"]["occurrences"], row["files"][0]))
    return findings[:limit]


# ---------------------------------------------------------------------------
# Multi-objective Pareto ranking & end-to-end orchestration
# ---------------------------------------------------------------------------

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
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'jepa_verifications'"
    ).fetchone()
    if has_verif:
        for row in index.connection.execute(
            "SELECT verification_id, candidate_id, kind, verdict, recorded_at "
            "FROM jepa_verifications WHERE base_sha = ? ORDER BY recorded_at DESC LIMIT 25",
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
