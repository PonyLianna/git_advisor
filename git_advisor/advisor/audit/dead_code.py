"""Decorator- and whole-repo-aware dead-code detection."""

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

