"""Shared constants, AST normalization, and graph call helpers for structural audit."""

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

