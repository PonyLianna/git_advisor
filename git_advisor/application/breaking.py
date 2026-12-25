"""Public API breaking-change detection over graph deltas and Python AST signatures."""

import ast

from git_advisor.application.audit.shared import IGNORE_SYMBOL_NAMES, NON_SYMBOL_KINDS
from git_advisor.core.census import classify_file
from git_advisor.core.graph import Graph


SCHEMA = "breaking-api-v1"
PUBLIC_SYMBOL_KINDS = frozenset({"function", "class", "orm_model"})


def _is_public(name: str) -> bool:
    if not name:
        return False
    parts = name.split(".")
    if any(part.startswith("_") for part in parts):
        return False
    return parts[-1] not in IGNORE_SYMBOL_NAMES


def _params(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[dict]:
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    rows: list[dict] = []
    for index, (arg, default) in enumerate(zip(positional, defaults, strict=True)):
        kind = "posonly" if index < len(args.posonlyargs) else "arg"
        rows.append({"name": arg.arg, "kind": kind, "has_default": default is not None})
    if args.vararg is not None:
        rows.append({"name": args.vararg.arg, "kind": "vararg", "has_default": True})
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        rows.append({"name": arg.arg, "kind": "kwonly", "has_default": default is not None})
    if args.kwarg is not None:
        rows.append({"name": args.kwarg.arg, "kind": "kwarg", "has_default": True})
    return rows


def function_signatures(text: str) -> dict[str, list[dict]]:
    """Map qualified Python function/method names to compact parameter signatures."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {}
    result: dict[str, list[dict]] = {}

    def visit_statements(statements: list[ast.stmt], prefix: str) -> None:
        for node in statements:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                result[f"{prefix}{node.name}"] = _params(node)
            elif isinstance(node, ast.ClassDef):
                visit_statements(node.body, f"{prefix}{node.name}.")

    visit_statements(tree.body, "")
    return result


def _signature_breaking(before: list[dict], after: list[dict]) -> tuple[bool, str | None]:
    before_by_name = {row["name"]: row for row in before}
    after_by_name = {row["name"]: row for row in after}
    for row in before:
        candidate = after_by_name.get(row["name"])
        if candidate is None:
            return True, f"parameter {row['name']!r} removed or renamed"
        if candidate["kind"] != row["kind"]:
            return True, f"parameter {row['name']!r} changed kind {row['kind']}->{candidate['kind']}"
        if row["has_default"] and not candidate["has_default"]:
            return True, f"parameter {row['name']!r} lost its default value"
    for row in after:
        if row["name"] in before_by_name:
            continue
        if row["kind"] in {"vararg", "kwarg"} or row["has_default"]:
            continue
        return True, f"new required parameter {row['name']!r} added"
    before_pos = [row["name"] for row in before if row["kind"] in {"posonly", "arg"}]
    after_pos = [row["name"] for row in after if row["kind"] in {"posonly", "arg"}]
    shared = [name for name in before_pos if name in after_pos]
    if [name for name in after_pos if name in before_by_name] != shared:
        return True, "positional parameter order changed"
    return False, None


def _is_api_tracked_path(path: str) -> bool:
    if path.casefold().endswith(".ipynb"):
        return False
    return classify_file(path).role not in {"generated", "fixture"}


def detect_breaking_api(before: Graph, after: Graph, *, before_sources: dict[str, str] | None = None,
                        after_sources: dict[str, str] | None = None) -> list[dict]:
    """Detect removed/renamed public symbols, changed signatures, endpoints, and ORM models.

    Nodes are matched by stable (path, kind, name) identity so graphs built with different
    lineage key suffixes (indexed snapshots vs live worktree extraction) compare correctly.
    """
    issues: list[dict] = []
    before_nodes = {(node.path, node.kind, node.name): node for node in before.nodes.values()
                    if _is_api_tracked_path(node.path)}
    after_nodes = {(node.path, node.kind, node.name): node for node in after.nodes.values()
                   if _is_api_tracked_path(node.path)}
    added = [after_nodes[key] for key in sorted(after_nodes.keys() - before_nodes.keys())]
    removed = [before_nodes[key] for key in sorted(before_nodes.keys() - after_nodes.keys())]
    added_symbols = {(row.path, row.kind, row.name): row for row in added if row.kind in PUBLIC_SYMBOL_KINDS}
    added_endpoints = [row for row in added if row.kind == "endpoint"]

    for node in removed:
        kind = node.kind
        name = node.name
        path = node.path
        if kind in PUBLIC_SYMBOL_KINDS:
            if not _is_public(name):
                continue
            replacement = next((candidate for key, candidate in sorted(added_symbols.items())
                                if key[0] == path and key[1] == kind and candidate.name != name), None)
            if replacement is not None:
                issues.append({
                    "kind": "likely_rename", "breaking": True, "symbol": name, "path": path,
                    "line": node.line, "replacement": replacement.name,
                    "detail": f"{name!r} removed and {replacement.name!r} added in the same file.",
                })
            elif kind == "orm_model":
                issues.append({
                    "kind": "removed_orm_model", "breaking": True, "symbol": name, "path": path,
                    "line": node.line, "detail": f"ORM model {name!r} was removed.",
                })
            else:
                issues.append({
                    "kind": "removed_public_symbol", "breaking": True, "symbol": name, "path": path,
                    "line": node.line, "detail": f"Public {kind} {name!r} was removed.",
                })
        elif kind == "endpoint":
            added_here = [candidate for candidate in added_endpoints
                          if candidate.path == path and candidate.name != name]
            if added_here:
                issues.append({
                    "kind": "changed_endpoint", "breaking": True, "symbol": name, "path": path,
                    "line": node.line, "replacement": added_here[0].name,
                    "detail": f"FastAPI endpoint {name!r} changed to {added_here[0].name!r}.",
                })
            else:
                issues.append({
                    "kind": "removed_endpoint", "breaking": True, "symbol": name, "path": path,
                    "line": node.line, "detail": f"FastAPI endpoint {name!r} was removed.",
                })
        elif kind in NON_SYMBOL_KINDS:
            continue

    if before_sources and after_sources:
        for path in sorted(before_sources.keys() & after_sources.keys()):
            before_sigs = function_signatures(before_sources[path])
            after_sigs = function_signatures(after_sources[path])
            for name in sorted(before_sigs.keys() & after_sigs.keys()):
                parts = name.split(".")
                leaf = parts[-1]
                public_ctor = (leaf == "__init__" and len(parts) > 1
                               and all(not part.startswith("_") for part in parts[:-1]))
                if leaf.startswith("_") and not public_ctor:
                    continue
                changed, detail = _signature_breaking(before_sigs[name], after_sigs[name])
                if changed:
                    issues.append({
                        "kind": "signature_changed", "breaking": True, "symbol": name, "path": path,
                        "line": 1, "detail": detail,
                    })

    # Deduplicate deterministically
    unique: dict[tuple, dict] = {}
    for issue in issues:
        key = (issue["kind"], issue["path"], issue["symbol"])
        unique.setdefault(key, issue)
    return [unique[key] for key in sorted(unique)]


def breaking_summary(issues: list[dict]) -> dict:
    return {"schema": SCHEMA, "breaking": bool(issues), "count": len(issues), "issues": issues}
