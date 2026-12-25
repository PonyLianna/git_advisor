"""Compact AST contract diff for near-clone pairs (catches subtle behavioral/filter drift)."""

from __future__ import annotations

import ast
from typing import Any


def _extract_fn_node(source: str, line: int, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    leaf = name.rsplit(".", 1)[-1]
    best: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    best_dist = 10**9
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == leaf:
            dist = abs(int(node.lineno) - int(line))
            if dist < best_dist:
                best = node
                best_dist = dist
    return best


def _fn_signature_facets(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Any]:
    literals: set[str] = set()
    calls: set[str] = set()
    branches = 0
    for node in ast.walk(fn):
        if isinstance(node, (ast.If, ast.Try, ast.For, ast.AsyncFor, ast.While)):
            branches += 1
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                s = node.value.strip()
                if 1 <= len(s) <= 48 and "\n" not in s:
                    literals.add(repr(s))
            elif isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                literals.add(str(node.value))
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                calls.add(func.id)
            elif isinstance(func, ast.Attribute):
                calls.add(func.attr)
    # Remove docstring literal if present
    doc = ast.get_docstring(fn)
    if doc:
        literals.discard(repr(doc.strip()))
    return {"literals": literals, "calls": calls, "branches": branches}


def ast_contract_diff(
    keep_source: str,
    keep_line: int,
    keep_name: str,
    retire_source: str,
    retire_line: int,
    retire_name: str,
) -> dict[str, Any] | None:
    """Return a compact AST contract diff between two near-clone functions, or None if identical."""
    fn_a = _extract_fn_node(keep_source, keep_line, keep_name)
    fn_b = _extract_fn_node(retire_source, retire_line, retire_name)
    if fn_a is None or fn_b is None:
        return None
    fa = _fn_signature_facets(fn_a)
    fb = _fn_signature_facets(fn_b)

    only_a_lit = sorted(fa["literals"] - fb["literals"])[:8]
    only_b_lit = sorted(fb["literals"] - fa["literals"])[:8]
    only_a_calls = sorted(fa["calls"] - fb["calls"])[:8]
    only_b_calls = sorted(fb["calls"] - fa["calls"])[:8]
    branch_delta = int(fa["branches"]) - int(fb["branches"])

    if not (only_a_lit or only_b_lit or only_a_calls or only_b_calls or branch_delta):
        return None

    parts: list[str] = []
    if only_a_lit or only_b_lit:
        parts.append(f"literals(+{len(only_a_lit)}/-{len(only_b_lit)})")
    if only_a_calls or only_b_calls:
        parts.append(f"calls(+{len(only_a_calls)}/-{len(only_b_calls)})")
    if branch_delta:
        parts.append(f"branches({branch_delta:+d})")
    return {
        "only_in_keep_literals": only_a_lit,
        "only_in_retire_literals": only_b_lit,
        "only_in_keep_calls": only_a_calls,
        "only_in_retire_calls": only_b_calls,
        "branch_count_delta": branch_delta,
        "summary": ", ".join(parts),
    }


def annotate_clone_drift(duplicates: list[dict[str, Any]], sources: dict[str, str]) -> list[dict[str, Any]]:
    """Attach compact `contract_diff` to detected clone pairs (`sim >= 0.50`) whose literals/calls/branches diverge."""
    drifts: list[dict[str, Any]] = []
    for dup in duplicates:
        sim = float(dup.get("similarity", 0.0))
        if sim < 0.50:
            continue
        keep = dup.get("keep") or {}
        retire = dup.get("retire") or {}
        src_a = sources.get(keep.get("path", ""))
        src_b = sources.get(retire.get("path", ""))
        if not src_a or not src_b:
            continue
        diff = ast_contract_diff(
            src_a, int(keep.get("line", 1)), str(keep.get("name", "")),
            src_b, int(retire.get("line", 1)), str(retire.get("name", "")),
        )
        if diff:
            dup["contract_diff"] = diff
            drifts.append({
                "kind": "clone_drift",
                "keep": f"{keep.get('path')}:{keep.get('name')}",
                "retire": f"{retire.get('path')}:{retire.get('name')}",
                "similarity": sim,
                "contract_diff": diff,
            })
    return drifts


class CloneDriftRule:
    kind = "clone_drift"

    def analyze(self, context) -> list[dict[str, Any]]:
        from git_advisor.application.audit.clones import detect_duplicates

        sources = context.scope_sources or {}
        dups = detect_duplicates(context.graph, context.history, scope=context.scope, sources=sources or None)
        return annotate_clone_drift(dups, sources)
