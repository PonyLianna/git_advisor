"""Deterministic static performance hotspot detector (Python AST rulepack)."""

from __future__ import annotations

import ast
from typing import Any

from git_advisor.application.audit.shared import _is_test_path


_HOT_TORCH_FUNC_TOKENS = ("forward", "decode", "step", "generate", "sample", "infer")
_SYNC_METHODS = frozenset({"item", "cpu", "tolist", "numpy", "any", "all"})


def _dotted_call(node: ast.Call) -> str:
    func = node.func
    parts: list[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        parts.append(func.id)
    return ".".join(reversed(parts))


def _imports_torch(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name == "torch" or a.name.startswith("torch.") for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module == "torch" or (node.module or "").startswith("torch.")):
            return True
    return False


def _is_hot_torch_fn(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _HOT_TORCH_FUNC_TOKENS)


def detect_perf_hotspots(
    sources: dict[str, str],
    *,
    profile: str | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Detect high-confidence static performance anti-patterns in Python sources.

    Auto-activates on modules using `torch` or `ProcessPoolExecutor` unless `profile == 'off'`.
    """
    if (profile or "").strip().lower() == "off":
        return []

    findings: list[dict[str, Any]] = []
    for path, text in sorted(sources.items()):
        if not path.endswith(".py") or _is_test_path(path):
            continue
        if "ProcessPoolExecutor" not in text and "torch" not in text:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        has_torch = _imports_torch(tree)

        def scan_function(fn: ast.FunctionDef | ast.AsyncFunctionDef, owner: str | None) -> None:
            qname = f"{owner}.{fn.name}" if owner else fn.name
            hot_fn = has_torch and _is_hot_torch_fn(fn.name)
            is_init = fn.name in {"__init__", "__post_init__", "setup", "warmup"}
            seen_rules: set[str] = set()

            def visit_node(node: ast.AST, in_loop: bool) -> None:
                next_loop = in_loop or isinstance(node, (ast.For, ast.AsyncFor, ast.While))
                if isinstance(node, ast.Call):
                    dotted = _dotted_call(node)
                    leaf = dotted.rsplit(".", 1)[-1] if dotted else ""

                    # 1. ProcessPoolExecutor created inside a function/loop (Windows spawn storm)
                    if leaf == "ProcessPoolExecutor" and "process_pool_in_function" not in seen_rules:
                        seen_rules.add("process_pool_in_function")
                        findings.append({
                            "kind": "perf_hotspot",
                            "rule": "process_pool_in_function",
                            "severity": "high" if in_loop else "medium",
                            "name": qname,
                            "path": path,
                            "line": int(getattr(node, "lineno", fn.lineno)),
                            "touched_files": [path],
                            "intent": (
                                f"Hoist ProcessPoolExecutor out of {qname} in {path}:{node.lineno} "
                                "into a persistent module/class pool to avoid Windows spawn overhead"
                            ),
                            "detail": "Creating ProcessPoolExecutor inside a function spawns fresh worker processes on every call.",
                        })

                    # 2. torch.cat inside a loop (O(N^2) reallocation + breaks CUDA Graphs)
                    if has_torch and in_loop and dotted in {"torch.cat", "torch.concat", "cat"} and "torch_cat_in_loop" not in seen_rules:
                        seen_rules.add("torch_cat_in_loop")
                        findings.append({
                            "kind": "perf_hotspot",
                            "rule": "torch_cat_in_loop",
                            "severity": "high",
                            "name": qname,
                            "path": path,
                            "line": int(getattr(node, "lineno", fn.lineno)),
                            "touched_files": [path],
                            "intent": (
                                f"Replace in-loop {dotted} in {qname} ({path}:{node.lineno}) "
                                "with pre-allocated buffer writes or post-loop concatenation"
                            ),
                            "detail": "Calling torch.cat inside a loop reallocates tensors each step and breaks CUDA Graphs.",
                        })

                    # 3. GPU -> CPU sync inside hot forward/decode/step functions
                    if (
                        hot_fn
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr in _SYNC_METHODS
                        and "gpu_cpu_sync_in_hot_path" not in seen_rules
                    ):
                        seen_rules.add("gpu_cpu_sync_in_hot_path")
                        findings.append({
                            "kind": "perf_hotspot",
                            "rule": "gpu_cpu_sync_in_hot_path",
                            "severity": "high",
                            "name": qname,
                            "path": path,
                            "line": int(getattr(node, "lineno", fn.lineno)),
                            "touched_files": [path],
                            "intent": (
                                f"Eliminate host-device sync (.{node.func.attr}()) inside hot path "
                                f"{qname} ({path}:{node.lineno})"
                            ),
                            "detail": f"Calling .{node.func.attr}() inside {qname} forces a GPU-to-CPU synchronization stall.",
                        })

                    # 4. Uncached torch.compile inside non-init function
                    if (
                        has_torch
                        and not is_init
                        and dotted == "torch.compile"
                        and "uncached_torch_compile" not in seen_rules
                    ):
                        seen_rules.add("uncached_torch_compile")
                        findings.append({
                            "kind": "perf_hotspot",
                            "rule": "uncached_torch_compile",
                            "severity": "medium",
                            "name": qname,
                            "path": path,
                            "line": int(getattr(node, "lineno", fn.lineno)),
                            "touched_files": [path],
                            "intent": (
                                f"Cache torch.compile() outside {qname} ({path}:{node.lineno}) "
                                "so compiled graphs are reused across calls"
                            ),
                            "detail": "Calling torch.compile inside a runtime helper triggers repeated graph compilation.",
                        })

                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    visit_node(child, next_loop)

            for stmt in fn.body:
                visit_node(stmt, False)

        def walk_body(stmts: list[ast.stmt], owner: str | None = None) -> None:
            for stmt in stmts:
                if isinstance(stmt, ast.ClassDef):
                    walk_body(stmt.body, stmt.name)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    scan_function(stmt, owner)

        walk_body(tree.body)

    findings.sort(key=lambda row: (0 if row["severity"] == "high" else 1, row["path"], row["line"]))
    return findings[:limit]


class PerfRule:
    kind = "perf_hotspot"

    def __init__(self, *, profile: str | None = None):
        self.profile = profile

    def analyze(self, context) -> list[dict[str, Any]]:
        return detect_perf_hotspots(context.scope_sources or {}, profile=self.profile)
