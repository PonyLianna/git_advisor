"""Automatic targeted regression test selection from reverse dependencies, co-change, paths, and symbols."""

import ast
from collections import defaultdict
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

from git_advisor.core.direction import HALF_LIFE
from git_advisor.core.census import TEST_DIRS, classify_file, is_test_path
from git_advisor.core.graph import Graph
from git_advisor.core.index import Index, index_identity
from git_advisor.domain.normalization import repo_path
from git_advisor.domain.normalization import words
from git_advisor.core.snapshots import json_sha256
from git_advisor.application.audit import _ast_shingles, _load_repo_sources, _norm_ast_tokens, optimize_structure


SCHEMA = "test-selection-v1"
EXTRA_EXCLUDE_TEST_DIRS = frozenset({"example_scripts", "data", "snapshots", "samples", "resources"})
EXCLUDE_TEST_FILES = frozenset({"__init__.py", "conftest.py", "setup.py", "helpers.py", "utils.py", "common.py"})
GENERIC_STEMS = frozenset({"__init__", "init", "utils", "util", "helpers", "helper", "common", "base", "types", "typing", "compat", "errors", "exceptions", "main", "core", "models"})
MAX_COCHANGE_COMMIT_FILES = 25


def _has_test_definitions(text: str) -> bool:
    """Return True when a Python module actually defines test functions or TestCase classes."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            return True
        if isinstance(node, ast.ClassDef):
            if any("TestCase" in ast.unparse(base) for base in node.bases):
                return True
            if any(
                isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_")
                for item in node.body
            ):
                return True
    return False


def is_runnable_test_file(path: str, text: str | None = None) -> bool:
    """Return True if `path` is a runnable Python test module (excluding conftest/fixtures/example_scripts).

    When source text is available, a test-prefixed module outside a test directory must also
    contain real test definitions; this prevents product modules such as
    `git_advisor/advisor/test_selector.py` from being mistaken for tests.
    """
    norm = path.replace("\\", "/").strip("/")
    if not norm.endswith(".py"):
        return False
    parts = norm.split("/")
    filename = parts[-1]
    if filename in EXCLUDE_TEST_FILES:
        return False
    classification = classify_file(norm)
    if classification.role in {"fixture", "generated"}:
        return False
    dirs = {p.lower() for p in parts[:-1]}
    if dirs & EXTRA_EXCLUDE_TEST_DIRS:
        return False
    in_test_dir = bool(dirs & TEST_DIRS)
    if in_test_dir:
        return True
    is_test_name = filename.startswith("test_") or filename.endswith("_test.py") or is_test_path(norm)
    if not is_test_name:
        return False
    # Outside test directories, a test-prefixed Python module only counts when its
    # source actually defines tests; path-only callers must not guess from test_*.py.
    if text is None:
        return False
    return _has_test_definitions(text)


def _clean_stem(path: str) -> str:
    stem = path.rsplit("/", 1)[-1].removesuffix(".py").lower()
    if stem.startswith("test_"):
        stem = stem[5:]
    if stem.endswith("_test"):
        stem = stem[:-5]
    return stem.lstrip("_")


def _path_tokens(path: str) -> set[str]:
    norm = path.replace("\\", "/").removesuffix(".py")
    parts = norm.split("/")
    toks: set[str] = set()
    for part in parts:
        cleaned = part.lower().lstrip("_")
        if cleaned in {"src", "lib", "tests", "testing", "test", "pkg", "__init__"}:
            continue
        if cleaned.startswith("test_"):
            cleaned = cleaned[5:]
        if cleaned.endswith("_test"):
            cleaned = cleaned[:-5]
        if cleaned:
            toks.add(cleaned)
            for w in words(cleaned):
                if len(w) >= 3 and w not in {"test", "tests", "testing", "pytest"}:
                    toks.add(w)
    return toks


def _module_dotted_candidates(path: str) -> set[str]:
    """Generate likely Python import module paths for a source file (e.g. `src/_pytest/fixtures.py` -> `_pytest.fixtures`)."""
    norm = path.replace("\\", "/").strip("/").removesuffix(".py")
    if norm.endswith("/__init__"):
        norm = norm[:-len("/__init__")]
    parts = [p for p in norm.split("/") if p]
    cands: set[str] = set()
    if not parts:
        return cands
    cands.add(".".join(parts))
    if parts[0] in {"src", "lib"} and len(parts) > 1:
        cands.add(".".join(parts[1:]))
    return cands


def _extract_test_ast_signals(text: str) -> tuple[set[str], set[str], set[str], bool]:
    """Extract (imported_modules, referenced_identifiers, test_def_tokens, uses_pytest_style) from a test file."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set(), set(), set(), False
    imports: set[str] = set()
    idents: set[str] = set()
    test_tokens: set[str] = set()
    has_unittest_case = False
    has_top_test_func = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
                if alias.name == "pytest":
                    has_top_test_func = True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                imports.add(mod)
                for alias in node.names:
                    imports.add(f"{mod}.{alias.name}")
                    idents.add(alias.name)
            if mod == "pytest" or mod.startswith("_pytest"):
                has_top_test_func = True
        elif isinstance(node, ast.Name):
            idents.add(node.id)
        elif isinstance(node, ast.Attribute):
            idents.add(node.attr)
        elif isinstance(node, ast.arg):
            idents.add(node.arg)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                has_top_test_func = True
                test_tokens.update(words(node.name))
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("Test") or any("TestCase" in ast.unparse(b) for b in node.bases):
                if any("TestCase" in ast.unparse(b) for b in node.bases):
                    has_unittest_case = True
                test_tokens.update(words(node.name))
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                        test_tokens.update(words(item.name))

    uses_pytest = has_top_test_func and not has_unittest_case
    return imports, idents, test_tokens, uses_pytest


def _test_cochange_scores(index: Index, cutoff_position: int, touched_files: set[str]) -> dict[str, float]:
    """Compute recency-decayed co-change affinity between runnable test files and `touched_files` across all commits."""
    if not touched_files:
        return {}
    rows = index.connection.execute(
        "SELECT position, changes FROM git_advisor_snapshots WHERE position > 0 AND position <= ? ORDER BY position",
        (cutoff_position,),
    ).fetchall()
    decay_base = 0.5 ** (1.0 / HALF_LIFE)
    raw: dict[str, float] = defaultdict(float)
    for pos, changes_json in rows:
        changes = json.loads(changes_json)
        paths = {ch["path"] for ch in changes if ch.get("path")}
        if len(paths) > MAX_COCHANGE_COMMIT_FILES:
            continue
        overlap = paths & touched_files
        if not overlap:
            continue
        weight = decay_base ** max(0, cutoff_position - pos)
        for p in paths:
            if p not in touched_files and is_runnable_test_file(p):
                raw[p] += weight * len(overlap)
    if not raw:
        return {}
    peak = max(raw.values())
    return {p: min(1.0, val / peak) for p, val in raw.items()}


def _reverse_dependents_1hop(graph: Graph, touched_files: set[str]) -> tuple[set[str], set[str]]:
    """Return (direct_test_dependents, all_1hop_dependents) from the indexed architecture graph."""
    direct_tests: set[str] = set()
    rev1: set[str] = set()
    for edge in graph.edges.values():
        if edge.relation not in {"IMPORTS", "CALLS", "INHERITS", "REFERENCES"}:
            continue
        src = graph.nodes[edge.source].path
        dst = graph.nodes[edge.target].path
        if dst in touched_files and src != dst:
            rev1.add(src)
            if is_runnable_test_file(src):
                direct_tests.add(src)
    return direct_tests, rev1


def _module_shingles(text: str) -> list[set[tuple[str, ...]]]:
    """Extract normalized 4-shingle sets for substantial functions in a Python file."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    sets: list[set[tuple[str, ...]]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("test_"):
            stmts = sum(1 for ch in ast.walk(node) if isinstance(ch, ast.stmt))
            if stmts < 4:
                continue
            shingles = _ast_shingles(_norm_ast_tokens(node), 4)
            if len(shingles) >= 6:
                sets.append(shingles)
    return sets


def _find_clone_lineage_parity_tests(
    touched_set: set[str],
    raw_sources: dict[str, str],
    test_sources: dict[str, str],
    already_selected: set[str],
    *,
    min_sim: float = 0.60,
    limit: int = 5,
) -> list[dict]:
    """Transfer oracle tests from AST-clone donor modules to newly refactored clone targets."""
    if not touched_set or not raw_sources or not test_sources:
        return []
    touched_shingles: dict[str, list[set[tuple[str, ...]]]] = {}
    for path in sorted(touched_set):
        src = raw_sources.get(path)
        if src and path.endswith(".py"):
            sh = _module_shingles(src)
            if sh:
                touched_shingles[path] = sh
    if not touched_shingles:
        return []

    donors: list[tuple[float, str, str]] = []
    for cand_path, cand_src in sorted(raw_sources.items()):
        if cand_path in touched_set or not cand_path.endswith(".py") or cand_path in test_sources:
            continue
        if is_runnable_test_file(cand_path, cand_src):
            continue
        cand_shingles = _module_shingles(cand_src)
        if not cand_shingles:
            continue
        best_sim = 0.0
        best_target = ""
        for target_path, target_sets in touched_shingles.items():
            for a in target_sets:
                for b in cand_shingles:
                    union = a | b
                    if not union:
                        continue
                    sim = len(a & b) / len(union)
                    if sim > best_sim:
                        best_sim = sim
                        best_target = target_path
        if best_sim >= min_sim:
            donors.append((best_sim, cand_path, best_target))
    if not donors:
        return []

    donors.sort(key=lambda row: (-row[0], row[1]))
    parity_hits: dict[str, dict] = {}
    for sim, donor_path, target_path in donors[:6]:
        donor_mods = _module_dotted_candidates(donor_path)
        donor_stem = _clean_stem(donor_path)
        for tpath, text in sorted(test_sources.items()):
            if tpath in already_selected:
                continue
            imports, _, _, _ = _extract_test_ast_signals(text)
            t_stem = _clean_stem(tpath)
            matched = False
            reason = ""
            if donor_mods and any(
                imp == mod or imp.startswith(mod + ".") or mod.startswith(imp + ".")
                for imp in imports for mod in donor_mods
            ):
                matched = True
                reason = f"donor_ast_import:{donor_path}"
            elif donor_stem and len(donor_stem) >= 5 and donor_stem not in GENERIC_STEMS and (
                t_stem == donor_stem or donor_stem in t_stem
            ):
                matched = True
                reason = f"donor_stem_match:{donor_path}"
            if matched:
                prev = parity_hits.get(tpath)
                if prev is None or sim > prev["similarity"]:
                    parity_hits[tpath] = {
                        "path": tpath,
                        "donor": donor_path,
                        "touched_clone": target_path,
                        "similarity": round(sim, 4),
                        "reasons": [f"clone_lineage_parity(sim={sim:.2f})", reason],
                    }
    ranked = sorted(parity_hits.values(), key=lambda row: (-row["similarity"], row["path"]))
    return ranked[:limit]


def build_test_command(selected_paths: list[str], *, worktree: Path | None = None,
                       prefer_pytest: bool | None = None) -> list[str]:
    """Construct a safe argv test command (`shell=False`) for `selected_paths`."""
    if not selected_paths:
        if worktree is not None and (worktree / "tests").is_dir():
            return [sys.executable, "-m", "unittest", "discover", "-s", "tests"]
        return [sys.executable, "-m", "unittest", "discover"]

    has_pytest_pkg = (
        (worktree is not None and (worktree / "src" / "pytest").is_dir())
        or importlib.util.find_spec("pytest") is not None
    )
    use_pytest = has_pytest_pkg if prefer_pytest is None else (prefer_pytest and has_pytest_pkg)
    if use_pytest:
        return [sys.executable, "-m", "pytest", "-q", *selected_paths]
    return [sys.executable, "-m", "unittest", *selected_paths]


def select_tests(index: Index, *, touched_files: list[str] | tuple[str, ...] = (),
                 touched_symbols: list[str] | tuple[str, ...] = (),
                 intent: str = "", revision: str | None = None, scope: str = ".",
                 candidate_id: str | None = None, limit: int = 5,
                 min_score: float = 0.15, worktree: Path | None = None,
                 sources: dict[str, str] | None = None, graph: Graph | None = None) -> dict:
    """Rank minimal regression test files covering `touched_files`, `touched_symbols`, or an `optimize-structure` candidate."""
    scope = repo_path(scope)
    base = index.find(revision)
    graph = graph if graph is not None else index.graph(base, scope)

    target_files = [p.replace("\\", "/").strip("/") for p in touched_files if p]
    target_symbols = [s.strip() for s in touched_symbols if s]
    if candidate_id is not None:
        plan = optimize_structure(index, revision=base["sha"], scope=scope, limit=30)
        cand = next((c for c in plan["candidates"] if c["id"] == candidate_id), None)
        if cand is None:
            raise ValueError(f"Candidate {candidate_id!r} not found in optimize-structure plan.")
        det = cand.get("details", {})
        for f in det.get("touched_files", ()):
            if f not in target_files:
                target_files.append(f)
        for key in ("name",):
            if det.get(key):
                target_symbols.append(str(det[key]))
        for subkey in ("keep", "retire"):
            if isinstance(det.get(subkey), dict) and det[subkey].get("name"):
                target_symbols.append(str(det[subkey]["name"]))
        if not intent:
            intent = cand.get("intent", "")

    if not target_files and not target_symbols and not intent.strip():
        raise ValueError("Provide at least one touched file, symbol, intent, or --candidate ID.")

    touched_set = set(target_files)
    # Collect runnable test sources from worktree, explicit sources, Git repo, or indexed history
    test_sources: dict[str, str] = {}
    raw_sources: dict[str, str] = {}
    if worktree is not None and worktree.is_dir():
        raw_sources = {p.relative_to(worktree).as_posix(): p.read_text(encoding="utf-8", errors="replace")
                       for p in sorted(worktree.rglob("*.py"))}
    elif sources is not None:
        raw_sources = dict(sources)
    else:
        _, all_py = _load_repo_sources(index, base["sha"], scope)
        raw_sources = all_py
    test_sources = {p: txt for p, txt in raw_sources.items() if is_runnable_test_file(p, txt)}
    excluded_non_tests = {p for p in raw_sources if p not in test_sources and is_runnable_test_file(p)}

    # Historical co-change across ALL commits up to base (captures tests even when --path src was indexed)
    cochange_map = _test_cochange_scores(index, base["position"], touched_set)
    direct_graph_tests, rev1_files = _reverse_dependents_1hop(graph, touched_set)

    # Fallback candidate test paths if repo sources weren't on disk
    all_test_paths = (set(test_sources.keys()) | (set(cochange_map.keys()) - excluded_non_tests)
                      | (direct_graph_tests - excluded_non_tests))
    for node in graph.nodes.values():
        if node.kind == "file" and node.path not in excluded_non_tests and is_runnable_test_file(node.path):
            all_test_paths.add(node.path)

    # Precompute target stems, path tokens, module names, and symbol query tokens
    target_stems = {_clean_stem(p) for p in touched_set} - GENERIC_STEMS
    target_path_tokens = set().union(*(_path_tokens(p) for p in touched_set)) if touched_set else set()
    target_modules = set().union(*(_module_dotted_candidates(p) for p in touched_set)) if touched_set else set()
    rev1_modules = set().union(*(_module_dotted_candidates(p) for p in rev1_files)) if rev1_files else set()
    symbol_leaves = {s.rsplit(".", 1)[-1] for s in target_symbols} | set(target_symbols)
    query_tokens = set(words(intent)) | {w for s in target_symbols for w in words(s)} | target_path_tokens
    query_tokens -= {"the", "and", "for", "from", "into", "with", "that", "this", "file", "code", "function", "method", "remove", "move", "consolidate"}

    scored: list[dict] = []
    pytest_votes = 0
    for tpath in sorted(all_test_paths):
        t_stem = _clean_stem(tpath)
        t_tokens = _path_tokens(tpath)
        reasons: list[str] = []

        # 1. Path & stem affinity
        path_score = 0.0
        if t_stem and t_stem in target_stems:
            path_score = 1.0
            reasons.append(f"exact_stem_match:{t_stem}")
        elif target_stems and any((s in t_stem or t_stem in s) and min(len(s), len(t_stem)) >= 5 for s in target_stems):
            path_score = 0.72
            reasons.append("substring_stem_match")
        elif target_path_tokens and t_tokens:
            inter = target_path_tokens & t_tokens
            if inter:
                path_score = min(0.85, len(inter) / max(1.0, len(t_tokens) ** 0.5 * len(target_path_tokens) ** 0.5))
                if path_score >= 0.30:
                    reasons.append(f"path_tokens:{','.join(sorted(inter)[:3])}")

        # 2. Reverse static dependency & AST import/symbol signal
        dep_score = 0.0
        sym_score = 0.0
        uses_pytest = False
        if tpath in direct_graph_tests:
            dep_score = 1.0
            reasons.append("direct_graph_dependent")
        text = test_sources.get(tpath)
        if text is not None:
            imports, idents, test_def_toks, uses_pytest = _extract_test_ast_signals(text)
            if target_modules and any(
                imp == mod or imp.startswith(mod + ".") or mod.startswith(imp + ".")
                for imp in imports for mod in target_modules
            ):
                dep_score = max(dep_score, 1.0)
                reasons.append("direct_ast_import")
            elif rev1_modules and any(
                imp == mod or imp.startswith(mod + ".")
                for imp in imports for mod in rev1_modules
            ):
                dep_score = max(dep_score, 0.50)
                reasons.append("transitive_1hop_import")

            matched_syms = sorted(s for s in symbol_leaves if len(s) >= 4 and s in idents)
            if matched_syms:
                dep_score = max(dep_score, 0.75)
                reasons.append(f"symbol_ref:{','.join(matched_syms[:3])}")

            if query_tokens and test_def_toks:
                q_inter = query_tokens & test_def_toks
                if q_inter:
                    sym_score = min(1.0, len(q_inter) / max(2.0, min(len(query_tokens), 6.0)))
                    if sym_score >= 0.35:
                        reasons.append(f"test_name_tokens:{','.join(sorted(q_inter)[:3])}")

        # 3. Historical test <-> source co-change
        cochange_score = cochange_map.get(tpath, 0.0)
        if cochange_score >= 0.20:
            reasons.append(f"cochange:{cochange_score:.2f}")

        combined = 0.30 * path_score + 0.30 * dep_score + 0.25 * cochange_score + 0.15 * sym_score
        # Strong single-signal floor (e.g. exact stem match like test_findpaths.py or direct AST import)
        if path_score >= 0.95 or dep_score >= 0.95 or cochange_score >= 0.85:
            combined = max(combined, 0.32)

        if combined >= min_score:
            scored.append({
                "path": tpath,
                "score": round(combined, 4),
                "signals": {
                    "path": round(path_score, 4),
                    "dependency": round(dep_score, 4),
                    "cochange": round(cochange_score, 4),
                    "symbol_tokens": round(sym_score, 4),
                },
                "reasons": reasons,
                "_uses_pytest": uses_pytest,
            })

    scored.sort(key=lambda r: (-r["score"], -r["signals"]["path"], -r["signals"]["dependency"], r["path"]))
    selected = scored[:limit]
    if selected:
        pytest_votes = sum(1 for r in selected if r["_uses_pytest"])
    prefer_pytest = (pytest_votes > 0) if test_sources else None
    clean_selected = [{k: v for k, v in r.items() if k != "_uses_pytest"} for r in selected]
    selected_paths = [r["path"] for r in clean_selected]
    lineage_parity = _find_clone_lineage_parity_tests(
        touched_set, raw_sources, test_sources, set(selected_paths), limit=limit,
    )
    total_tests = len(all_test_paths)
    reduction_pct = round(100.0 * (1.0 - len(selected_paths) / total_tests), 1) if total_tests > 0 else 0.0
    rec_cmd = build_test_command(selected_paths, worktree=worktree, prefer_pytest=prefer_pytest)

    payload = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "index": index_identity(index),
        "base_sha": base["sha"],
        "scope": scope,
        "candidate_id": candidate_id,
        "touched_files": target_files,
        "touched_symbols": target_symbols,
        "total_test_files": total_tests,
        "selected_count": len(clean_selected),
        "suite_reduction_pct": reduction_pct,
        "selected_tests": clean_selected,
        "lineage_parity_tests": lineage_parity,
        "recommended_command": rec_cmd,
    }
    if clean_selected:
        gate = {"status": "confident", "reasons": []}
        grounding = "high"
        gaps = 0
    else:
        gate = {"status": "caution", "reasons": ["no_matching_tests"]}
        grounding = "low" if target_files else "none"
        gaps = 1
    from git_advisor.domain.envelope import build_envelope

    payload["envelope"] = build_envelope(confidence_gate=gate, grounding_confidence=grounding,
                                         problem_risk=None, coverage_gaps=gaps)
    return payload | {"packet_sha256": json_sha256(payload)}

# --- application service facade ---

from typing import Any

from git_advisor.application.base import DomainService


class TestSelectorService(DomainService):
    def select(self, *, touched_files: tuple[str, ...] = (), touched_symbols: tuple[str, ...] = (),
               candidate_id: str | None = None, intent: str = "", revision: str | None = None,
               scope: str = ".", limit: int = 5) -> dict[str, Any]:
        from git_advisor.application.test_selector import select_tests

        with self.uow_factory() as uow:
            return select_tests(
                uow.index,  # type: ignore[arg-type]
                touched_files=tuple(touched_files),
                touched_symbols=tuple(touched_symbols),
                candidate_id=candidate_id,
                intent=intent,
                revision=revision,
                scope=scope,
                limit=limit,
            )
