"""Fast deterministic pre-commit gate: verdict PASS | WARN | BLOCK without running tests."""

import ast
from datetime import datetime, timezone
from pathlib import Path
import time

from git_advisor.core.census import FIXTURE_DIRS, is_excluded
from git_advisor.core.git import Repository, decode
from git_advisor.core.source import file_uri_path
from git_advisor.core.graph import Graph
from git_advisor.core.index import Index, index_identity
from git_advisor.core.snapshots import json_sha256
from git_advisor.extractors.notebook import is_notebook_path, parse_notebook_tree
from git_advisor.extractors.python_ast import PythonGraph
from git_advisor.domain.normalization import repo_path
from git_advisor.application.breaking import breaking_summary, detect_breaking_api
from git_advisor.domain.envelope import build_envelope
from git_advisor.application.freshness import read_sources
from git_advisor.application.risk_model import structural_risk_axes
from git_advisor.domain.notebook import is_notebook_noise_change, is_notebook_path


SCHEMA = "gate-v1"
DEFAULT_BLAST_RADIUS_THRESHOLD = 10
_IGNORED_SCAN_DIRS = frozenset({
    ".git", ".venv", "venv", "env", "node_modules", "__pycache__",
    ".benchmark_cache", ".pilot", ".pytest_cache", ".mypy_cache", "dist", "build",
    ".ipynb_checkpoints",
}) | FIXTURE_DIRS


def _locate_repo(index: Index, override: Path | None) -> Repository:
    candidates: list[Path] = []
    if override is not None:
        candidates.append(Path(override))
    settings = index.settings()
    for key in ("source_name", "source_key"):
        value = settings.get(key)
        if value:
            text = str(value)
            if text.startswith("remote:"):
                continue
            local = file_uri_path(text)
            candidates.append(Path(local if local is not None else text).expanduser())
    candidates.append(Path.cwd())
    for candidate in candidates:
        if candidate.exists():
            try:
                return Repository(candidate, allow_lazy_fetch=False)
            except (OSError, ValueError):
                continue
    raise ValueError("Unable to locate the local Git repository for gate analysis; pass --repo explicitly.")


def _changed_files(repo: Repository, *, staged: bool, files: tuple[str, ...] | list[str] | None) -> list[str]:
    provided = [str(path).replace("\\", "/").strip().lstrip("./") for path in (files or ()) if str(path).strip()]
    if provided:
        return sorted(set(provided))
    if staged:
        output = decode(repo.run("diff", "--cached", "--name-only", "--diff-filter=ACMRD")).strip()
        return sorted({line.strip() for line in output.splitlines() if line.strip()})
    output = decode(repo.run("diff", "--name-only", "--diff-filter=ACMRD")).strip()
    if not output:
        output = decode(repo.run("diff", "--cached", "--name-only", "--diff-filter=ACMRD")).strip()
    return sorted({line.strip() for line in output.splitlines() if line.strip()})


def _in_scope(rel: str, scope_norm: str) -> bool:
    return scope_norm == "." or rel == scope_norm or rel.startswith(scope_norm + "/")


def _has_ignored_dir(rel: str) -> bool:
    parts = [part.casefold() for part in rel.replace("\\", "/").split("/")[:-1]]
    return any(part in _IGNORED_SCAN_DIRS for part in parts)


def _tracked_python_files(repo: Repository, scope_norm: str, changed: list[str],
                          excludes: tuple[str, ...]) -> list[str]:
    tracked: set[str] = set()
    try:
        raw = repo.run("ls-files", "-z")
        for item in raw.split(b"\0"):
            if not item:
                continue
            rel = decode(item).replace("\\", "/").strip("/")
            if rel.casefold().endswith((".py", ".ipynb")) and _in_scope(rel, scope_norm):
                tracked.add(rel)
    except (OSError, ValueError):
        pass
    changed_set = set(changed)
    for rel in changed:
        if rel.casefold().endswith((".py", ".ipynb")) and _in_scope(rel, scope_norm):
            tracked.add(rel)
    result: list[str] = []
    for rel in sorted(tracked):
        if rel not in changed_set:
            if _has_ignored_dir(rel):
                continue
            if excludes and is_excluded(rel, excludes):
                continue
        result.append(rel)
    return result


def _read_candidate_text(repo: Repository, worktree: Path, rel: str, *, use_staged: bool) -> str | None:
    if use_staged:
        try:
            data = repo.run("show", f":{rel}")
        except (OSError, ValueError):
            return None
        return decode(data)
    target = worktree / rel
    if not target.is_file():
        return None
    return target.read_text(encoding="utf-8")


def _extract_current_python_graph(repo: Repository, worktree: Path, scope: str, *,
                                  changed: list[str], excludes: tuple[str, ...],
                                  use_staged: bool) -> tuple[Graph, list[dict]]:
    scope_norm = repo_path(scope)
    graph = Graph()
    files: dict[str, str] = {}
    syntax: dict[str, ast.Module] = {}
    syntax_errors: list[dict] = []
    changed_set = set(changed)
    candidates = _tracked_python_files(repo, scope_norm, changed, excludes)
    for rel in candidates:
        try:
            text = _read_candidate_text(repo, worktree, rel, use_staged=use_staged)
        except (OSError, UnicodeDecodeError) as exc:
            if not changed_set or rel in changed_set:
                syntax_errors.append({"path": rel, "line": 1, "message": str(exc)})
            continue
        if text is None:
            continue
        key = f"file:{rel}"
        if is_notebook_path(rel):
            tree = parse_notebook_tree(text)
            if tree is None:
                files[rel] = key
                graph.add_node(key, "file", Path(rel).name, rel, 1)
                continue
            if isinstance(tree, SyntaxError):
                if not changed_set or rel in changed_set:
                    syntax_errors.append({"path": rel, "line": tree.lineno or 1, "message": tree.msg})
                continue
        else:
            try:
                tree = ast.parse(text)
            except SyntaxError as exc:
                if not changed_set or rel in changed_set:
                    syntax_errors.append({"path": rel, "line": exc.lineno or 1, "message": exc.msg})
                continue
        files[rel] = key
        graph.add_node(key, "file", Path(rel).name, rel, 1)
        syntax[rel] = tree
    if syntax:
        PythonGraph(graph, files, syntax).build()
    return graph, syntax_errors


def _cycles_in(graph: Graph, scope: str) -> list[dict]:
    from git_advisor.application.audit.cycles import detect_cycles

    return detect_cycles(graph, scope=scope, limit=64, include_lazy=False)


def _source_texts(index: Index, repo: Repository, sha: str, paths: list[str],
                  worktree: Path | None, *, use_staged: bool) -> tuple[dict[str, str], dict[str, str]]:
    python_paths = [path for path in paths if path.endswith((".py", ".pyi"))]
    before = read_sources(index, sha, python_paths) if python_paths else {}
    after: dict[str, str] = {}
    if worktree is not None:
        for path in python_paths:
            try:
                text = _read_candidate_text(repo, worktree, path, use_staged=use_staged)
            except (OSError, UnicodeDecodeError):
                continue
            if text is not None:
                after[path] = text
    return before, after


def gate(index: Index, *, staged: bool = False, files: tuple[str, ...] | list[str] | None = None,
         revision: str | None = None, scope: str = ".", blast_radius_threshold: int = DEFAULT_BLAST_RADIUS_THRESHOLD,
         risk: str | None = None, strict_api: bool = False,
         repo_path_override: Path | None = None, worktree: Path | None = None) -> dict:
    """Evaluate staged/current edits quickly and return PASS | WARN | BLOCK with explicit reasons."""
    started = time.perf_counter()
    if blast_radius_threshold < 0:
        raise ValueError("blast_radius_threshold must be nonnegative.")
    if risk not in {None, "low", "medium", "high"}:
        raise ValueError("risk must be one of low, medium, high.")
    scope_norm = repo_path(scope)
    base = index.find(revision)
    repo = _locate_repo(index, repo_path_override)
    root = Path(worktree).resolve() if worktree is not None else repo.path
    changed = _changed_files(repo, staged=staged, files=files)
    if scope_norm != ".":
        changed = [path for path in changed if path == scope_norm or path.startswith(scope_norm + "/")]

    # Notebook output-only reruns (execution_count/outputs changed, code+markdown identical)
    # are not semantic changes and must not inflate structural risk.
    notebook_changed = [path for path in changed if is_notebook_path(path)]
    if notebook_changed:
        before_notes = read_sources(index, base["sha"], notebook_changed)
        noisy: set[str] = set()
        for path in notebook_changed:
            if path not in before_notes:
                continue
            try:
                after_text = _read_candidate_text(repo, root, path, use_staged=bool(staged and worktree is None))
            except (OSError, UnicodeDecodeError):
                continue
            if after_text is not None and is_notebook_noise_change(before_notes[path], after_text):
                noisy.add(path)
        if noisy:
            changed = [path for path in changed if path not in noisy]

    excludes = tuple(index.settings().get("excludes", ()))
    use_staged = bool(staged and worktree is None)
    before_graph = index.graph(base, None if scope_norm == "." else scope_norm)
    changed_set = set(changed)
    if changed:
        after_graph, syntax_errors = _extract_current_python_graph(
            repo, root, scope_norm, changed=changed, excludes=excludes, use_staged=use_staged,
        )
        before_sets = {frozenset(cycle.get("files", ())) for cycle in _cycles_in(before_graph, scope_norm)}
        after_cycles = _cycles_in(after_graph, scope_norm)
        new_cycles = [
            cycle for cycle in after_cycles
            if frozenset(cycle.get("files", ())) not in before_sets
            and (not changed_set or set(cycle.get("files", ())) & changed_set)
        ]
        before_sources, after_sources = _source_texts(
            index, repo, base["sha"], changed, root, use_staged=use_staged,
        )
        breaking = detect_breaking_api(before_graph, after_graph,
                                       before_sources=before_sources, after_sources=after_sources)
        breaking = [issue for issue in breaking if issue["path"] in changed_set]
    else:
        syntax_errors = []
        new_cycles = []
        breaking = []
    axes = structural_risk_axes(index, changed, revision=base["sha"], scope=scope_norm)
    affected_files = sorted(set(axes["upstream"]["affected_files"]) | set(axes["downstream"]["affected_files"]))

    reasons: list[dict] = []
    if new_cycles:
        references = "; ".join(", ".join(cycle.get("files", ())) for cycle in new_cycles[:3])
        reasons.append({"code": "new_cycle", "severity": "BLOCK",
                        "message": f"Candidate introduces {len(new_cycles)} new hard import cycle(s): {references}."})
    if breaking:
        severity = "BLOCK" if strict_api else "WARN"
        reasons.append({"code": "breaking_api", "severity": severity,
                        "message": f"{len(breaking)} public API change(s): "
                                   + ", ".join(f"{issue['kind']} {issue['symbol']}" for issue in breaking[:4])})
    if risk == "high" or axes["overall_risk"] >= 0.8:
        reasons.append({"code": "high_risk", "severity": "WARN",
                        "message": "Structural blast-radius risk is high; review callers and tests."})
    if len(affected_files) > blast_radius_threshold:
        reasons.append({"code": "blast_radius_exceeded", "severity": "WARN",
                        "message": f"Blast radius covers {len(affected_files)} files (threshold {blast_radius_threshold})."})
    if axes["incomplete_walk"]:
        reasons.append({"code": "incomplete_walk", "severity": "WARN",
                        "message": "Structural walk was incomplete (unsupported language, max_hops, or node_limit); "
                                   "risk is a lower bound."})
    if syntax_errors:
        reasons.append({"code": "syntax_error", "severity": "BLOCK",
                        "message": f"Syntax error in {syntax_errors[0]['path']}:{syntax_errors[0]['line']} "
                                   f"({syntax_errors[0]['message']})."})
    verdict = "BLOCK" if any(reason["severity"] == "BLOCK" for reason in reasons) else (
        "WARN" if reasons else "PASS"
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    payload = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "index": index_identity(index),
        "base_sha": base["sha"],
        "scope": scope_norm,
        "verdict": verdict,
        "reasons": reasons,
        "changed_files": changed,
        "new_cycles": new_cycles,
        "breaking_api": breaking_summary(breaking),
        "blast_radius": {"affected_files": affected_files, "count": len(affected_files),
                         "threshold": blast_radius_threshold},
        "risk_axes": axes,
        "elapsed_ms": elapsed_ms,
        "envelope": build_envelope(
            confidence_gate={"status": "confident" if not axes["incomplete_walk"] else "caution",
                             "reasons": ["incomplete_walk"] if axes["incomplete_walk"] else []},
            grounding_confidence="high" if not axes["incomplete_walk"] else "low",
            problem_risk={"level": "high" if risk == "high" else "low"},
            coverage_gaps=1 if axes["incomplete_walk"] else 0,
            truncation=None,
        ),
    }
    return payload | {"packet_sha256": json_sha256(payload)}

# --- application service facade ---

from pathlib import Path
from typing import Any

from git_advisor.application.base import DomainService


class GateService(DomainService):
    def gate(self, *, staged: bool = False, files: tuple[str, ...] = (), revision: str | None = None,
             scope: str = ".", threshold: int = 10, risk: str | None = None, strict_api: bool = False,
             repository: Path | None = None) -> dict[str, Any]:
        from git_advisor.application.gate import gate

        with self.uow_factory() as uow:
            return gate(
                uow.index,  # type: ignore[arg-type]
                staged=staged,
                files=tuple(files),
                revision=revision,
                scope=scope,
                blast_radius_threshold=threshold,
                risk=risk,
                strict_api=strict_api,
                repo_path_override=repository,
            )

    def graph_report(self, *, revision: str | None = None, scope: str = ".", limit: int = 20) -> dict[str, Any]:
        from git_advisor.application.audit.topology import build_graph_report

        with self.uow_factory() as uow:
            return build_graph_report(uow.index, revision=revision, scope=scope, limit=limit)  # type: ignore[arg-type]
