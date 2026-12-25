"""Isolated worktree verifier for structural refactoring candidates (Software World Model execution loop).

Materializes a clean read-only archive of the indexed Git revision into a temporary directory
(never mutating the source repository), runs baseline tests + graph extraction, applies proposed
edits, re-runs tests + graph extraction, issues a deterministic certification verdict, and
optionally records the verified outcome into an additive SQLite `git_advisor_verifications` table.
"""

import ast
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import textwrap
from tempfile import TemporaryDirectory
import time

from git_advisor.core.git import Repository
from git_advisor.core.graph import Graph
from git_advisor.core.index import Index, index_identity
from git_advisor.domain.normalization import repo_path
from git_advisor.extractors.python_ast import PythonGraph
from git_advisor.core.snapshots import fast_json_loads, json_sha256
from git_advisor.application.audit import detect_cycles, optimize_structure
from git_advisor.application.sandbox_guard import (
    TestTamperError,
    assert_edits_not_tampering,
    check_protected_integrity,
    lock_protected_files,
    scrub_env,
    snapshot_protected_files,
    unlock_protected_files,
)
from git_advisor.application.test_selector import select_tests
from git_advisor.application.witness import TAG_PASS
from git_advisor.application.trace_memory import normalize_traceback, parse_test_output


SCHEMA = "refactor-verification-v1"
VERIFICATION_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS git_advisor_verifications (
    verification_id TEXT PRIMARY KEY,
    base_sha TEXT NOT NULL,
    scope TEXT NOT NULL,
    candidate_id TEXT,
    kind TEXT NOT NULL,
    verdict TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    record TEXT NOT NULL
);
"""


def _safe_relpath(worktree: Path, rel: str) -> Path:
    """Resolve a repository-relative path strictly inside `worktree`."""
    cleaned = rel.replace("\\", "/").strip().lstrip("/")
    if not cleaned or cleaned.startswith("..") or "/../" in f"/{cleaned}/":
        raise ValueError(f"Unsafe or escaping edit path: {rel!r}")
    root = worktree.resolve()
    target = (root / cleaned).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Edit path escapes isolated worktree: {rel!r}") from exc
    return target


def _write_text_atomic(path: Path, text: str) -> None:
    temp = path.with_name(path.name + ".git-advisor.tmp")
    try:
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def _symbol_edit_text(edit: dict) -> str:
    for key in ("body", "content", "text", "code"):
        if isinstance(edit.get(key), str):
            return edit[key]
    raise ValueError(f"Edit op {edit.get('op')!r} requires a string body/content field.")


def _indent_block(text: str, prefix: str) -> list[str]:
    dedented = textwrap.dedent(text).strip("\n")
    return [prefix + line if line.strip() else "" for line in dedented.splitlines()]


def _resolve_repo(index: Index, explicit_repo: Path | None = None) -> Repository:
    """Locate the Git repository backing `index` without mutating it."""
    candidates: list[Path] = []
    if explicit_repo is not None:
        candidates.append(Path(explicit_repo))
    settings = index.settings()
    for key in ("source_name", "source_key"):
        val = settings.get(key)
        if val:
            candidates.append(Path(str(val)))
    for path in candidates:
        if path.exists():
            try:
                return Repository(path, allow_lazy_fetch=False)
            except (OSError, ValueError):
                continue
    raise ValueError("Unable to locate the local Git repository for isolated verification; pass --repo explicitly.")


def _materialize_worktree(repo: Repository, sha: str, worktree: Path,
                          setup_files: dict[str, str] | None = None) -> None:
    """Export `sha` cleanly into `worktree` via `git archive` (works on both bare and normal repos)."""
    tar_path = worktree.parent / "archive.tar"
    subprocess.run(
        ["git", "--git-dir", str(repo.git_dir), "archive", "--format=tar", "-o", str(tar_path), sha],
        check=True,
        capture_output=True,
    )
    worktree.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tar_path) as tf:
            tf.extractall(worktree, filter="data")
    finally:
        if tar_path.exists():
            tar_path.unlink()

    if setup_files:
        for rel, content in setup_files.items():
            dst = _safe_relpath(worktree, rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")


def _find_ast_function(tree: ast.Module, qualname: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """Find a top-level function or `Class.method` AST node by qualified name."""
    parts = qualname.split(".")
    if len(parts) == 1:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == parts[0]:
                return node
    elif len(parts) == 2:
        cls_name, meth_name = parts
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == meth_name:
                        return item
    return None


def apply_edits(worktree: Path, edits: list[dict], *, allow_test_edits: bool = False) -> list[dict]:
    """Apply structured edits cleanly inside `worktree` and return a summary of applied operations."""
    if not isinstance(edits, list) or not edits:
        raise ValueError("Provide at least one structured edit operation.")
    if not allow_test_edits:
        assert_edits_not_tampering(edits)
    applied: list[dict] = []
    for idx, edit in enumerate(edits, 1):
        if not isinstance(edit, dict) or "op" not in edit:
            raise ValueError(f"Edit #{idx} must be a dict with an 'op' field.")
        op = str(edit["op"]).strip().lower()
        if op == "delete_function":
            rel = str(edit["path"])
            name = str(edit["name"])
            target = _safe_relpath(worktree, rel)
            if not target.is_file():
                raise ValueError(f"File not found for delete_function: {rel}")
            text = target.read_text(encoding="utf-8")
            tree = ast.parse(text)
            node = _find_ast_function(tree, name)
            if node is None:
                raise ValueError(f"Function {name!r} not found in {rel}")
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            end = node.end_lineno or node.lineno
            lines = text.splitlines(keepends=True)
            # Also trim trailing blank lines left directly after the deleted function
            while end < len(lines) and not lines[end].strip():
                end += 1
            new_lines = lines[:start - 1] + lines[end:]
            target.write_text("".join(new_lines), encoding="utf-8")
            applied.append({"op": op, "path": rel, "name": name, "removed_lines": end - start + 1})
        elif op == "replace":
            rel = str(edit["path"])
            old = str(edit["old"])
            new = str(edit["new"])
            target = _safe_relpath(worktree, rel)
            if not target.is_file():
                raise ValueError(f"File not found for replace: {rel}")
            text = target.read_text(encoding="utf-8")
            if old not in text:
                raise ValueError(f"Target text snippet not found in {rel}")
            target.write_text(text.replace(old, new, 1), encoding="utf-8")
            applied.append({"op": op, "path": rel, "delta_chars": len(new) - len(old)})
        elif op == "write":
            rel = str(edit["path"])
            content = str(edit["content"])
            target = _safe_relpath(worktree, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            existed = target.exists()
            target.write_text(content, encoding="utf-8")
            applied.append({"op": op, "path": rel, "created": not existed, "lines": len(content.splitlines())})
        elif op == "move":
            src_rel = str(edit["path"])
            dst_rel = str(edit["target"])
            src = _safe_relpath(worktree, src_rel)
            dst = _safe_relpath(worktree, dst_rel)
            if not src.is_file():
                raise ValueError(f"File not found for move: {src_rel}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            applied.append({"op": op, "path": src_rel, "target": dst_rel})
        elif op == "delete_file":
            rel = str(edit["path"])
            target = _safe_relpath(worktree, rel)
            if not target.is_file():
                raise ValueError(f"File not found for delete_file: {rel}")
            target.unlink()
            applied.append({"op": op, "path": rel})
        elif op in {"replace_symbol_body", "insert_after_symbol"}:
            rel = str(edit["path"])
            name = str(edit.get("name") or edit.get("symbol") or "")
            target = _safe_relpath(worktree, rel)
            if not target.is_file():
                raise ValueError(f"File not found for {op}: {rel}")
            text = target.read_text(encoding="utf-8")
            tree = ast.parse(text)
            node = _find_ast_function(tree, name) if op == "replace_symbol_body" else _find_ast_function(tree, name)
            if node is None:
                raise ValueError(f"Symbol {name!r} not found in {rel}")
            lines = text.splitlines(keepends=True)
            body_text = _symbol_edit_text(edit)
            def_indent = " " * (node.col_offset or 0)
            if op == "replace_symbol_body":
                first_body = node.body[0] if node.body else None
                if first_body is None or first_body.lineno == node.lineno:
                    raise ValueError(f"Cannot replace inline single-line body of {name!r} in {rel}")
                body_indent = " " * (first_body.col_offset or (len(def_indent) + 4))
                new_lines = _indent_block(body_text, body_indent)
                start = first_body.lineno - 1
                end = node.end_lineno or first_body.lineno
                updated = lines[:start] + [line + "\n" for line in new_lines] + lines[end:]
                applied.append({"op": op, "path": rel, "name": name,
                                "start_line": first_body.lineno, "end_line": end,
                                "body_lines": len(new_lines)})
            else:
                end = node.end_lineno or node.lineno
                new_lines = _indent_block(body_text, def_indent)
                block = ["\n"] + [line + "\n" for line in new_lines]
                updated = lines[:end] + block + lines[end:]
                applied.append({"op": op, "path": rel, "name": name,
                                "after_line": end, "inserted_lines": len(new_lines)})
            updated_text = "".join(updated)
            try:
                ast.parse(updated_text)
            except SyntaxError as exc:
                raise ValueError(f"{op} would introduce a syntax error in {rel}:{exc.lineno}: {exc.msg}") from exc
            _write_text_atomic(target, updated_text)
        else:
            raise ValueError(f"Unsupported edit op {op!r}; expected delete_function, replace, write, move, delete_file, replace_symbol_body, or insert_after_symbol.")
    return applied


def edits_for_candidate(candidate: dict) -> list[dict]:
    """Auto-generate executable edits for deterministic `optimize-structure` candidates (`dead_symbol`, `misplaced_file`)."""
    kind = candidate.get("kind")
    det = candidate.get("details", {})
    if kind == "dead_symbol":
        return [{"op": "delete_function", "path": det["path"], "name": det["name"]}]
    if kind == "misplaced_file":
        src = det["path"]
        basename = src.rsplit("/", 1)[-1]
        dst_sub = det["recommended_subsystem"].strip("/")
        target = f"{dst_sub}/{basename}" if dst_sub and dst_sub != "." else basename
        return [{"op": "move", "path": src, "target": target}]
    raise ValueError(
        f"Candidate {candidate.get('id')!r} (kind={kind!r}) requires explicit edits via --edits JSON, "
        f"since consolidation/cycle-breaking requires choosing the refactored implementation."
    )


def extract_worktree_graph(worktree: Path, scope: str = ".",
                           ignore_paths: frozenset[str] = frozenset(), *, with_graph: bool = False):
    """Extract live Python dependency graph & structural metrics directly from `worktree`."""
    scope_norm = repo_path(scope)
    root = worktree if scope_norm == "." else worktree / scope_norm
    graph = Graph()
    files: dict[str, str] = {}
    syntax: dict[str, ast.Module] = {}
    syntax_errors: list[dict] = []
    total_loc = 0

    if root.exists():
        for p in sorted(root.rglob("*.py")):
            rel = p.relative_to(worktree).as_posix()
            if rel in ignore_paths:
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            total_loc += len(text.splitlines())
            try:
                tree = ast.parse(text)
            except SyntaxError as exc:
                syntax_errors.append({"path": rel, "line": exc.lineno or 1, "message": exc.msg})
                continue
            key = f"file:{rel}"
            files[rel] = key
            graph.add_node(key, "file", p.name, rel, 1)
            syntax[rel] = tree

    if syntax:
        PythonGraph(graph, files, syntax).build()

    all_cycles = detect_cycles(graph, scope=scope_norm, limit=64, include_lazy=True)
    hard_cycles = [c for c in all_cycles if c["severity"] == "high"]
    lazy_sccs = [c for c in all_cycles if c["severity"] != "high"]
    max_scc = max((c["cycle_size"] for c in all_cycles), default=1)

    metrics = {
        "files": len(files),
        "loc": total_loc,
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "non_contains_edges": sum(1 for e in graph.edges.values() if e.relation != "CONTAINS"),
        "hard_import_cycles": len(hard_cycles),
        "hard_cycle_sets": [c["files"] for c in hard_cycles],
        "lazy_coupling_sccs": len(lazy_sccs),
        "max_scc_size": max_scc,
        "syntax_errors": syntax_errors,
    }
    return (metrics, graph) if with_graph else metrics


def _default_test_cmd(worktree: Path) -> list[str]:
    """Choose a sensible default Python test runner command for `worktree`."""
    if (worktree / "tests").is_dir():
        return [sys.executable, "-m", "unittest", "discover", "-s", "tests"]
    if (worktree / "testing").is_dir():
        return [sys.executable, "-m", "pytest", "-q", "testing"]
    return [sys.executable, "-m", "unittest", "discover"]


def run_test_suite(worktree: Path, test_cmd: list[str] | None = None, *,
                   timeout: int = 120, extra_pythonpath: tuple[str, ...] = ()) -> dict:
    """Execute `test_cmd` cleanly inside `worktree` with isolated temp dir and PYTHONPATH (`shell=False`)."""
    cmd = list(test_cmd) if test_cmd else _default_test_cmd(worktree)
    if not cmd or not all(isinstance(arg, str) and arg for arg in cmd):
        raise ValueError("test_cmd must be a non-empty list of strings.")

    py_paths: list[str] = []
    if (worktree / "src").is_dir():
        py_paths.append(str(worktree / "src"))
    py_paths.append(str(worktree))
    py_paths.extend(str(Path(p).resolve()) for p in extra_pythonpath if p)
    existing_pp = os.environ.get("PYTHONPATH")
    if existing_pp:
        py_paths.append(existing_pp)

    before_lock = snapshot_protected_files(worktree)
    with TemporaryDirectory(prefix="git-advisor-verify-tmp-", ignore_cleanup_errors=True) as tmp_dir:
        env = scrub_env(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
        env["TMP"] = tmp_dir
        env["TEMP"] = tmp_dir
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"

        run_cmd = list(cmd)
        # Inject --basetemp automatically for pytest invocations to avoid Windows Temp permission errors
        if any("pytest" in part.lower() for part in run_cmd[:3]) and not any(a.startswith("--basetemp") for a in run_cmd):
            run_cmd.append(f"--basetemp={Path(tmp_dir) / 'bt'}")

        t0 = time.perf_counter()
        timed_out = False
        lock_protected_files(worktree, before_lock)
        try:
            proc = subprocess.run(
                run_cmd,
                cwd=str(worktree),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
            )
            rc = proc.returncode
            out = (proc.stdout + "\n" + proc.stderr).strip()
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -1
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            out = (stdout + "\n" + stderr + f"\nTIMEOUT after {timeout}s").strip()
        finally:
            unlock_protected_files(worktree, before_lock)
        dt = round(time.perf_counter() - t0, 2)

    integrity = check_protected_integrity(worktree, before_lock)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    summary = lines[-1] if lines else ("passed" if rc == 0 else f"exit code {rc}")
    tb_sum = parse_test_output(out, returncode=rc, timed_out=timed_out)
    fail_sig = "" if (rc == 0 and not timed_out) else normalize_traceback(out)
    return {
        "command": cmd,
        "returncode": rc,
        "passed": rc == 0 and not timed_out and not integrity["tampered"],
        "timed_out": timed_out,
        "seconds": dt,
        "summary": summary,
        "tb_summary": tb_sum.as_dict(),
        "fail_sig": fail_sig,
        "tail": "\n".join(lines[-12:]),
        "integrity": integrity,
    }


def record_verification(database: Path, report: dict) -> str:
    """Persist a signed verification report into the additive `git_advisor_verifications` SQLite table."""
    vid = str(report["packet_sha256"])[:16]
    with closing(sqlite3.connect(database, timeout=10.0)) as connection:
        connection.executescript(VERIFICATION_TABLE_SCHEMA)
        with connection:
            connection.execute(
                "INSERT OR REPLACE INTO git_advisor_verifications "
                "(verification_id, base_sha, scope, candidate_id, kind, verdict, recorded_at, record) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    vid,
                    report["base_sha"],
                    report["scope"],
                    report.get("candidate_id"),
                    report["kind"],
                    report["verdict"],
                    report["generated_at"],
                    json.dumps(report, separators=(",", ":"), sort_keys=True),
                ),
            )
    return vid


def load_verifications(index: Index, *, base_sha: str | None = None, limit: int = 25,
                       include_memory: bool = False) -> list[dict]:
    """Read past verification outcomes from `git_advisor_verifications` (returns `[]` if table does not exist)."""
    if not index.connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'git_advisor_verifications'"
    ).fetchone():
        return []
    where = " WHERE base_sha = ?" if base_sha is not None else ""
    params = (base_sha, limit) if base_sha is not None else (limit,)
    rows = index.connection.execute(
        "SELECT verification_id, base_sha, scope, candidate_id, kind, verdict, recorded_at, record "
        f"FROM git_advisor_verifications{where} ORDER BY recorded_at DESC LIMIT ?",
        params,
    ).fetchall()
    out = []
    for row in rows:
        rec = fast_json_loads(row[7])
        item = {
            "verification_id": row[0], "base_sha": row[1], "scope": row[2],
            "candidate_id": row[3], "kind": row[4], "verdict": row[5], "recorded_at": row[6],
            "intent": rec.get("intent"), "graph_delta": rec.get("graph_delta"),
            "test_summary": (rec.get("candidate_tests") or {}).get("summary"),
            "provenance": rec.get("provenance") or "",
            "stage": ("ok" if row[5] == "CERTIFIED_SAFE" else (
                "syntax" if "SYNTAX" in str(row[5]) else (
                    "assert" if "TESTS_FAILED" in str(row[5]) else "runtime"))),
        }
        if include_memory:
            cand_tests = rec.get("candidate_tests") or {}
            item |= {
                "reason": rec.get("reason"),
                "fail_sig": cand_tests.get("fail_sig") or "",
                "applied_edits": rec.get("applied_edits") or [],
            }
            if isinstance(rec.get("l1_memory_entry"), dict):
                item["l1_memory_entry"] = rec["l1_memory_entry"]
        out.append(item)
    return out


def verify_refactor(index: Index, *, revision: str | None = None, scope: str = ".",
                    candidate_id: str | None = None, edits: list[dict] | None = None,
                    intent: str | None = None, test_cmd: list[str] | None = None,
                    auto_select_tests: bool = True, max_selected_tests: int = 5,
                    timeout: int = 120, repo_path_override: Path | None = None,
                    extra_pythonpath: tuple[str, ...] = (),
                    setup_files: dict[str, str] | None = None,
                    record_db: Path | None = None,
                    strict_api: bool = False,
                    allow_test_edits: bool = False) -> dict:
    """Verify a structural refactoring candidate inside a clean isolated checkout.

    Either supply `candidate_id` (matching an `optimize-structure` candidate, auto-generating edits
    for `dead_symbol` / `misplaced_file` or pairing with explicit `edits`) OR supply `edits` directly.
    When `test_cmd` is omitted and `auto_select_tests=True`, automatically selects targeted regression
    tests for the candidate's touched files and symbols.
    """
    scope = repo_path(scope)
    base = index.find(revision)
    base_sha = base["sha"]
    repo = _resolve_repo(index, repo_path_override)

    selected_candidate: dict | None = None
    if candidate_id is not None:
        plan = optimize_structure(index, revision=base_sha, scope=scope, limit=30)
        selected_candidate = next((c for c in plan["candidates"] if c["id"] == candidate_id), None)
        if selected_candidate is None:
            available = [c["id"] for c in plan["candidates"][:10]]
            raise ValueError(f"Candidate {candidate_id!r} not found in optimize-structure plan (available: {available}).")
        if edits is None:
            edits = edits_for_candidate(selected_candidate)
        if intent is None:
            intent = selected_candidate["intent"]

    if not edits:
        raise ValueError("Provide either --candidate <id> (for dead_symbol/misplaced_file) or --edits <json>.")

    kind = selected_candidate["kind"] if selected_candidate is not None else "custom_refactor"
    intent = intent or f"Verify {len(edits)} refactoring edit(s)"
    ignore_paths = frozenset((setup_files or {}).keys())

    # Derive touched files & symbols for automatic targeted test selection
    touched_files: list[str] = []
    touched_symbols: list[str] = []
    if selected_candidate is not None:
        det = selected_candidate.get("details", {})
        touched_files.extend(det.get("touched_files", ()))
        if det.get("name"):
            touched_symbols.append(str(det["name"]))
        for subkey in ("keep", "retire"):
            if isinstance(det.get(subkey), dict) and det[subkey].get("name"):
                touched_symbols.append(str(det[subkey]["name"]))
    for ed in edits:
        if isinstance(ed, dict):
            for pkey in ("path", "target"):
                if ed.get(pkey) and str(ed[pkey]) not in touched_files:
                    touched_files.append(str(ed[pkey]))
            if ed.get("name") and str(ed["name"]) not in touched_symbols:
                touched_symbols.append(str(ed["name"]))

    test_selection_info: dict | None = None
    with TemporaryDirectory(prefix="git-advisor-worktree-", ignore_cleanup_errors=True) as tmp_root:
        worktree = Path(tmp_root) / "repo"
        _materialize_worktree(repo, base_sha, worktree, setup_files=setup_files)

        effective_test_cmd = test_cmd
        if effective_test_cmd is None and auto_select_tests and touched_files:
            sel = select_tests(
                index,
                touched_files=touched_files,
                touched_symbols=touched_symbols,
                intent=intent,
                revision=base_sha,
                scope=scope,
                limit=max_selected_tests,
                worktree=worktree,
            )
            test_selection_info = {
                "auto_selected": sel["selected_count"] > 0,
                "selected_count": sel["selected_count"],
                "total_test_files": sel["total_test_files"],
                "suite_reduction_pct": sel["suite_reduction_pct"],
                "selected_tests": [t["path"] for t in sel["selected_tests"]],
                "recommended_command": sel["recommended_command"],
            }
            if sel["selected_count"] > 0:
                effective_test_cmd = sel["recommended_command"]

        before_graph, before_object = extract_worktree_graph(worktree, scope=scope, ignore_paths=ignore_paths,
                                                               with_graph=True)
        baseline_tests = run_test_suite(worktree, test_cmd=effective_test_cmd, timeout=timeout, extra_pythonpath=extra_pythonpath)

        edit_error: str | None = None
        tamper_error: str | None = None
        applied: list[dict] = []
        after_graph: dict | None = None
        after_object = None
        candidate_tests: dict | None = None
        breaking_issues: list[dict] = []

        try:
            applied = apply_edits(worktree, edits, allow_test_edits=allow_test_edits)
        except TestTamperError as exc:
            tamper_error = str(exc)
        except (ValueError, OSError, SyntaxError) as exc:
            edit_error = str(exc)

        if edit_error is None and tamper_error is None:
            after_graph, after_object = extract_worktree_graph(worktree, scope=scope, ignore_paths=ignore_paths,
                                                                 with_graph=True)
            if not after_graph["syntax_errors"]:
                from git_advisor.application.breaking import detect_breaking_api
                from git_advisor.application.freshness import read_sources

                changed_paths = sorted({path for path in touched_files
                                        if path.endswith((".py", ".pyi")) and (worktree / path).is_file()})
                before_sources = read_sources(index, base_sha, changed_paths) if changed_paths else {}
                after_sources = {}
                for path in changed_paths:
                    try:
                        after_sources[path] = (worktree / path).read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        continue
                breaking_issues = detect_breaking_api(before_object, after_object,
                                                      before_sources=before_sources, after_sources=after_sources)
                candidate_tests = run_test_suite(worktree, test_cmd=effective_test_cmd, timeout=timeout, extra_pythonpath=extra_pythonpath)

    # Compute exact structural graph delta
    graph_delta: dict | None = None
    new_import_cycles = 0
    if after_graph is not None:
        metric_keys = ("files", "loc", "nodes", "edges", "non_contains_edges", "hard_import_cycles", "lazy_coupling_sccs", "max_scc_size")
        graph_delta = {k: after_graph[k] - before_graph[k] for k in metric_keys}
        before_cycle_sets = {frozenset(c) for c in before_graph["hard_cycle_sets"]}
        after_cycle_sets = {frozenset(c) for c in after_graph["hard_cycle_sets"]}
        new_import_cycles = len(after_cycle_sets - before_cycle_sets)
        graph_delta["new_import_cycles"] = new_import_cycles

    # Issue deterministic certification verdict
    runtime_integrity = (candidate_tests or {}).get("integrity") or {}
    runtime_tampered = bool(runtime_integrity.get("tampered"))
    if tamper_error is not None:
        verdict = "REJECTED_TEST_TAMPER"
        reason = tamper_error
    elif edit_error is not None:
        verdict = "REJECTED_EDIT_ERROR"
        reason = f"Failed to apply candidate edits: {edit_error}"
    elif after_graph is not None and after_graph["syntax_errors"]:
        verdict = "REJECTED_SYNTAX_ERROR"
        first_err = after_graph["syntax_errors"][0]
        reason = f"Syntax error in {first_err['path']}:{first_err['line']} ({first_err['message']})"
    elif not baseline_tests["passed"]:
        verdict = "INCONCLUSIVE_BASELINE_FAILED"
        reason = f"Baseline test suite failed before edits ({baseline_tests['summary']})"
    elif runtime_tampered:
        verdict = "REJECTED_TEST_TAMPER"
        details = ", ".join(
            f"{k}={runtime_integrity[k]}" for k in ("changed", "missing", "added") if runtime_integrity.get(k)
        )
        reason = f"Candidate modified protected test/config files during execution ({details})."
    elif candidate_tests is None or not candidate_tests["passed"]:
        verdict = "REJECTED_TESTS_FAILED"
        reason = f"Candidate broke test suite ({candidate_tests['summary'] if candidate_tests else 'not run'})"
    elif breaking_issues and strict_api:
        verdict = "REJECTED_BREAKING_API"
        reason = (f"Tests passed, but candidate breaks public API: "
                  + ", ".join(f"{issue['kind']} {issue['symbol']}" for issue in breaking_issues[:5]))
    elif new_import_cycles > 0:
        verdict = "REJECTED_NEW_CYCLE"
        reason = f"Tests passed, but candidate introduced {new_import_cycles} new hard import cycle(s)."
    else:
        verdict = "CERTIFIED_SAFE"
        reason = (
            f"Baseline & candidate tests passed ({candidate_tests['summary']}), "
            f"0 new import cycles, LOC delta={graph_delta['loc']:+d}, edges delta={graph_delta['edges']:+d}."
        )

    baseline_integrity = (baseline_tests or {}).get("integrity") or {}
    payload = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "index": index_identity(index),
        "base_sha": base_sha,
        "scope": scope,
        "candidate_id": candidate_id,
        "kind": kind,
        "intent": intent,
        "verdict": verdict,
        "certified": verdict == "CERTIFIED_SAFE",
        "provenance": TAG_PASS if verdict == "CERTIFIED_SAFE" else "",
        "reason": reason,
        "predicted_outcome": selected_candidate["predicted_outcome"] if selected_candidate is not None else None,
        "applied_edits": applied,
        "edit_error": edit_error,
        "tamper_error": tamper_error,
        "test_suite_sha": runtime_integrity.get("test_suite_sha") or baseline_integrity.get("test_suite_sha"),
        "tamper_check": runtime_integrity or baseline_integrity,
        "before_graph": {k: v for k, v in before_graph.items() if k != "hard_cycle_sets"},
        "after_graph": ({k: v for k, v in after_graph.items() if k != "hard_cycle_sets"} if after_graph is not None else None),
        "graph_delta": graph_delta,
        "test_selection": test_selection_info,
        "baseline_tests": baseline_tests,
        "candidate_tests": candidate_tests,
        "breaking_api": __import__("git_advisor.application.breaking", fromlist=["breaking_summary"]).breaking_summary(breaking_issues),
        "strict_api": strict_api,
    }
    signed = payload | {"packet_sha256": json_sha256(payload)}
    if record_db is not None:
        signed["verification_id"] = record_verification(record_db, signed)
    return signed

# --- application service facade ---

from pathlib import Path
from typing import Any

from git_advisor.application.base import DomainService


class VerifyService(DomainService):
    def verify(self, *, revision: str | None = None, scope: str = ".", candidate_id: str | None = None,
               edits: list[dict] | None = None, intent: str | None = None, strict_api: bool = False,
               test_cmd: list[str] | None = None, timeout: int = 120, record: bool = False,
               repository: Path | None = None, extra_pythonpath: list[str] | None = None,
               auto_select_tests: bool = True, max_selected_tests: int = 5,
               allow_test_edits: bool = False) -> dict[str, Any]:
        from git_advisor.application.verifier import verify_refactor

        with self.uow_factory() as uow:
            report = verify_refactor(
                uow.index,  # type: ignore[arg-type]
                revision=revision,
                scope=scope,
                candidate_id=candidate_id,
                edits=edits,
                intent=intent,
                strict_api=strict_api,
                test_cmd=test_cmd,
                timeout=timeout,
                repo_path_override=repository,
                extra_pythonpath=tuple(extra_pythonpath or ()),
                auto_select_tests=auto_select_tests,
                max_selected_tests=max_selected_tests,
                allow_test_edits=allow_test_edits,
            )
            if record:
                report["verification_id"] = uow.verifications.add(report)
                uow.commit()
            return report

    def agent_loop(self, *, revision: str | None = None, scope: str = ".", candidate_id: str | None = None,
                   ollama_model: str | None = None, ollama_port: int = 11434, ollama_timeout: int = 120,
                   max_attempts: int = 3, test_cmd: list[str] | None = None, timeout: int = 120,
                   record: bool = False, repository: Path | None = None,
                   extra_pythonpath: list[str] | None = None,
                   auto_select_tests: bool = True, max_selected_tests: int = 5,
                   memory_hub: Path | None = None) -> dict[str, Any]:
        from git_advisor.application.agent_loop import run_agent_loop

        with self.uow_factory() as uow:
            report = run_agent_loop(
                uow.index,  # type: ignore[arg-type]
                revision=revision,
                scope=scope,
                candidate_id=candidate_id,
                ollama_model=ollama_model,
                ollama_port=ollama_port,
                ollama_timeout=ollama_timeout,
                max_attempts=max_attempts,
                test_cmd=test_cmd,
                timeout=timeout,
                repo_path_override=repository,
                extra_pythonpath=tuple(extra_pythonpath or ()),
                auto_select_tests=auto_select_tests,
                max_selected_tests=max_selected_tests,
                memory_hub=memory_hub,
            )
            if record and report.get("final_verification") is not None:
                report["final_verification"]["verification_id"] = uow.verifications.add(
                    report["final_verification"]
                )
                uow.commit()
            return report
