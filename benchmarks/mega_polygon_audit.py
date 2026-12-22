"""Extended real-repository polygon audit for git_advisor (notebooks + polyglot + federation).

Streams one shallow bare clone at a time, indexes it with git_advisor, measures notebook
health, indexing time, SQLite size, explore latency/tokens, causal advise ranking/coverage,
and structural gate risk, appends a checkpoint line to JSONL, then deletes the clone.

Tiers:
    --tier pilot   # 8 notebook + 8 polyglot repos + 2 federation pairs (default)
    --tier full    # every repository / pair in the catalog

Usage:
    python benchmarks/mega_polygon_audit.py --tier pilot \\
        --output .benchmark_cache/polygon_results.jsonl \\
        --summary-out .benchmark_cache/polygon_summary.json
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from git_advisor.application.advise import advise
from git_advisor.application.explore import explore
from git_advisor.application.federation import cross_repo_impact
from git_advisor.application.risk_model import structural_risk_axes
from git_advisor.core.git import Repository
from git_advisor.core.index import Index, write_index
from git_advisor.domain.notebook import is_notebook_path, parse_notebook
from git_advisor.domain.normalization import words


# (cohort, split, repo_slug, stack, depth, notes)
CATALOG: tuple[tuple[str, str, str, str, int, str], ...] = (
    # A. Jupyter notebooks / ML-DS heavyweights (18)
    ("A", "train", "fastai/fastai", "Python + nbdev .ipynb", 250, "nbdev ipynb <-> py"),
    ("A", "train", "fastai/fastbook", "ipynb + Markdown + base64", 250, "large cookbook notebooks"),
    ("A", "test_unseen", "fastai/course22", "ipynb experiments", 250, "research notebooks"),
    ("A", "train", "huggingface/notebooks", "hundreds of ipynb", 250, "parser robustness"),
    ("A", "test_unseen", "huggingface/cookbook", "ipynb + Markdown", 250, "modern AI notebooks"),
    ("A", "train", "openai/openai-cookbook", "ipynb + md + py", 250, "high churn mixed content"),
    ("A", "test_unseen", "google-gemini/cookbook", "ipynb + async Python", 250, "top-level await"),
    ("A", "train", "pytorch/tutorials", "py + ipynb + Sphinx", 250, "mixed scripts/notebooks"),
    ("A", "train", "keras-team/keras-io", "py <-> ipynb + md", 250, "code/notebook pairs"),
    ("A", "train", "mlflow/mlflow", "Python + examples ipynb + TS", 250, "prod ML repo"),
    ("A", "test_unseen", "scikit-learn/scikit-learn", "Python + Cython + tests", 250, "issue/select-tests reference"),
    ("A", "test_unseen", "rasbt/LLMs-from-scratch", "ipynb + py modules + tests", 250, "clean notebook ground truth"),
    ("A", "train", "langchain-ai/langgraph", "async Python + ipynb", 250, "multiline await graphs"),
    ("A", "train", "plotly/plotly.py", "Python + JS + ipynb", 250, "heavy JSON/HTML outputs"),
    ("A", "train", "shap/shap", "Python + C++ + ipynb", 250, "native + ML notebooks"),
    ("A", "train", "ultralytics/ultralytics", "Python + Colab ipynb + YAML", 250, "vision ML"),
    ("A", "train", "Qiskit/qiskit-tutorials", "Python + quantum ipynb", 250, "scientific notebooks"),
    ("A", "test_unseen", "jupyterlab/jupyterlab", "TS + Python + ipynb fixtures", 250, "Jupyter meta-test"),
    # B. all 21 UniversalTreeSitterExtractor languages + Python AST
    ("B", "train", "fastapi/fastapi", "Python", 250, "Python"),
    ("B", "train", "encode/httpx", "Python", 250, "Python"),
    ("B", "train", "pydantic/pydantic", "Python", 250, "Python"),
    ("B", "test_unseen", "python/cpython", "Python", 250, "Python from 34"),
    ("B", "test_unseen", "pytest-dev/pytest", "Python", 250, "Python"),
    ("B", "train", "trpc/trpc", "TypeScript", 250, "TypeScript"),
    ("B", "train", "eclipse-theia/theia", "TypeScript", 250, "TypeScript"),
    ("B", "train", "mrdoob/three.js", "JavaScript", 250, "JavaScript"),
    ("B", "train", "expressjs/express", "JavaScript", 250, "JavaScript"),
    ("B", "train", "cli/cli", "Go", 250, "Go"),
    ("B", "train", "gin-gonic/gin", "Go", 250, "Go"),
    ("B", "train", "astral-sh/ruff", "Rust", 250, "Rust"),
    ("B", "train", "tokio-rs/tokio", "Rust", 250, "Rust"),
    ("B", "train", "spring-projects/spring-petclinic", "Java", 250, "Java"),
    ("B", "train", "google/guava", "Java", 250, "Java"),
    ("B", "train", "ktorio/ktor", "Kotlin", 250, "Kotlin"),
    ("B", "train", "AutoMapper/AutoMapper", "C#", 250, "C#"),
    ("B", "train", "jellyfin/jellyfin", "C#", 250, "C#"),
    ("B", "train", "redis/redis", "C", 250, "C"),
    ("B", "train", "curl/curl", "C", 250, "C"),
    ("B", "train", "duckdb/duckdb", "C++ + SQL + Python", 250, "C++"),
    ("B", "train", "discourse/discourse", "Ruby", 250, "Ruby"),
    ("B", "train", "laravel/framework", "PHP", 250, "PHP"),
    ("B", "train", "vapor/vapor", "Swift", 250, "Swift"),
    ("B", "train", "typelevel/cats", "Scala", 250, "Scala"),
    ("B", "train", "flutter/packages", "Dart", 250, "Dart"),
    ("B", "train", "phoenixframework/phoenix", "Elixir", 250, "Elixir"),
    ("B", "train", "neovim/neovim", "C + Lua", 250, "Lua"),
    ("B", "train", "ziglang/zig", "Zig", 250, "Zig"),
    ("B", "train", "dw-0/kiauh", "Bash / Shell", 250, "Bash/Shell"),
    ("B", "train", "terraform-aws-modules/terraform-aws-eks", "HCL / Terraform", 250, "HCL new"),
    ("B", "train", "dbt-labs/jaffle_shop", "SQL", 250, "SQL new"),
    ("B", "train", "apache/airflow", "Python + SQL", 250, "SQL new"),
    # C. other POLYGLOT_34 languages / extension to 42 languages
    ("C", "train", "nim-lang/Nim", "Nim", 250, "Nim"),
    ("C", "train", "crystal-lang/crystal", "Crystal", 250, "Crystal"),
    ("C", "train", "vlang/v", "V", 250, "V"),
    ("C", "train", "lowRISC/opentitan", "SystemVerilog + C + Python", 250, "SystemVerilog"),
    ("C", "train", "erlang/otp", "Erlang", 250, "Erlang"),
    ("C", "train", "jgm/pandoc", "Haskell", 250, "Haskell"),
    ("C", "train", "ocaml/ocaml", "OCaml", 250, "OCaml"),
    ("C", "train", "metabase/metabase", "Clojure", 250, "Clojure"),
    ("C", "train", "leanprover/lean4", "Lean 4", 250, "Lean"),
    ("C", "train", "JuliaLang/julia", "Julia", 250, "Julia"),
    ("C", "train", "tidyverse/ggplot2", "R", 250, "R"),
    ("C", "train", "cp2k/cp2k", "Fortran", 250, "Fortran"),
    ("C", "train", "quarto-dev/quarto-cli", "TS + Python + R + Julia + ipynb", 250, "Quarto"),
    ("C", "train", "nix-community/home-manager", "Nix", 250, "Nix"),
    ("C", "train", "OpenZeppelin/openzeppelin-contracts", "Solidity", 250, "Solidity"),
    ("C", "train", "jashkenas/coffeescript", "CoffeeScript", 250, "CoffeeScript"),
    ("C", "train", "AssemblyScript/assemblyscript", "AssemblyScript", 250, "AssemblyScript"),
    ("C", "train", "SDWebImage/SDWebImage", "Objective-C", 250, "Objective-C"),
    ("C", "train", "mojolicious/mojo", "Perl", 250, "Perl"),
    ("C", "train", "apache/groovy", "Groovy", 250, "Groovy"),
    ("C", "train", "grpc/grpc", "Protobuf + C++ + Python + Go", 250, "Protobuf"),
)

# D. zero-checkout federation pairs: (split, library, consumer, stack)
PAIRS: tuple[tuple[str, str, str, str], ...] = (
    ("train", "encode/httpcore", "encode/httpx", "Python"),
    ("train", "pallets/werkzeug", "pallets/flask", "Python"),
    ("train", "encode/starlette", "fastapi/fastapi", "Python"),
    ("train", "pydantic/pydantic-core", "pydantic/pydantic", "Rust -> Python"),
    ("train", "huggingface/tokenizers", "huggingface/transformers", "Rust -> Python"),
)

PILOT_SLUGS = frozenset({
    "fastai/fastai", "fastai/fastbook", "huggingface/notebooks", "openai/openai-cookbook",
    "rasbt/LLMs-from-scratch", "mlflow/mlflow", "google-gemini/cookbook", "jupyterlab/jupyterlab",
    "astral-sh/ruff", "cli/cli", "duckdb/duckdb", "laravel/framework", "phoenixframework/phoenix",
    "terraform-aws-modules/terraform-aws-eks", "dbt-labs/jaffle_shop",
    "spring-projects/spring-petclinic",
})
PILOT_PAIRS = frozenset({("encode/httpcore", "encode/httpx"), ("pallets/werkzeug", "pallets/flask")})
# Giant repositories stay blobless; ordinary/notebook repos clone the pack once (5-10x faster indexing).
GIANT_REPOS = frozenset({
    "torvalds/linux", "openjdk/jdk", "JetBrains/kotlin", "rust-lang/rust", "microsoft/vscode",
    "python/cpython", "dotnet/runtime", "golang/go", "ggml-org/llama.cpp", "flutter/flutter",
    "huggingface/transformers",
})


def _safe_name(repo: str) -> str:
    return repo.replace("/", "__")


def _rmtree(path: Path) -> None:
    if not path.exists():
        return
    def _onerror(func, target, _exc):
        try:
            Path(target).chmod(0o700)
            func(target)
        except OSError:
            pass
    shutil.rmtree(path, onerror=_onerror)


def _clone(url: str, dest: Path, depth: int, timeout: int, *, blobless: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    command = ["git", "clone", "--bare", "--single-branch", f"--depth={depth}"]
    if blobless:
        command.append("--filter=blob:none")
    command.extend([url, str(dest)])
    subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)


def _catalog_entry(cohort: str, split: str, repo: str, stack: str, depth: int, notes: str) -> dict:
    return {"cohort": cohort, "split": split, "repo": repo, "url": f"https://github.com/{repo}.git",
            "stack": stack, "depth": depth, "notes": notes}


def selected_repos(tier: str, cohorts: set[str], max_repos: int | None) -> list[dict]:
    entries = [_catalog_entry(*row) for row in CATALOG]
    if tier == "pilot":
        entries = [item for item in entries if item["repo"] in PILOT_SLUGS]
    entries = [item for item in entries if item["cohort"] in cohorts]
    if max_repos is not None:
        entries = entries[:max_repos]
    return entries


def selected_pairs(tier: str, max_pairs: int | None) -> list[dict]:
    pairs = [{"cohort": "D", "split": split, "lib": lib, "app": app, "stack": stack,
              "url_lib": f"https://github.com/{lib}.git", "url_app": f"https://github.com/{app}.git"}
             for split, lib, app, stack in PAIRS]
    if tier == "pilot":
        pairs = [item for item in pairs if (item["lib"], item["app"]) in PILOT_PAIRS]
    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    return pairs


def _safe_explore(index: Index, graph, max_tokens: int, runs: int) -> dict:
    candidates = sorted(
        (node for node in graph.nodes.values()
         if node.kind in {"function", "class"} and not node.path.startswith(("tests/", "test/"))
         and not is_notebook_path(node.path) and len(node.name.rsplit(".", 1)[-1]) >= 3),
        key=lambda node: (node.path.count("/"), node.path, node.name),
    )
    if not candidates:
        candidates = sorted((node for node in graph.nodes.values()
                             if node.kind in {"function", "class"} and len(node.name) >= 3),
                            key=lambda node: (node.path, node.name))
    if not candidates:
        return {"status": "no_symbols"}
    target = candidates[0]
    latencies: list[float] = []
    tokens: list[int] = []
    for _ in range(max(1, runs)):
        started = time.perf_counter()
        try:
            payload = explore(index, symbol=target.name, file=target.path, max_tokens=max_tokens)
        except Exception as exc:
            return {"status": "error", "error": str(exc)[:160], "symbol": target.name, "path": target.path}
        latencies.append((time.perf_counter() - started) * 1000.0)
        tokens.append(int(payload["token_budget"]["tokens_est"]))
    return {
        "status": "ok", "symbol": target.name, "path": target.path,
        "p50_ms": round(statistics.median(latencies), 2),
        "tokens": int(statistics.median(tokens)), "runs": runs,
    }


def _advise_eval(index: Index, eval_commits: int) -> dict:
    rows = index.rows().fetchall()
    if len(rows) < 2:
        return {"status": "insufficient_history", "commits": 0}
    selected: list[tuple[Any, Any, list[str]]] = []
    for prev_row, cur_row in zip(rows[:-1], rows[1:]):
        commit = json.loads(cur_row["commit_record"])
        if commit.get("parents", [])[:1] != [prev_row["sha"]]:
            continue
        changes = json.loads(cur_row["changes"])
        actual = [item["path"] for item in changes if item.get("path")]
        if not actual or not commit.get("subject"):
            continue
        selected.append((prev_row, cur_row, actual))
    selected = selected[-max(1, eval_commits):]
    if not selected:
        return {"status": "no_eligible_commits", "commits": 0}
    hits1 = hits5 = 0
    recalls: list[float] = []
    mrrs: list[float] = []
    covered = checked = 0
    latencies: list[float] = []
    for prev_row, cur_row, actual in selected:
        commit = json.loads(cur_row["commit_record"])
        started = time.perf_counter()
        try:
            packet = advise(index, commit["subject"], revision=prev_row["sha"], top_k=5,
                            include_llm_context=False)
        except Exception:
            continue
        latencies.append((time.perf_counter() - started) * 1000.0)
        ranked = [row["path"] for row in packet.get("impact", {}).get("files", [])]
        truth = set(actual)
        if ranked and ranked[0] in truth:
            hits1 += 1
        top5 = set(ranked[:5])
        if truth & top5:
            hits5 += 1
        recalls.append(len(truth & top5) / len(truth))
        mrr = 0.0
        for rank, path in enumerate(ranked[:10], 1):
            if path in truth:
                mrr = 1.0 / rank
                break
        mrrs.append(mrr)
        interval = (packet.get("blast_radius") or {}).get("size_interval")
        if isinstance(interval, list) and len(interval) == 2:
            checked += 1
            if interval[0] <= len(actual) <= interval[1]:
                covered += 1
    n = len(recalls)
    return {
        "status": "ok" if n else "no_scored_commits", "commits": n,
        "pass_at_1": round(hits1 / n, 4) if n else None,
        "pass_at_5": round(hits5 / n, 4) if n else None,
        "recall_at_5": round(statistics.mean(recalls), 4) if n else None,
        "mrr": round(statistics.mean(mrrs), 4) if n else None,
        "logcqr_90_coverage": round(covered / checked, 4) if checked else None,
        "advise_p50_ms": round(statistics.median(latencies), 2) if latencies else None,
    }


def _gate_eval(index: Index) -> dict:
    rows = index.rows().fetchall()
    if len(rows) < 2:
        return {"status": "insufficient_history"}
    cur_row = rows[-1]
    prev_row = rows[-2]
    changes = json.loads(cur_row["changes"])
    changed = sorted({item["path"] for item in changes if item.get("path")})
    if not changed:
        return {"status": "no_semantic_changes"}
    started = time.perf_counter()
    axes = structural_risk_axes(index, changed, revision=prev_row["sha"])
    elapsed = (time.perf_counter() - started) * 1000.0
    return {
        "status": "ok", "core_ms": round(elapsed, 2),
        "incomplete_walk": bool(axes.get("incomplete_walk")),
        "unused_axes": sorted({item.get("reason", "") for item in axes.get("unused_axes", [])}),
        "overall_risk": axes.get("overall_risk"),
    }


def audit_repo(entry: dict, workdir: Path, *, max_commits: int, explore_runs: int,
               eval_commits: int, clone_timeout: int, notebook_sample: int,
               per_repo_timeout: int | None = None) -> dict:
    repo_slug = entry["repo"]
    clone_dir = workdir / _safe_name(repo_slug)
    db_path = workdir / (_safe_name(repo_slug) + ".sqlite")
    _rmtree(clone_dir)
    if db_path.exists():
        db_path.unlink()
    result: dict[str, Any] = {
        "repo": repo_slug, "cohort": entry["cohort"], "split": entry["split"],
        "stack": entry["stack"], "notes": entry["notes"], "url": entry["url"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    deadline = time.monotonic() + per_repo_timeout if per_repo_timeout else None

    def check_deadline() -> None:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError(f"per-repo timeout after {per_repo_timeout}s")

    try:
        _clone(entry["url"], clone_dir, entry["depth"],
               min(clone_timeout, per_repo_timeout) if per_repo_timeout else clone_timeout,
               blobless=entry["repo"] in GIANT_REPOS)
        check_deadline()
        repo = Repository(clone_dir, allow_lazy_fetch=True)
        started = time.perf_counter()
        info = write_index(db_path, repo, "HEAD", None, max_commits, ())
        index_ms = (time.perf_counter() - started) * 1000.0
        check_deadline()
        result.update({
            "status": "ok", "indexed_commits": int(info.get("commits", 0)),
            "indexed_new": int(info.get("indexed", 0)), "reused": int(info.get("reused", 0)),
            "index_ms": round(index_ms, 1), "sqlite_bytes": db_path.stat().st_size,
            "documents": int(info.get("documents", 0)),
        })
        with closing(sqlite3.connect(db_path)) as connection:
            connection.row_factory = sqlite3.Row
            index = Index(connection)
            base = index.find(None)
            graph = index.graph(base)
            nodes = list(graph.nodes.values())
            file_nodes = [node for node in nodes if node.kind == "file"]
            ipynb_files = sorted(node.path for node in file_nodes if is_notebook_path(node.path))
            result["files"] = len(file_nodes)
            result["ipynb_files"] = len(ipynb_files)
            result["syntax_errors"] = sum(1 for d in graph.diagnostics if d["kind"] == "syntax_error")
            result["notebook_too_large"] = sum(1 for d in graph.diagnostics if d["kind"] == "notebook_too_large")
            broken_cells = 0
            inspected = 0
            for path in ipynb_files[:max(0, notebook_sample)]:
                try:
                    raw = repo.run("show", f"{base['sha']}:{path}")
                    notebook = parse_notebook(raw)
                    broken_cells += len(notebook.cell_errors)
                    inspected += 1
                except (OSError, ValueError):
                    continue
            result["ipynb_inspected"] = inspected
            result["ipynb_broken_cells"] = broken_cells
            check_deadline()
            result["explore"] = _safe_explore(index, graph, 2400, explore_runs)
            check_deadline()
            result["advise"] = _advise_eval(index, eval_commits)
            check_deadline()
            result["gate_core"] = _gate_eval(index)
    except Exception as exc:
        result.update({"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:240]}"})
    finally:
        _rmtree(clone_dir)
        if db_path.exists():
            db_path.unlink()
    return result


def audit_pair(pair: dict, workdir: Path, *, max_commits: int, clone_timeout: int,
               per_repo_timeout: int | None = None) -> dict:
    lib_db = workdir / (_safe_name(pair["lib"]) + ".sqlite")
    app_db = workdir / (_safe_name(pair["app"]) + ".sqlite")
    lib_dir = workdir / _safe_name(pair["lib"])
    app_dir = workdir / _safe_name(pair["app"])
    result: dict[str, Any] = {
        "pair": f"{pair['lib']} -> {pair['app']}", "cohort": "D", "split": pair["split"],
        "stack": pair["stack"], "lib": pair["lib"], "app": pair["app"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    try:
        _rmtree(lib_dir); _rmtree(app_dir)
        for db in (lib_db, app_db):
            if db.exists():
                db.unlink()
        clone_cap = min(clone_timeout, per_repo_timeout) if per_repo_timeout else clone_timeout
        _clone(pair["url_lib"], lib_dir, 250, clone_cap, blobless=pair["lib"] in GIANT_REPOS)
        _clone(pair["url_app"], app_dir, 250, clone_cap, blobless=pair["app"] in GIANT_REPOS)
        started = time.perf_counter()
        write_index(lib_db, Repository(lib_dir), "HEAD", None, max_commits, ())
        write_index(app_db, Repository(app_dir), "HEAD", None, max_commits, ())
        index_ms = (time.perf_counter() - started) * 1000.0
        if per_repo_timeout and index_ms > per_repo_timeout * 1000.0:
            raise TimeoutError(f"per-repo timeout after {per_repo_timeout}s")
        _rmtree(app_dir)  # zero-checkout: only app.sqlite remains
        with closing(sqlite3.connect(lib_db)) as connection:
            connection.row_factory = sqlite3.Row
            index = Index(connection)
            base = index.find(None)
            graph = index.graph(base)
            changed_files = sorted({node.path for node in graph.nodes.values()
                                    if node.kind == "file" and node.path.endswith((".py", ".pyi"))})[:80]
            changed_symbols = sorted({node.name.rsplit(".", 1)[-1] for node in graph.nodes.values()
                                      if node.kind in {"function", "class"}})[:80]
            cross = cross_repo_impact(
                primary_database=lib_db, primary_settings=index.settings(),
                changed_files=changed_files, changed_symbols=changed_symbols,
                databases=(str(app_db),),
            )
        repos = (cross or {}).get("repos", [])
        result.update({
            "status": "ok", "index_ms": round(index_ms, 1),
            "lib_sqlite_bytes": lib_db.stat().st_size, "app_sqlite_bytes": app_db.stat().st_size,
            "zero_checkout": not app_dir.exists(),
            "cross_repo_affected_files": len(repos[0].get("affected_files", [])) if repos else 0,
            "cross_repo_affected_symbols": len(repos[0].get("affected_symbols", [])) if repos else 0,
            "cross_repo_repos_checked": (cross or {}).get("databases_checked", 0),
        })
    except Exception as exc:
        result.update({"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:240]}"})
    finally:
        _rmtree(lib_dir); _rmtree(app_dir)
        for db in (lib_db, app_db):
            if db.exists():
                db.unlink()
    return result


def load_done(path: Path, retry_errors: bool) -> set[str]:
    done: set[str] = set()
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if retry_errors and item.get("status") == "error":
            continue
        key = item.get("pair") or item.get("repo")
        if key:
            done.add(key)
    return done


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def summarize(records: list[dict], output_path: Path | None = None) -> dict:
    repos = [item for item in records if "repo" in item]
    pairs = [item for item in records if "pair" in item]
    ok_repos = [item for item in repos if item.get("status") == "ok"]
    ok_pairs = [item for item in pairs if item.get("status") == "ok"]
    def p50(key: str, items: list[dict]) -> float | None:
        vals = [float(item.get(key)) for item in items if isinstance(item.get(key), (int, float))]
        return round(statistics.median(vals), 2) if vals else None
    summary = {
        "schema": "mega-polygon-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_records": len(records),
        "repos_total": len(repos), "repos_ok": len(ok_repos), "repos_error": len(repos) - len(ok_repos),
        "pairs_total": len(pairs), "pairs_ok": len(ok_pairs),
        "by_cohort": {},
        "ipynb_repos_with_notebooks": sum(1 for item in ok_repos if item.get("ipynb_files")),
        "ipynb_files_total": sum(int(item.get("ipynb_files", 0)) for item in ok_repos),
        "ipynb_broken_cells_total": sum(int(item.get("ipynb_broken_cells", 0)) for item in ok_repos),
        "index_ms_p50": p50("index_ms", ok_repos),
        "explore_p50": p50("p50_ms", [item.get("explore", {}) for item in ok_repos]),
        "gate_core_p50_ms": p50("core_ms", [item.get("gate_core", {}) for item in ok_repos]),
        "advise_commits": sum(int(item.get("advise", {}).get("commits", 0)) for item in ok_repos),
        "errors": [{"repo": item.get("repo") or item.get("pair"), "error": item.get("error")}
                   for item in records if item.get("status") != "ok"],
    }
    for cohort in ("A", "B", "C", "D"):
        group = [item for item in records if item.get("cohort") == cohort]
        summary["by_cohort"][cohort] = {
            "total": len(group), "ok": sum(1 for item in group if item.get("status") == "ok"),
        }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extended real-repo polygon audit")
    parser.add_argument("--tier", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--cohorts", default="A,B,C,D", help="Comma-separated cohorts")
    parser.add_argument("--repos", default=None, help="Comma-separated repo slugs to run (subset override)")
    parser.add_argument("--max-repos", type=int, default=None)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--skip-pairs", action="store_true")
    parser.add_argument("--commits", type=int, default=30, help="Max commits indexed per repo")
    parser.add_argument("--depth", type=int, default=None, help="Override clone depth")
    parser.add_argument("--clone-timeout", type=int, default=420)
    parser.add_argument("--per-repo-timeout", type=int, default=900, help="Best-effort wall clock cap per repo")
    parser.add_argument("--resume", action="store_true", default=True,
                        help="Skip repositories already present in --output (default; kept for explicit CLI)")
    parser.add_argument("--explore-runs", type=int, default=3)
    parser.add_argument("--eval-commits", type=int, default=3)
    parser.add_argument("--notebook-sample", type=int, default=25)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / ".benchmark_cache" / "polygon_results.jsonl")
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args(argv)
    cohorts = {part.strip().upper() for part in args.cohorts.split(",") if part.strip()}
    done = load_done(args.output, args.retry_errors)
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="polygon_audit_"))
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        if "D" in cohorts and not args.skip_pairs:
            for pair in selected_pairs(args.tier, args.max_pairs):
                key = f"{pair['lib']} -> {pair['app']}"
                if key in done:
                    print(f"[skip] pair {key}")
                    continue
                record = audit_pair(pair, workdir, max_commits=args.commits,
                                    clone_timeout=args.clone_timeout, per_repo_timeout=args.per_repo_timeout)
                append_record(args.output, record)
                print(f"[{record['status']}] pair {key}")
        wanted = {item.strip() for item in args.repos.split(",") if item.strip()} if args.repos else None
        entries = selected_repos(args.tier, cohorts - {"D"} or cohorts, args.max_repos)
        if wanted is not None:
            entries = [entry for entry in entries if entry["repo"] in wanted]
        for entry in entries:
            if entry["repo"] in done:
                print(f"[skip] {entry['repo']}")
                continue
            resolved = dict(entry)
            if args.depth is not None:
                resolved["depth"] = args.depth
            record = audit_repo(
                resolved, workdir, max_commits=args.commits, explore_runs=args.explore_runs,
                eval_commits=args.eval_commits, clone_timeout=args.clone_timeout,
                notebook_sample=args.notebook_sample, per_repo_timeout=args.per_repo_timeout,
            )
            append_record(args.output, record)
            print(f"[{record['status']}] {entry['repo']}"
                  + (f" — {record.get('error', '')}" if record.get("status") != "ok" else
                     f" files={record.get('files')} ipynb={record.get('ipynb_files')} "
                     f"index={record.get('index_ms')}ms"))
    finally:
        if args.workdir is None:
            _rmtree(workdir)
    records = []
    if args.output.is_file():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    summary = summarize(records, args.summary_out)
    print(json.dumps({k: v for k, v in summary.items() if k != "errors"}, indent=2, ensure_ascii=False))
    return 0 if summary["repos_error"] == 0 and summary["pairs_total"] == summary["pairs_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
