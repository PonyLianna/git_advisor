"""Lightweight offline performance + token-budget gate for git_advisor.

Measures cold/incremental index, advise latency/token budgets, gate latency, freshness overhead
and optional snippet budget on a deterministic synthetic repo plus optional --repo.

Usage:
    python benchmarks/perf_gate.py [--repo .] [--output .benchmark_cache/perf_gate.json]
"""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from git_advisor.application import advise  # noqa: E402
from git_advisor.application.context_pack import estimate_tokens  # noqa: E402
from git_advisor.application.freshness import check_index_freshness  # noqa: E402
from git_advisor.application.gate import gate  # noqa: E402
from git_advisor.core.git import Repository  # noqa: E402
from git_advisor.core.index import Index, write_index  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _make_repo(root: Path) -> Path:
    repo = root / "perf_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Perf")
    _git(repo, "config", "user.email", "perf@example.com")
    files = {
        "pkg/__init__.py": "",
        "pkg/core.py": "def core(x):\n    return x + 1\n",
        "pkg/api.py": "import core\n\ndef handle(x):\n    return core(x)\n",
        "pkg/utils.py": "def clean(x):\n    return x.strip()\n",
        "tests/test_core.py": "import unittest\nfrom pkg.core import core\n\nclass T(unittest.TestCase):\n    def test_core(self):\n        self.assertEqual(core(1), 2)\n",
    }
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: synthetic core")
    return repo


def _measure_advise(index: Index, intent: str, runs: int = 5, *, snippets: bool = False) -> dict:
    times, tokens, max_snippet_tokens = [], [], 0
    for _ in range(runs):
        started = time.perf_counter()
        packet = advise(index, intent, include_llm_context=True, include_snippets=snippets)
        times.append((time.perf_counter() - started) * 1000.0)
        tokens.append(packet["llm_context"]["token_budget"]["compact_tokens_est"])
        if snippets:
            max_snippet_tokens = max(max_snippet_tokens, estimate_tokens(packet.get("snippets") and "\n".join(
                item["text"] for item in packet["snippets"])))
    ordered = sorted(times)
    return {
        "runs": runs,
        "p50_ms": round(statistics.median(times), 2),
        "p95_ms": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 2),
        "compact_tokens_max": max(tokens),
        "snippet_tokens_max": max_snippet_tokens if snippets else None,
    }


def run_perf_gate(repo: Path | None = None, run_gate: bool = True) -> dict:
    metrics: dict = {}
    checks: dict = {}
    with TemporaryDirectory(prefix="git-advisor-perf_") as tmp:
        root = Path(tmp)
        synthetic = _make_repo(root)
        synthetic_db = root / "synthetic.sqlite"
        started = time.perf_counter()
        write_index(synthetic_db, Repository(synthetic), "main", None, 25, ())
        metrics["cold_index_seconds"] = round(time.perf_counter() - started, 3)

        first_sha = _git(synthetic, "rev-parse", "HEAD")
        (synthetic / "pkg" / "utils.py").write_text("def clean(x):\n    return x.strip().lower()\n", encoding="utf-8")
        _git(synthetic, "add", "-A")
        _git(synthetic, "commit", "-m", "fix: lowercase cleaned values")
        started = time.perf_counter()
        write_index(synthetic_db, Repository(synthetic), "main", first_sha, 25, ())
        metrics["incremental_index_seconds"] = round(time.perf_counter() - started, 3)
        checks["incremental_index_lt_1_5s"] = metrics["incremental_index_seconds"] < 1.5

        with closing(sqlite3.connect(synthetic_db)) as conn:
            index = Index(conn)
            metrics["advise_compact"] = _measure_advise(index, "clean utility values", runs=5)
            checks["advise_compact_tokens_le_350"] = metrics["advise_compact"]["compact_tokens_max"] <= 350
            checks["advise_p50_lt_1200ms"] = metrics["advise_compact"]["p50_ms"] < 1200
            checks["advise_p95_lt_2500ms"] = metrics["advise_compact"]["p95_ms"] < 2500

            snippets = advise(index, "clean utility values", include_llm_context=True, include_snippets=True)
            snippet_text = "\n".join(item["text"] for item in snippets.get("snippets") or ())
            metrics["snippet_tokens"] = estimate_tokens(snippet_text)
            checks["snippets_le_2000_tokens"] = metrics["snippet_tokens"] <= 2000

            freshness_times = []
            for _ in range(5):
                started = time.perf_counter()
                check_index_freshness(index, ["pkg/utils.py"], cwd=synthetic)
                freshness_times.append((time.perf_counter() - started) * 1000.0)
            metrics["freshness_ms_p50"] = round(statistics.median(freshness_times), 2)

            if run_gate:
                gate_times, gate_elapsed = [], []
                for _ in range(10):
                    started = time.perf_counter()
                    result = gate(index, files=["pkg/utils.py"], repo_path_override=synthetic)
                    gate_times.append((time.perf_counter() - started) * 1000.0)
                    gate_elapsed.append(result["elapsed_ms"])
                metrics["gate_wall_ms_p50"] = round(statistics.median(gate_times), 2)
                metrics["gate_internal_ms_p50"] = round(statistics.median(gate_elapsed), 2)
                checks["gate_internal_lt_500ms"] = metrics["gate_internal_ms_p50"] < 500

        if repo is not None:
            real_db = root / "real.sqlite"
            started = time.perf_counter()
            write_index(real_db, Repository(repo), "HEAD", None, 25, ())
            metrics["repo_cold_index_sidecar_seconds"] = round(time.perf_counter() - started, 3)
            with closing(sqlite3.connect(real_db)) as conn:
                index = Index(conn)
                # Warm the persistent ranker cache so the gate measures steady-state advise latency.
                advise(index, "fix repository analysis", include_llm_context=True)
                metrics["repo_advise_compact"] = _measure_advise(index, "fix repository analysis", runs=3)
                checks["repo_advise_tokens_le_350"] = metrics["repo_advise_compact"]["compact_tokens_max"] <= 350
                checks["repo_advise_p50_lt_500ms"] = metrics["repo_advise_compact"]["p50_ms"] < 500
                freshness_times = []
                for _ in range(5):
                    started = time.perf_counter()
                    check_index_freshness(index, [], cwd=Path(repo).resolve())
                    freshness_times.append((time.perf_counter() - started) * 1000.0)
                metrics["repo_freshness_ms_p50"] = round(statistics.median(freshness_times), 2)
                checks["freshness_lt_80ms"] = metrics["repo_freshness_ms_p50"] < 80

    return {
        "schema": "perf-gate-v1",
        "metrics": metrics,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=None, help="optional real repo to include in measurements")
    parser.add_argument("--output", type=Path, default=None, help="optional JSON output path")
    parser.add_argument("--seal", action="store_true", help="write an immutable sealed single-run record")
    args = parser.parse_args(argv)
    report = run_perf_gate(args.repo, run_gate=True)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    if args.seal:
        from benchmarks.sealed_runner import seal_single_run

        sealed = seal_single_run(
            "perf_gate", report, question="Performance and token-budget gate snapshot",
            inputs={"repo": str(args.repo) if args.repo is not None else None},
        )
        print(f"Sealed record: {sealed}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
