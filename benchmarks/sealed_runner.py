"""Reproducible sealed A/B comparison records for git_advisor benchmarks.

A base config plus a compact delta config select a scenario, baseline/candidate
overrides, and gates. Results are written to ``benchmarks/sealed/`` as immutable JSON
records containing git state, input SHA-256 digests, paired metrics, and PASS/FAIL.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import sqlite3
import statistics
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.replay_gate import (
    VilleEProcess,
    check_budget_parity,
    evaluate_paired,
    mcnemar_pvalue,
)

SEALED_DIR = REPO_ROOT / "benchmarks" / "sealed"
CONFIG_DIR = REPO_ROOT / "benchmarks" / "configs"
SCHEMA = "sealed-comparison-v1"
SINGLE_RUN_SCHEMA = "sealed-run-v1"


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val or val in {"null", "Null", "NULL", "~"}:
        return None
    if val in {"true", "True", "TRUE"}:
        return True
    if val in {"false", "False", "FALSE"}:
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [_parse_yaml_scalar(part) for part in inner.split(",")] if inner else []
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Zero-dependency fallback parser for simple indented YAML mapping/list config files."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    raw_lines = text.splitlines()
    for idx, raw_line in enumerate(raw_lines):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if stripped.startswith("- "):
            item = _parse_yaml_scalar(stripped[2:])
            if isinstance(parent, list):
                parent.append(item)
            continue
        if ":" not in stripped:
            continue
        key, _, rest = stripped.partition(":")
        key = key.strip().strip("'\"")
        # Strip inline comment outside quotes
        rest_clean = rest.strip()
        if rest_clean and not rest_clean.startswith(("'", '"')) and " #" in rest_clean:
            rest_clean = rest_clean.split(" #", 1)[0].strip()
        if rest_clean == "":
            # Peek next non-empty line to distinguish list vs nested dict
            next_is_list = False
            for nxt in raw_lines[idx + 1:]:
                ns = nxt.strip()
                if not ns or ns.startswith("#"):
                    continue
                next_is_list = ns.startswith("- ")
                break
            container: Any = [] if next_is_list else {}
            if isinstance(parent, dict):
                parent[key] = container
                stack.append((indent, container))
        else:
            if isinstance(parent, dict):
                parent[key] = _parse_yaml_scalar(rest_clean)
    return root


def load_config(path: Path | str) -> dict[str, Any]:
    target = Path(path)
    text = target.read_text(encoding="utf-8-sig")
    if target.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
            data = yaml.safe_load(text)
        except ImportError:
            data = _parse_simple_yaml(text)
        except Exception as exc:
            raise ValueError(f"Could not parse YAML config {target}: {exc}") from exc
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a JSON/YAML object: {target}")
    return data


def canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo), *args],
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def git_state(repo: Path = REPO_ROOT) -> dict[str, Any]:
    sha = _git(repo, "rev-parse", "HEAD")
    branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    porcelain = _git(repo, "status", "--porcelain")
    dirty_files = [line for line in porcelain.splitlines() if line.strip()]
    return {
        "sha": sha,
        "short_sha": sha[:12],
        "branch": branch,
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files[:50],
        "dirty_count": len(dirty_files),
    }


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", str(text)).strip("-").lower()
    return slug[:48] or "sealed"


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_sealed_record(record: dict[str, Any], *, slug: str, short_sha: str,
                        sealed_dir: Path | None = None) -> Path:
    """Write an immutable sealed record; refuses to overwrite an existing file."""
    directory = Path(sealed_dir) if sealed_dir is not None else SEALED_DIR
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{_timestamp()}_{_slugify(slug)}_{short_sha[:8]}.json"
    payload = json.dumps(record, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    with target.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    return target


def seal_single_run(name: str, metrics: dict[str, Any], *, question: str,
                    config: dict[str, Any] | None = None,
                    inputs: dict[str, Any] | None = None,
                    repo_root: Path = REPO_ROOT,
                    sealed_dir: Path | None = None) -> Path:
    git = git_state(repo_root)
    record = {
        "schema": SINGLE_RUN_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "name": name,
        "git": git,
        "config": config or {},
        "inputs": inputs or {},
        "metrics": metrics,
    }
    return write_sealed_record(record, slug=name, short_sha=git["short_sha"], sealed_dir=sealed_dir)


def _has_symbol(path: Path, symbol: str) -> bool:
    try:
        return symbol in path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def _shell_grep_read(repo: Path, symbol: str, runs: int) -> dict[str, Any]:
    """Baseline OFF arm: real shell grep + one subprocess Read per matched Python file."""
    from git_advisor.application.context_pack import estimate_tokens

    times: list[float] = []
    tokens: list[int] = []
    matched_files: list[str] = []
    for _ in range(max(1, runs)):
        started = time.perf_counter()
        grep = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(repo), "grep", "-n", "--", symbol],
            capture_output=True, text=True, check=False,
        )
        candidates: list[str] = []
        for line in grep.stdout.splitlines():
            if ":" not in line:
                continue
            path = line.split(":", 1)[0]
            if path.endswith(".py") and path not in candidates and (repo / path).is_file():
                candidates.append(path)
        read_text = [grep.stdout]
        for path in candidates:
            result = subprocess.run(
                [sys.executable, "-c",
                 "from pathlib import Path; import sys; print(Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace'))",
                 str(repo / path)],
                capture_output=True, text=True, check=False,
            )
            if result.returncode == 0:
                read_text.append(result.stdout)
        times.append((time.perf_counter() - started) * 1000.0)
        tokens.append(sum(estimate_tokens(item) for item in read_text))
        matched_files = candidates
    return {
        "strategy": "shell_grep_read",
        "runs": max(1, runs),
        "p50_ms": round(statistics.median(times), 2),
        "tokens": int(statistics.median(tokens)),
        "files_touched": len(matched_files),
        "hit_at_5": 1.0 if matched_files else 0.0,
        "matches": matched_files[:5],
    }

def _legacy_advise_select(index, symbol: str, runs: int) -> dict[str, Any]:
    from git_advisor.application.advise import advise
    from git_advisor.application.context_pack import estimate_tokens
    from git_advisor.application.test_selector import select_tests

    # Warm the persistent ranker cache / imports before timing.
    advise(index, symbol, top_k=5, include_llm_context=True)
    times: list[float] = []
    tokens: list[int] = []
    top_paths: list[str] = []
    for _ in range(max(1, runs)):
        started = time.perf_counter()
        packet = advise(index, symbol, top_k=5, include_llm_context=True)
        top_paths = [item["path"] for item in packet["impact"]["files"][:5]]
        tests = select_tests(
            index, touched_files=top_paths[:1], touched_symbols=(symbol,), intent=symbol,
            revision=packet["base_sha"], limit=3, sources={},
        )
        times.append((time.perf_counter() - started) * 1000.0)
        tokens.append(
            estimate_tokens(json.dumps(packet["llm_context"], ensure_ascii=False, separators=(",", ":")))
            + estimate_tokens(json.dumps(tests, ensure_ascii=False, separators=(",", ":")))
        )
    return {
        "strategy": "legacy_advise_select",
        "runs": max(1, runs),
        "p50_ms": round(statistics.median(times), 2),
        "tokens": int(statistics.median(tokens)),
        "files_touched": len(top_paths),
        "hit_at_5": 1.0 if top_paths else 0.0,
        "top5": top_paths[:5],
    }


def _explore_candidate(index, symbol: str, runs: int, max_tokens: int,
                       expected_path: str = "") -> dict[str, Any]:
    from git_advisor.application.context_pack import estimate_tokens
    from git_advisor.application.explore import explore

    explore(index, query=symbol, max_tokens=max_tokens)  # warm imports
    times: list[float] = []
    tokens: list[int] = []
    hits: list[float] = []
    last: dict[str, Any] = {}
    for _ in range(max(1, runs)):
        started = time.perf_counter()
        last = explore(index, query=symbol, max_tokens=max_tokens)
        times.append((time.perf_counter() - started) * 1000.0)
        payload_tokens = int(last.get("token_budget", {}).get("tokens_est")
                             or estimate_tokens(json.dumps(last, ensure_ascii=False, separators=(",", ":"))))
        tokens.append(payload_tokens)
        targets = [item["path"] for item in last.get("targets", [])]
        if expected_path:
            hits.append(1.0 if any(path == expected_path or path.endswith("/" + expected_path) for path in targets[:5]) else 0.0)
        else:
            hits.append(1.0 if targets else 0.0)
    return {
        "strategy": "git_advisor_explore",
        "runs": max(1, runs),
        "p50_ms": round(statistics.median(times), 2),
        "tokens": int(statistics.median(tokens)),
        "files_touched": 1,
        "hit_at_5": float(statistics.median(hits)) if hits else 0.0,
        "targets": last.get("targets", [])[:5],
        "token_budget": last.get("token_budget"),
        "callers": len(last.get("callers", [])),
        "minimal_tests": [item.get("path") for item in last.get("minimal_tests", [])],
    }


def run_explore_code_nav(config: dict[str, Any]) -> dict[str, Any]:
    repo = Path(config.get("repo") or ".").expanduser()
    if not repo.is_absolute():
        repo = (REPO_ROOT / repo).resolve()
    database = Path(config.get("database") or ".git-advisor.sqlite").expanduser()
    if not database.is_absolute():
        database = (repo / database).resolve()
    if not database.is_file():
        raise ValueError(f"Index database not found for sealed code-nav run: {database}")
    symbol = str(config.get("symbol") or "_scip_guard")
    runs = int(config.get("runs", 5))
    max_tokens = int(config.get("max_tokens", 2400))
    baseline_strategy = str(config.get("baseline_strategy") or "legacy_advise_select")
    candidate_strategy = str(config.get("candidate_strategy") or "git_advisor_explore")
    expected_path = str(config.get("expected_path") or "")
    with closing(sqlite3.connect(database)) as connection:
        from git_advisor.core.index import Index

        index = Index(connection)
        if baseline_strategy == "shell_grep_read":
            baseline = _shell_grep_read(repo, symbol, runs)
        elif baseline_strategy == "legacy_advise_select":
            baseline = _legacy_advise_select(index, symbol, runs)
        else:
            raise ValueError(f"Unknown baseline strategy: {baseline_strategy}")
        if candidate_strategy != "git_advisor_explore":
            raise ValueError(f"Unknown candidate strategy: {candidate_strategy}")
        candidate = _explore_candidate(index, symbol, runs, max_tokens, expected_path)
        base_info = index.find(None)
        indexed_tip = str(base_info["sha"])
    return {
        "baseline": baseline,
        "candidate": candidate,
        "inputs": {
            "repo": str(repo),
            "database": str(database),
            "database_sha256": file_sha256(database),
            "symbol": symbol,
            "indexed_tip": indexed_tip,
        },
    }


def evaluate_gates(deltas: dict[str, Any], gates: dict[str, Any],
                   candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    for key, threshold in gates.items():
        if key == "max_p50_regression_pct":
            actual = float(deltas.get("latency_pct", 0.0))
            passed = actual <= float(threshold)
        elif key == "min_token_reduction_pct":
            actual = float(deltas.get("token_reduction_pct", 0.0))
            passed = actual >= float(threshold)
        elif key in {"min_hit_at_5", "min_hit5", "min_hit_rate"}:
            actual = float(candidate.get("hit_at_5", 0.0))
            passed = actual >= float(threshold)
        elif key == "max_token_delta":
            actual = float(deltas.get("tokens_delta", 0.0))
            passed = actual <= float(threshold)
        elif key == "max_token_ratio":
            parity = check_budget_parity(baseline, candidate, max_token_ratio=float(threshold))
            actual = parity["checks"][0]["ratio"] if parity["checks"] else 1.0
            passed = bool(parity["passed"])
        else:
            actual = None
            passed = False
        checks.append({"gate": key, "threshold": threshold, "actual": actual, "passed": passed})
    return {"verdict": "PASS" if checks and all(item["passed"] for item in checks) else "FAIL",
            "checks": checks}


def _merge_ab_config(base: dict[str, Any], delta: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    merged = dict(base)
    baseline = delta.get("baseline")
    if isinstance(baseline, dict):
        merged["baseline_strategy"] = baseline.get("strategy", baseline.get("name", merged.get("baseline_strategy")))
    elif isinstance(baseline, str):
        merged["baseline_strategy"] = baseline
    override = delta.get("override")
    if isinstance(override, dict):
        merged["candidate_strategy"] = override.get("strategy", override.get("name", merged.get("candidate_strategy")))
        for key, value in override.items():
            if key not in {"strategy", "name"}:
                merged[key] = value
    elif isinstance(override, str):
        merged["candidate_strategy"] = override
    merged["question"] = delta.get("question") or base.get("question") or "sealed comparison"
    gates = delta.get("gates", base.get("gates", {}))
    if not isinstance(gates, dict):
        gates = {}
    return merged, gates


def run_sealed_comparison(base_path: Path | str, delta_path: Path | str, *,
                          sealed_dir: Path | None = None, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    base_config = load_config(base_path)
    delta_config = load_config(delta_path)
    question = str(delta_config.get("question") or base_config.get("question") or "sealed comparison")
    scenario = str(delta_config.get("scenario") or base_config.get("scenario") or "explore_code_nav")
    if scenario != "explore_code_nav":
        raise ValueError(f"Unknown sealed scenario: {scenario}")
    merged, gates = _merge_ab_config(base_config, delta_config)
    result = run_explore_code_nav(merged)
    baseline, candidate = result["baseline"], result["candidate"]
    latency_delta = round(float(candidate["p50_ms"]) - float(baseline["p50_ms"]), 2)
    latency_pct = round(
        ((float(candidate["p50_ms"]) / float(baseline["p50_ms"])) - 1.0) * 100.0
        if float(baseline["p50_ms"]) > 0 else 0.0, 2,
    )
    tokens_delta = int(candidate["tokens"]) - int(baseline["tokens"])
    token_reduction = round(
        (1.0 - float(candidate["tokens"]) / float(baseline["tokens"])) * 100.0
        if float(baseline["tokens"]) > 0 else 0.0, 2,
    )
    hit_delta = round(float(candidate.get("hit_at_5", 0.0)) - float(baseline.get("hit_at_5", 0.0)), 4)
    deltas = {
        "latency_ms": latency_delta,
        "latency_pct": latency_pct,
        "tokens_delta": tokens_delta,
        "token_reduction_pct": token_reduction,
        "hit_at_5_delta": hit_delta,
    }
    gates_report = evaluate_gates(deltas, gates, candidate, baseline)
    git = git_state(repo_root)
    inputs = dict(result["inputs"])
    inputs["config_sha256"] = canonical_sha256({"base": base_config, "delta": delta_config})
    inputs["platform"] = platform.platform()
    record = {
        "schema": SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "scenario": scenario,
        "slug": delta_config.get("slug") or "explore-code-nav",
        "git": git,
        "config": {"base": base_config, "delta": delta_config,
                   "base_sha256": canonical_sha256(base_config),
                   "delta_sha256": canonical_sha256(delta_config)},
        "inputs": inputs,
        "baseline": baseline,
        "candidate": candidate,
        "deltas": deltas,
        "gates": gates_report,
        "verdict": gates_report["verdict"],
    }
    path = write_sealed_record(
        record, slug=str(record["slug"]), short_sha=git["short_sha"], sealed_dir=sealed_dir,
    )
    return {"record": record, "path": str(path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a sealed A/B comparison and write an immutable record.")
    parser.add_argument("--base", type=Path, default=CONFIG_DIR / "explore_code_nav_base.json")
    parser.add_argument("--delta", type=Path, default=CONFIG_DIR / "explore_code_nav_delta.json")
    parser.add_argument("--sealed-dir", type=Path, default=SEALED_DIR)
    args = parser.parse_args(argv)
    result = run_sealed_comparison(args.base, args.delta, sealed_dir=args.sealed_dir)
    record, path = result["record"], result["path"]
    print(json.dumps({"path": path, "verdict": record["verdict"], "deltas": record["deltas"],
                      "gates": record["gates"]}, indent=2, ensure_ascii=False))
    return 0 if record["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
