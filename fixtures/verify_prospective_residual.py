"""Seal and score prospective residual forecasts on paired implementations."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

from fixtures.benchmark_residual_transfer import CUTOFF, PROJECTS, counts, read
from git_advisor.extract import Extractor
from git_advisor.git import Repository, decode
from git_advisor.graph_actions import footprint, parse_operation, parse_operations, project, residual_history, score
from git_advisor.prospective import record_bytes, timestamp, write_record


SCHEMA = "prospective-residual-pairs-v1"
PLANS = Path(__file__).with_name("prospective-residual-plans.json").resolve()
SUITE = Path(__file__).with_name("prospective_residual_acceptance.py").resolve()
POLICIES = ("zero", "local_type", "transferred_type")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def checkouts(folder: Path, donor: Path, base: str, alternatives: list[dict]) -> None:
    pool = folder / "git"
    if not pool.is_dir():
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", "--template=", "--local", "--no-hardlinks", "--no-checkout",
                        str(donor), str(pool)], check=True, timeout=90)
    repo = Repository(pool, allow_lazy_fetch=False)
    for name in ("baseline", *(row["id"] for row in alternatives)):
        checkout = folder / name
        if not checkout.exists():
            repo.run("worktree", "add", "--detach", "--quiet", str(checkout), base)


def validate(folder: Path, task_id: str, name: str, revision: str, suite: Path) -> dict:
    checkout = folder / name
    repo = Repository(checkout, allow_lazy_fetch=False)
    if repo.resolve("HEAD") != revision or repo.run("status", "--porcelain"):
        raise ValueError(f"Validate a clean checkout at the registered revision for {task_id}/{name}.")
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    command = [sys.executable, "-B", "-X", "utf8", str(suite), task_id, str(checkout)]
    if name == "baseline":
        command.append("--baseline")
    result = subprocess.run(command, cwd=checkout, env=env, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=45)
    log = folder / f"{name}-acceptance.log"
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    details = json.loads(result.stdout) if result.returncode == 0 else {"passed": False, "exit_code": result.returncode}
    return details | {"revision": revision, "completed_at": now(), "log": log.name}


def graph_at(repo: Repository, revision: str, scope: str):
    files = {path: entry for path, entry in repo.files(revision, (scope,)).items()
             if entry.kind == "file" and path.endswith(".py")}
    return Extractor(repo).build(files, {path: f"file:{path}" for path in files}).scope(scope)


def graph_hash(graph) -> str:
    return sha256(record_bytes(graph.as_record())).hexdigest()


def historical_controls(training: list[dict], family: str, budget: int, required) -> dict:
    peers = [(row["observed"]["family"], row["observed"]["child"], counts(row["observed"]["extent"]))
             for row in training if row["observed"]["file_count"] <= budget]
    return {"zero": {"residual_median": 0},
            "local_type": residual_history(required, [(child, fields) for peer, child, fields in peers if peer == family]),
            "transferred_type": residual_history(required, [(child, fields) for peer, child, fields in peers if peer != family])}


def estimate(plan: dict, method: str) -> int:
    return plan["projected"]["declared_count"] + plan["forecasts"][method].get("residual_median", 0)


def transfer_comparison(plans: list[dict]) -> dict:
    unsupported = [plan["id"] for plan in plans if plan["forecasts"]["transferred_type"]["status"] != "available"]
    if unsupported:
        return {"status": "insufficient_analogues", "choice": None, "unsupported": unsupported}
    ranked = sorted(plans, key=lambda plan: estimate(plan, "transferred_type"))
    margin = estimate(ranked[1], "transferred_type") - estimate(ranked[0], "transferred_type")
    if margin == 0:
        return {"status": "tied", "choice": None, "margin": margin}
    return {"status": "decisive", "choice": ranked[0]["id"], "margin": margin}


def register(output: Path, repos: Path, history: Path, plans_path: Path, suite: Path) -> None:
    plans, plan_sha = read(plans_path)
    corpus, train_sha = read(history / "training.json")
    request, _ = read(history / "requests.json")
    if request["training_sha256"] != train_sha or timestamp(request["cutoff"]) != CUTOFF:
        raise ValueError("The corpus must match the held-out benchmark's sealed training cutoff.")
    suite_sha = sha256(suite.read_bytes()).hexdigest()
    projects = {}
    graphs = {}
    for task_id, task in plans.items():
        family = task.get("family", task_id)
        base, scope, *_ = PROJECTS[family]
        donor = repos / f"{family}.git"
        folder = output / task_id
        if len(task["alternatives"]) < 2 or len({plan["id"] for plan in task["alternatives"]}) != len(task["alternatives"]):
            raise ValueError(f"Use at least two distinct alternatives for {task_id}.")
        checkouts(folder, donor, base, task["alternatives"])
        baseline = validate(folder, task_id, "baseline", base, suite)
        if not baseline["passed"]:
            raise ValueError(f"The pinned baseline failed. See {folder / baseline['log']}.")
        if family not in graphs:
            graphs[family] = graph_at(Repository(donor, allow_lazy_fetch=False), base, scope)
        before = graphs[family]
        if any(item["kind"] == "syntax_error" for item in before.diagnostics):
            raise ValueError(f"The selected parser must cover the {family} base for this experiment.")
        prepared = []
        for plan in task["alternatives"]:
            projected = project(before, parse_operations(plan["declarations"]), scope)
            if projected["rejected"] or not projected["declared_count"]:
                raise ValueError(f"Resolve the registered declarations before running {task_id}/{plan['id']}: {projected['rejected']}")
            required = footprint(tuple(parse_operation(row["operation"]) for row in projected["facts"]))
            forecasts = historical_controls(corpus["rows"], family, len(plan["paths"]), required)
            prepared.append(plan | {"projected": projected, "forecasts": forecasts})
        choices = {method: min(prepared, key=lambda plan: (estimate(plan, method), len(plan["paths"]), plan["id"]))["id"]
                   for method in POLICIES}
        comparison = transfer_comparison(prepared)
        choices["guarded_transfer"] = comparison["choice"] or choices["zero"]
        projects[task_id] = {"task": task["task"], "family": family, "base": base, "scope": scope,
                             "base_graph_sha256": graph_hash(before), "baseline": baseline, "alternatives": prepared,
                             "choices": choices, "transfer_comparison": comparison}
        print(f"{task_id}: baseline passed; choices {choices}; transfer {comparison['status']}", flush=True)
    if sha256(suite.read_bytes()).hexdigest() != suite_sha or sha256(plans_path.read_bytes()).hexdigest() != plan_sha:
        raise ValueError("The suite and original plans must stay fixed during registration.")
    receipt = write_record(output / "capture.json", {"schema": SCHEMA, "captured_at": now(), "plans_sha256": plan_sha,
                           "suite_sha256": suite_sha, "training_sha256": train_sha, "training_cutoff": CUTOFF.isoformat(),
                           "projects": projects})
    write_record(output / "capture-receipt.json", receipt)


def grade(output: Path, plans_path: Path, suite: Path) -> None:
    capture, digest = read(output / "capture.json")
    receipt, _ = read(output / "capture-receipt.json")
    if (capture["schema"] != SCHEMA or digest != receipt["sha256"]
            or capture["suite_sha256"] != sha256(suite.read_bytes()).hexdigest()
            or capture["plans_sha256"] != sha256(plans_path.read_bytes()).hexdigest()):
        raise ValueError("Use the original capture, task declarations, and acceptance suite.")

    rows, decisions = [], {}
    comparisons = {}
    scored = datetime.now(timezone.utc).timestamp()
    for task_id, task in capture["projects"].items():
        family = task.get("family", task_id)
        folder = output / task_id
        base, scope = task["base"], task["scope"]
        before = graph_at(Repository(folder / "baseline", allow_lazy_fetch=False), base, scope)
        if graph_hash(before) != task["base_graph_sha256"]:
            raise ValueError(f"The pinned graph for {family} differs from the capture.")
        outcomes = {}
        for plan in task["alternatives"]:
            name = plan["id"]
            repo = Repository(folder / name, allow_lazy_fetch=False)
            child = repo.resolve("HEAD")
            commit = repo.commit(child)
            changed = set(decode(repo.run("diff", "--name-only", base, child)).splitlines())
            if (commit.parents != [base] or not timestamp(capture["captured_at"]).timestamp() < commit.timestamp <= scored
                    or changed != set(plan["paths"])):
                raise ValueError(f"{task_id}/{name} must be a direct post-capture successor on the declared paths.")
            runtime = validate(folder, task_id, name, child, suite)
            if runtime["passed"] and any(runtime[key] != task["baseline"][key] for key in ("python", "dependencies")):
                raise ValueError("Validate both alternatives under the recorded baseline runtime.")
            after = graph_at(repo, child, scope)
            if any(item["kind"] == "syntax_error" for item in after.diagnostics):
                raise ValueError(f"An outcome in {task_id}/{name} is outside current parser coverage.")
            operations = tuple(parse_operation(row["operation"]) for row in plan["projected"]["facts"])
            observed = score(before, after, operations)
            predictions = {method: estimate(plan, method) for method in POLICIES}
            row = observed | {"family": family, "task_id": task_id, "id": name, "revision": child, "paths": sorted(changed),
                              "validation": runtime, "projected": plan["projected"]["declared_count"], "total_estimates": predictions,
                              "forecasts": plan["forecasts"]}
            rows.append(row)
            outcomes[name] = row
            (folder / f"{name}.patch").write_bytes(repo.run("diff", "--binary", base, child))
            print(f"{task_id}/{name}: {observed['total']} graph facts, {observed['residual']} residual, passed={runtime['passed']}", flush=True)
        feasible = [row["total"] for row in outcomes.values() if row["validation"]["passed"]]
        decisions[task_id] = {method: {"choice": choice, "passed": outcomes[choice]["validation"]["passed"],
                                      "regret": outcomes[choice]["total"] - min(feasible) if outcomes[choice]["validation"]["passed"] else None}
                             for method, choice in task["choices"].items()}
        if "transfer_comparison" in task:
            comparisons[task_id] = task["transfer_comparison"]
    matched = [row for row in rows if row["validation"]["passed"] and row["projected"] == row["fulfilled"]]
    mae = {method: mean(abs(row["total"] - row["total_estimates"][method]) for row in matched) if matched else None for method in POLICIES}
    report = {"schema": SCHEMA, "capture_sha256": digest, "outcomes": rows, "eligible_for_residual_error": len(matched),
              "total_fact_mae": mae, "decisions": decisions, "transfer_comparisons": comparisons}
    write_record(output / "report.json", report)
    print(json.dumps({"mae": mae, "decisions": decisions}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "grade"))
    parser.add_argument("--output", type=Path, default=Path(".pilot/prospective-residual-pairs"))
    parser.add_argument("--repos", type=Path, default=Path(".pilot/python-only-transfer/repos"))
    parser.add_argument("--history", type=Path, default=Path(".pilot/residual-transfer-2024"))
    parser.add_argument("--plans", type=Path, default=PLANS)
    parser.add_argument("--suite", type=Path, default=SUITE)
    opts = parser.parse_args()
    if opts.phase == "register":
        register(opts.output.resolve(), opts.repos.resolve(), opts.history.resolve(), opts.plans.resolve(), opts.suite.resolve())
    else:
        grade(opts.output.resolve(), opts.plans.resolve(), opts.suite.resolve())
