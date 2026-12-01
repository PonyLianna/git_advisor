"""Freeze, implement, and score structured action forecasts on paired Python changes."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep

import torch

from fixtures import stage05_action_cases as cases
from fixtures.benchmark_residual_transfer import CUTOFF, PROJECTS, counts, read, signed_counts
from fixtures.local_jepa import local_state
from fixtures.residual_jepa import estimate, load_model
from fixtures.verify_prospective_residual import checkouts, graph_at, graph_hash, historical_controls, validate
from git_advisor.git import Repository, decode
from git_advisor.graph_actions import (Operation, footprint, observed_call_cycles, parse_operation, parse_operations,
                                    project, projected_call_cycles, score)
from git_advisor.prospective import write_record
from git_advisor.structure_embedding import coordinates, displacement


STUDY = "stage05-structured-action-pairs-v1"
SUITE = Path(cases.__file__).resolve()
METHODS = ("declared", "local_history", "transfer_history", "supervised", "jepa", "jepa_swapped_action")
NEURAL = ("supervised", "jepa")
TIE_MARGIN = 0.05


def now() -> datetime:
    return datetime.now(timezone.utc)


def projected_operations(plan: dict) -> tuple:
    return tuple(parse_operation(row["operation"]) for row in plan["projected"]["facts"])


def encoded_action(model: dict, graph, plan: dict) -> dict:
    transform = model["transform"]
    needed = footprint(projected_operations(plan))
    state = local_state(graph, frozenset(plan["paths"]))
    return {"state": [state[key] for key in transform["features"]], "file_budget": len(plan["paths"]),
            "signed_footprint": signed_counts(needed)}


def is_dependency(key: tuple) -> bool:
    return key[1] == "edge" and key[2] != "CONTAINS"


def dependency_forecasts(training: list[dict], family: str, budget: int, needed: Counter) -> dict:
    totals = {"local_history": Counter(), "transfer_history": Counter()}
    supports = Counter()
    for item in training:
        row = item["observed"]
        extent = counts(row["extent"])
        if row["file_count"] > budget or not needed <= extent:
            continue
        arm = "local_history" if row["family"] == family else "transfer_history"
        supports[arm] += 1
        totals[arm].update({key: value for key, value in (extent - needed).items() if is_dependency(key)})
    return {arm: {"support": supports[arm], "signed_mean": [
        [*key, total / supports[arm]] for key, total in sorted(tally.items())
    ] if supports[arm] >= 3 else None} for arm, tally in totals.items()}


def forecasts(training: list[dict], model: dict, graph, family: str, plan: dict, other: dict) -> dict:
    conditions = projected_operations(plan)
    needed, budget = footprint(conditions), len(plan["paths"])
    history = historical_controls(training, family, budget, needed)
    neural = estimate(model, graph, plan)
    swapped = estimate(model, graph, plan | {"projected": other["projected"]}, methods=("jepa",))
    same_state = estimate(model, graph, plan | {"projected": {"facts": []}}, methods=("jepa",))
    values = {"declared": 0, "local_history": history["local_type"].get("residual_median"),
              "transfer_history": history["transferred_type"].get("residual_median"),
              **{key: neural.get(key) for key in NEURAL}, "jepa_swapped_action": swapped.get("jepa")}
    return {"residual": values, "history": history, "signed_dependency_history": dependency_forecasts(training, family, budget, needed),
            "neural_status": neural["status"], "swapped_status": swapped["status"], "jepa_zero_footprint_probe": same_state.get("jepa"),
            "encoded_input": encoded_action(model, graph, plan), "projected_cycles": projected_call_cycles(graph, conditions)}


def freeze(pilot: Path, output: Path) -> None:
    torch.set_num_threads(1)
    suite_sha = sha256(SUITE.read_bytes()).hexdigest()
    training, training_sha = read(pilot / "residual-transfer-2024" / "training.json")
    metadata, weights = load_model(pilot / "llm-jepa-model")
    if (metadata["training_sha256"], metadata["cutoff"]) != (training_sha, CUTOFF.isoformat()):
        raise ValueError("Use the sealed training corpus and corresponding checkpoint.")
    output.mkdir(parents=True, exist_ok=False)
    tasks, graphs = {}, {}
    for key, task in cases.TASKS.items():
        family = task["family"]
        base, scope, *_ = PROJECTS[family]
        donor = pilot / "python-only-transfer/repos" / f"{family}.git"
        if family not in graphs:
            graphs[family] = graph_at(Repository(donor, allow_lazy_fetch=False), base, scope)
        before = graphs[family]
        folder = output / key
        alternatives = task["alternatives"]
        if len(alternatives) != 2 or alternatives[0]["id"] == alternatives[1]["id"]:
            raise ValueError(f"Expected two distinct alternatives for {key}.")
        checkouts(folder, donor, base, alternatives)
        baseline = validate(folder, key, "baseline", base, SUITE)
        if not baseline["passed"]:
            raise ValueError(f"Baseline check failed for {key}. See {folder / baseline['log']}.")
        projected = []
        for plan in alternatives:
            projection = project(before, parse_operations(plan["declarations"]), scope)
            if not projection["declared_count"] or projection["rejected"]:
                raise ValueError(f"Resolve the declarations for {key}/{plan['id']}: {projection['rejected']}")
            projected.append(plan | {"projected": projection})
        combined = []
        for plan, other in zip(projected, reversed(projected), strict=True):
            started = perf_counter()
            predicted = forecasts(training["rows"], weights[family], before, family, plan, other)
            combined.append(plan | {"predictions": predicted, "forecast_seconds": perf_counter() - started})
        tasks[key] = {"family": family, "task": task["task"], "base": base, "scope": scope, "baseline": baseline,
                      "base_graph_sha256": graph_hash(before), "alternatives": combined,
                      "same_neural_input": combined[0]["predictions"]["encoded_input"] == combined[1]["predictions"]["encoded_input"]}
        print(f"{key}: baseline passed and two forecasts prepared.", flush=True)
    if suite_sha != sha256(SUITE.read_bytes()).hexdigest():
        raise ValueError("The plan and acceptance file changed during registration.")
    capture = {"schema": STUDY, "frozen_at": now().isoformat(), "methods": METHODS, "tie_margin": TIE_MARGIN,
               "suite_sha256": suite_sha, "checkpoint": metadata, "tasks": tasks}
    write_record(output / "capture-receipt.json", write_record(output / "capture.json", capture))


def registration(output: Path) -> tuple[dict, str]:
    capture, digest = read(output / "capture.json")
    receipt, _ = read(output / "capture-receipt.json")
    if (capture["schema"], digest, capture["suite_sha256"]) != (STUDY, receipt["sha256"], sha256(SUITE.read_bytes()).hexdigest()):
        raise ValueError("Use the frozen capture and original evaluation suite.")
    return capture, digest


def implement(output: Path) -> None:
    capture, _ = registration(output)
    frozen = int(datetime.fromisoformat(capture["frozen_at"]).timestamp())
    sleep(max(0, frozen + 1 - now().timestamp()))
    for key, task in capture["tasks"].items():
        for plan in task["alternatives"]:
            checkout = output / key / plan["id"]
            repo = Repository(checkout, allow_lazy_fetch=False)
            head, dirty = repo.resolve("HEAD"), repo.run("status", "--porcelain")
            subject = f"Implement registered plan {key}/{plan['id']}"
            if not dirty and head != task["base"]:
                recorded = repo.commit(head)
                if recorded.parents == [task["base"]] and recorded.subject == subject and recorded.timestamp > frozen:
                    continue
            if head != task["base"] or dirty:
                raise ValueError(f"Start {key}/{plan['id']} from its clean registered base.")
            cases.apply_patch(key, plan["id"], checkout)
            repo.env.update(GIT_AUTHOR_NAME="Stage 05 benchmark", GIT_AUTHOR_EMAIL="stage05@example.invalid",
                            GIT_COMMITTER_NAME="Stage 05 benchmark", GIT_COMMITTER_EMAIL="stage05@example.invalid")
            repo.run("add", "--all")
            repo.run("-c", "commit.gpgsign=false", "commit", "--quiet", "-m", subject)
            print(f"{key}/{plan['id']}: committed.", flush=True)


def signed_residual_edges(before, after, matched: list[dict]) -> list[dict]:
    realized = Counter(parse_operation(row) for row in matched if "relation" in row)
    edges = []
    for fact, sign in sorted(displacement(coordinates(before), coordinates(after)).items()):
        if fact[0] != "edge":
            continue
        operation = Operation.fact("add" if sign > 0 else "remove", after if sign > 0 else before, fact[1:])
        if realized[operation]:
            realized[operation] -= 1
        elif operation.relation != "CONTAINS":
            edges.append(asdict(operation))
    return edges


def compare_pair(candidates: list[dict], method: str) -> dict:
    viable = [item for item in candidates if item["accepted"]]
    values = [item["predicted_total"][method] for item in candidates]
    difference = None if None in values else values[1] - values[0]
    actual = candidates[1]["total"] - candidates[0]["total"] if len(viable) == 2 else None
    if difference is None or abs(difference) <= TIE_MARGIN:
        return {"status": "unsupported" if difference is None else "tied", "choice": None,
                "predicted_b_minus_a": difference, "observed_b_minus_a": actual}
    winner = candidates[0 if difference > 0 else 1]
    regret = winner["total"] - min(item["total"] for item in viable) if winner["accepted"] else None
    return {"status": "chosen", "choice": winner["id"], "accepted": winner["accepted"], "regret": regret,
            "predicted_b_minus_a": difference, "observed_b_minus_a": actual}


def summarize(rows: list[dict], decisions: dict) -> dict:
    comparable = [row for row in rows if row["accepted"] and row["declared"] == row["fulfilled"]]
    methods = {}
    for method in METHODS:
        supported = [row for row in comparable if row["predicted_total"][method] is not None]
        choices = [task[method] for task in decisions.values()]
        decisive = [choice for choice in choices if choice["status"] == "chosen"]
        regrets = [choice["regret"] for choice in decisive if choice["regret"] is not None]
        strict = [choice for choice in choices if choice["observed_b_minus_a"] not in (None, 0)]
        methods[method] = {"supported": len(supported), "forecast_cases": len(comparable),
                           "supported_mae": mean(abs(row["predicted_total"][method] - row["total"]) for row in supported) if supported else None,
                           "mae_with_zero_residual_fallback": mean(abs(
                               (row["declared"] if row["predicted_total"][method] is None else row["predicted_total"][method]) - row["total"]
                           ) for row in comparable) if comparable else None,
                           "decisive_choices": len(decisive), "accepted_choices": sum(x["accepted"] for x in decisive),
                           "strict_pairs": len(strict), "strict_pairs_correct": sum(x.get("regret") == 0 for x in strict),
                           "mean_regret_when_viable_and_decisive": mean(regrets) if regrets else None}
    return methods


def summarize_signed(rows: list[dict]) -> dict:
    comparable = [row for row in rows if row["accepted"] and row["declared"] == row["fulfilled"]]
    results = {}
    for method in ("declared", "local_history", "transfer_history"):
        errors = []
        supported = 0
        for row in comparable:
            observed = Counter((operation["change"], "edge", operation["relation"])
                               for operation in row["signed_residual_dependencies"])
            record = {"signed_mean": []} if method == "declared" else row["signed_dependency_history"][method]
            expected = counts(record["signed_mean"] or [])
            supported += record["signed_mean"] is not None
            errors.append(sum(abs(observed[key] - expected[key]) for key in observed.keys() | expected.keys()))
        results[method] = {"supported": supported, "forecast_cases": len(comparable),
                           "mean_signed_count_l1_with_zero_fallback": mean(errors) if errors else None}
    return results


def grade(output: Path) -> None:
    capture, digest = registration(output)
    frozen = datetime.fromisoformat(capture["frozen_at"]).timestamp()
    rows, decisions, diagnostics = [], {}, {}
    for key, task in capture["tasks"].items():
        folder, base, scope = output / key, task["base"], task["scope"]
        before = graph_at(Repository(folder / "baseline", allow_lazy_fetch=False), base, scope)
        if graph_hash(before) != task["base_graph_sha256"]:
            raise ValueError(f"Base graph changed for {key}.")
        outcomes = []
        for plan in task["alternatives"]:
            identity = plan["id"]
            repo = Repository(folder / identity, allow_lazy_fetch=False)
            revision = repo.resolve("HEAD")
            commit = repo.commit(revision)
            files = set(decode(repo.run("diff", "--name-only", base, revision)).splitlines())
            if commit.parents != [base] or not frozen < commit.timestamp <= now().timestamp() or not files:
                raise ValueError(f"Expected a direct post-registration Git outcome for {key}/{identity}.")
            run = validate(folder, key, identity, revision, SUITE)
            if run["passed"] and any(run.get(item) != task["baseline"].get(item) for item in ("python", "dependencies")):
                raise ValueError(f"Validation runtime changed for {key}/{identity}.")
            after = graph_at(repo, revision, scope)
            observed = score(before, after, projected_operations(plan))
            syntax = [row for row in after.diagnostics if row["kind"] == "syntax_error"]
            cycles = observed_call_cycles(before, after)
            outside = sorted(files - set(plan["paths"]))
            residual = signed_residual_edges(before, after, observed["matched_operations"])
            declared = plan["projected"]["declared_count"]
            estimates = {method: None if value is None else declared + value
                         for method, value in plan["predictions"]["residual"].items()}
            row = observed | {"task": key, "id": identity, "revision": revision, "declared": declared, "validation": run,
                              "accepted": run["passed"] and not (syntax or cycles or outside), "new_cycles": cycles,
                              "syntax_errors": syntax, "outside_planned_paths": outside, "files": sorted(files),
                              "signed_residual_dependencies": residual, "predicted_total": estimates,
                              "signed_dependency_history": plan["predictions"]["signed_dependency_history"]}
            patch = repo.run("diff", "--binary", base, revision)
            (folder / f"{identity}.patch").write_bytes(patch)
            row["patch_sha256"] = sha256(patch).hexdigest()
            outcomes.append(row)
            print(f"{key}/{identity}: {row['total']} facts, {len(residual)} residual dependencies, accepted={row['accepted']}.", flush=True)
        diagnostics[key] = {"same_neural_input": task["same_neural_input"],
                            "actual_residual_gap": outcomes[1]["residual"] - outcomes[0]["residual"],
                            "actual_dependency_gap": len(outcomes[1]["signed_residual_dependencies"]) -
                            len(outcomes[0]["signed_residual_dependencies"])}
        decisions[key] = {method: compare_pair(outcomes, method) for method in METHODS}
        rows.extend(outcomes)
    metrics = summarize(rows, decisions)
    write_record(output / "report.json", {"schema": STUDY, "capture_sha256": digest, "summary": metrics,
                                          "signed_dependency_scores": summarize_signed(rows), "decisions": decisions,
                                          "action_diagnostics": diagnostics, "outcomes": rows})
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "implement", "grade"))
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.phase == "freeze":
        freeze(args.pilot.resolve(), output)
    elif args.phase == "implement":
        implement(output)
    else:
        grade(output)
