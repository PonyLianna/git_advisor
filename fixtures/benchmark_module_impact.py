"""Measure out-of-plan Python module localization on history and fresh plans."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from math import inf
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from fixtures.benchmark_residual_transfer import PROJECTS, read
from fixtures.replay_impact_paths import (SEEDS, TOP_K, example, fit_ranker, forecast, histories, training_batch)
from fixtures.replay_python_transfer import ArchivedHistory, paired_interval
from fixtures.verify_prospective_residual import checkouts, graph_at, graph_hash, validate
from git_advisor.git import Repository, decode
from git_advisor.llm_review import save
from git_advisor.prospective import timestamp


SCHEMA = "undeclared-module-impact-v1"
METHODS = ("reachability", "retrieval", "supervised", "jepa")
NEIGHBORS = 16
MASKED_INTENT = "Python change"


def changed_paths(source, change) -> set[str]:
    if isinstance(source, ArchivedHistory):
        import json

        with source.timeline.connect() as db:
            data, = db.execute("SELECT changes FROM git_advisor_snapshots WHERE sha = ?", (change.revision,)).fetchone()
        return {row["path"] for row in json.loads(data)}
    return {row.path for row in source.repo.changes(source.repo.commit(change.revision), True)}


def load_history(pilot: Path, *, make_example=example, include_test: bool = True) -> tuple[dict, dict, dict, str]:
    sealed, digest = read(pilot / "python-only-transfer" / "replay.json")
    cutoff = int(timestamp(sealed["cutoff"]).timestamp())
    train, test = defaultdict(list), defaultdict(list)
    for family, source in histories(pilot).items():
        before_cutoff, later = source.changes(cutoff)
        splits = ((before_cutoff, "train", train), (later, "test", test))
        for available, name, destination in splits:
            if name == "test" and not include_test:
                continue
            lookup = {row.revision: row for row in available}
            for revision in sealed["selection"][family][f"{name}_revisions"]:
                change = lookup[revision]
                before, after = source.graphs(change)
                files = {node.path for node in before.nodes.values() if node.kind == "file" and node.path.endswith(".py")}
                observed = changed_paths(source, change)
                eligible = files & observed
                if not eligible:
                    continue
                anchor = min(eligible, key=lambda path: sha256(f"{revision}/{path}".encode()).digest())
                item = make_example(revision, MASKED_INTENT, change.base, revision, before, after, (anchor,),
                                    training=name == "train")
                after_files = {node.path for node in after.nodes.values() if node.kind == "file" and node.path.endswith(".py")}
                hidden_changes = frozenset((observed & after_files) - {anchor})
                destination[family].append((item, hidden_changes))
        print(f"{family}: {len(train[family])} earlier examples, {len(test[family])} later queries", flush=True)
    return train, test, sealed, digest


def profile(query) -> np.ndarray:
    return np.log1p([sum(distance == depth for distance in query.distances.values()) for depth in (1, 2, 3)])


def role(query, path: str) -> tuple:
    return min(4, query.distances.get(path, 4)), query.roles.get(path, "other")


class HistoricalRetrieval:
    """Retrieve earlier graph neighborhoods and transfer their target-side roles."""

    def __init__(self, rows: dict):
        self.cases = [(family, example.context, example.affected, profile(example.context))
                      for family, examples in rows.items() for example, _ in examples if example.affected]

    def rank(self, query, family: str, fallback: list[str], *, limit: int | None = TOP_K) -> list[str]:
        current = profile(query)
        neighbors = sorted(self.cases, key=lambda case: (
            not (family == case[0] and query.anchors == case[1].anchors),
            float(np.abs(current - case[3]).sum()),
        ))[:NEIGHBORS]
        direct, frequent, possible = Counter(), Counter(), Counter()
        for other, known, affected, _ in neighbors:
            if other == family and query.anchors == known.anchors:
                direct.update(affected)
            frequent.update(role(known, path) for path in affected if path in known.modules)
            possible.update(role(known, path) for path in known.modules)
        positions = {path: index for index, path in enumerate(fallback)}

        def priority(path: str) -> tuple:
            relation = role(query, path)
            distance = query.distances.get(path, inf)
            degree = degrees[path]
            return (-direct[path], -frequent[relation] / max(1, possible[relation]), distance, -degree,
                    positions.get(path, len(fallback)), path)

        degrees = dict(zip(query.modules, query.relative[:, 1], strict=True))
        return sorted(query.modules, key=priority)[:limit]


def fit(rows: dict) -> tuple[dict, HistoricalRetrieval]:
    examples = [item for family in rows.values() for item, _ in family]
    models = {}
    for mode in ("directed", "directed_jepa"):
        batch = training_batch(examples, mode)
        models[mode] = [fit_ranker(batch, mode, seed) for seed in SEEDS]
    return models, HistoricalRetrieval(rows)


def predict(item, family: str, models, retrieval: HistoricalRetrieval) -> dict:
    result = forecast(item.context, models)
    predictions = result["rankings"]
    return {"id": item.name, "base": item.base, "anchors": item.context.anchors,
            "candidate_count": len(item.context.modules), "candidates": item.context.modules,
            "rankings": {"reachability": predictions["distance"], "supervised": predictions["directed"],
                         "jepa": predictions["directed_jepa"],
                         "retrieval": retrieval.rank(item.context, family, predictions["distance"])}}


def measure(prediction: dict, affected, changed) -> dict:
    affected, changed = set(affected), set(changed)
    candidates = set(prediction["candidates"])
    result = {"id": prediction["id"], "affected": sorted(affected), "other_edited_paths": sorted(changed),
              "coverage": len(affected & candidates) / len(affected) if affected else None}
    result["metrics"] = {}
    for method, ranked in prediction["rankings"].items():
        hits = len(affected.intersection(ranked))
        result["metrics"][method] = {"recall_at_5": hits / len(affected) if affected else None,
                                     "hit_at_5": bool(hits) if affected else None,
                                     "unmatched_at_5": len(ranked) - hits,
                                     "edited_file_recall_at_5": len(changed.intersection(ranked)) / len(changed) if changed else None}
    return result


def compare_recall(rows: dict, focus: str, control: str) -> dict | None:
    blocks = [np.array([row["metrics"][focus]["recall_at_5"] - row["metrics"][control]["recall_at_5"]
                        for row in cases if row["affected"]]) for cases in rows.values()]
    blocks = [values for values in blocks if len(values)]
    if not blocks:
        return None
    return {"delta": mean(float(values.mean()) for values in blocks),
            "paired_95": paired_interval(blocks, np.random.default_rng(129))
            if any(len(values) >= 8 for values in blocks) else None}


def summarize(rows: dict, *, methods=METHODS, focus="jepa", controls=("supervised", "reachability", "retrieval")) -> dict:
    fields = ("recall_at_5", "hit_at_5", "unmatched_at_5", "edited_file_recall_at_5")
    metrics = {}
    for method in methods:
        metrics[method] = {}
        for field in fields:
            groups = {family: [row["metrics"][method][field] for row in cases if row["metrics"][method][field] is not None]
                      for family, cases in rows.items()}
            groups = {family: mean(values) for family, values in groups.items() if values}
            metrics[method][field] = {"mean": mean(groups.values()) if groups else None, "per_family": groups}
    comparisons = {control: compare_recall(rows, focus, control) for control in controls}
    return {"cases": {name: len(cases) for name, cases in rows.items()}, "affected_cases": {
                name: sum(bool(row["affected"]) for row in cases) for name, cases in rows.items()},
            "edited_cases": {name: sum(bool(row["other_edited_paths"]) for row in cases) for name, cases in rows.items()},
            "metrics": metrics, f"{focus}_minus_control": comparisons}


def prospective_queries(pilot: Path, plans: dict, suite: Path, output: Path) -> tuple[dict, dict]:
    registered, queries = {}, {}
    for name, task in plans.items():
        family = task["family"]
        base, scope, *_ = PROJECTS[family]
        donor = pilot / "python-only-transfer" / "repos" / f"{family}.git"
        folder = output / "worktrees" / name
        checkouts(folder, donor, base, [{"id": "implementation"}])
        baseline = validate(folder, name, "baseline", base, suite)
        if not baseline["passed"]:
            raise ValueError(f"Baseline failed for {name}. See {folder / baseline['log']}.")
        before = graph_at(Repository(donor, allow_lazy_fetch=False), base, scope)
        registered[name] = task | {"base": base, "scope": scope, "base_graph_sha256": graph_hash(before), "baseline": baseline}
        queries[name] = example(name, MASKED_INTENT, base, None, before, None, tuple(task["planned_paths"]))
    return registered, queries


def run(pilot: Path, output: Path, plan_path: Path, suite: Path) -> None:
    if (output / "forecasts.json").exists():
        raise ValueError("Choose a new output directory for frozen predictions.")
    torch.set_num_threads(1)
    plans, plan_sha = read(plan_path)
    suite_sha = sha256(suite.read_bytes()).hexdigest()
    prospective, queries = prospective_queries(pilot, plans, suite, output)
    train, test, sealed, history_sha = load_history(pilot)
    predictions = {mode: {} for mode in ("chronological", "held_out_repository")}
    fresh = {}
    training_families = [name for name, rows in train.items() if rows]
    # Reuse the chronological model for families absent from the training histories.
    for excluded in (None, *training_families):
        pool = {name: rows for name, rows in train.items() if name != excluded and rows}
        models, retrieval = fit(pool)
        for family, rows in test.items():
            if excluded is None:
                predictions["chronological"][family] = [predict(item, family, models, retrieval) for item, _ in rows]
            if family == excluded or (excluded is None and not train[family]):
                predictions["held_out_repository"][family] = [predict(item, family, models, retrieval) for item, _ in rows]
        if excluded is not None:
            for key, item in queries.items():
                if prospective[key]["family"] == excluded:
                    fresh[key] = predict(item, excluded, models, retrieval)
        print(f"Predictions prepared for {excluded or 'chronological pool'}", flush=True)
    if fresh.keys() != prospective.keys() or any(group.keys() != test.keys() for group in predictions.values()):
        raise ValueError("Every registered case needs a forecast for its assigned split.")
    forecast_file = output / "forecasts.json"
    save(forecast_file, {"schema": SCHEMA, "captured_at": datetime.now(timezone.utc).isoformat(), "history_sha256": history_sha,
                         "cutoff": sealed["cutoff"], "plans_sha256": plan_sha, "suite_sha256": suite_sha,
                         "training_rows": {family: len(rows) for family, rows in train.items()},
                         "prospective": prospective, "prospective_predictions": fresh, "historical_predictions": predictions})
    digest = sha256(forecast_file.read_bytes()).hexdigest()
    save(output / "forecast-receipt.json", {"sha256": digest})

    results = {}
    for mode, predicted in predictions.items():
        scored = {family: [measure(row, item.affected, changed) for (item, changed), row in zip(test[family], ranked, strict=True)]
                  for family, ranked in predicted.items()}
        results[mode] = summarize(scored) | {"scored": scored}
    save(output / "historical-report.json", {"schema": SCHEMA, "forecast_sha256": digest, "results": results})


def grade(output: Path, plan_path: Path, suite: Path) -> None:
    saved, digest = read(output / "forecasts.json")
    if (saved["schema"] != SCHEMA or digest != read(output / "forecast-receipt.json")[0]["sha256"]
            or saved["plans_sha256"] != sha256(plan_path.read_bytes()).hexdigest()
            or saved["suite_sha256"] != sha256(suite.read_bytes()).hexdigest()):
        raise ValueError("Use the original forecast, task file and acceptance suite.")
    rows, artifacts = defaultdict(list), {}
    for name, task in saved["prospective"].items():
        folder = output / "worktrees" / name
        repo = Repository(folder / "implementation", allow_lazy_fetch=False)
        sha = repo.resolve("HEAD")
        commit = repo.commit(sha)
        if commit.parents != [task["base"]] or commit.timestamp <= timestamp(saved["captured_at"]).timestamp():
            raise ValueError(f"{name} needs a direct successor committed after the forecast.")
        before = graph_at(repo, task["base"], task["scope"])
        if graph_hash(before) != task["base_graph_sha256"]:
            raise ValueError(f"Pinned base graph changed for {name}.")
        after = graph_at(repo, sha, task["scope"])
        acceptance = validate(folder, name, "implementation", sha, suite)
        if acceptance["passed"] and any(acceptance[key] != task["baseline"][key] for key in ("python", "dependencies")):
            raise ValueError(f"Use the same validation runtime as the baseline for {name}.")
        observed = example(name, MASKED_INTENT, task["base"], sha, before, after, tuple(task["planned_paths"]))
        paths = set(decode(repo.run("diff", "--name-only", task["base"], sha)).splitlines())
        extra = paths - set(task["planned_paths"])
        measured = measure(saved["prospective_predictions"][name], observed.affected, extra)
        artifacts[name] = {"revision": sha, "validation": acceptance, "paths": sorted(paths), "metrics": measured}
        if acceptance["passed"]:
            rows[task["family"]].append(measured)
        patch = folder / "implementation.patch"
        with patch.open("xb") as handle:
            handle.write(repo.run("diff", "--binary", task["base"], sha))
        print(f"{name}: accepted={acceptance['passed']}; affected={sorted(observed.affected)}; outside edits={sorted(extra)}", flush=True)
    save(output / "prospective-report.json", {"schema": SCHEMA, "forecast_sha256": digest,
                                              "outcomes": artifacts, "summary": summarize(rows)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "grade"))
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plans", type=Path, default=Path("fixtures/module-impact-plans.json"))
    parser.add_argument("--suite", type=Path, default=Path("fixtures/module_impact_acceptance.py"))
    args = parser.parse_args()
    if args.phase == "freeze":
        run(args.pilot.resolve(), args.output.resolve(), args.plans.resolve(), args.suite.resolve())
    else:
        grade(args.output.resolve(), args.plans.resolve(), args.suite.resolve())
