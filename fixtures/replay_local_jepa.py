"""Compare action-conditioned local edge forecasts on sealed historical and plan cohorts."""

import argparse
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from statistics import mean

import numpy as np
import torch

from fixtures.local_jepa import EPOCHS, SEEDS, Label, Request, observed, request, run_models
from git_advisor.index import Index
from git_advisor.placement import under
from git_advisor.prospective import timestamp, write_record


@dataclass(frozen=True)
class Commit:
    sha: str
    subject: str
    parents: list[str]
    timestamp: int


@dataclass(frozen=True)
class Timeline:
    database: Path
    commits: list[Commit]
    paths: list[str]

    @classmethod
    def open(cls, database: Path) -> "Timeline":
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            settings = json.loads(connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()[0])
            records = [json.loads(row[0]) for row in connection.execute(
                "SELECT commit_record FROM git_advisor_snapshots ORDER BY position")]
        commits = [Commit(row["sha"], row["subject"], row["parents"], row["timestamp"]) for row in records]
        if any(after.parents[:1] != [before.sha] for before, after in zip(commits, commits[1:])):
            raise ValueError(f"The index at {database} is missing a first-parent transition.")
        return cls(database, commits, settings["paths"])

    def connect(self):
        return closing(sqlite3.connect(self.database.resolve().as_uri() + "?mode=ro", uri=True))


@dataclass(frozen=True)
class Case:
    name: str
    timeline: Timeline
    position: int
    intent: str
    anchors: tuple[str, ...]
    base_digest: str | None = None
    captured_at: str | None = None


def load_plans(p2: Path, paired: Path) -> list[Case]:
    fixed = Timeline.open(p2 / "history.sqlite")
    raw_p2 = json.loads((p2 / "outcomes.json").read_text(encoding="utf-8"))
    references = [("p2", fixed, item, p2) for item in raw_p2]
    plan = json.loads((paired / "cohort.json").read_text(encoding="utf-8"))
    for task, info in plan["tasks"].items():
        folder = paired / task
        for candidate in info["intents"]:
            outcome, = json.loads((folder / f"{candidate}-outcome.json").read_text(encoding="utf-8"))
            references.append((f"p3/{task}", Timeline.open(folder / f"{candidate}.sqlite"), outcome, folder))
    cases = []
    for name, timeline, outcome, directory in references:
        data = (directory / outcome["forecast"]).read_bytes()
        if sha256(data).hexdigest() != outcome["forecast_sha256"]:
            raise ValueError("An archived forecast checksum changed.")
        forecast = json.loads(data)
        saved = forecast["request"]
        position = next(i for i, commit in enumerate(timeline.commits) if commit.sha == outcome["revision"])
        captured = timestamp(forecast["captured_at"])
        if (position < 1 or timeline.commits[position - 1].sha != saved["base_sha"]
                or not timestamp(saved["available_at"]) <= captured
                or timeline.commits[position].timestamp <= captured.timestamp() or not saved.get("planned_paths")):
            raise ValueError("A case lacks a pre-implementation path declaration or a matching indexed outcome.")
        cases.append(Case(name + "/" + saved["case_id"], timeline, position, saved["intent"], tuple(saved["planned_paths"]),
                          forecast["base_graph_sha256"], forecast["captured_at"]))
    return cases


def changed_paths(changes: str, scope: list[str]) -> tuple[str, ...]:
    paths = sorted({path for change in json.loads(changes) for path in (change["path"], change.get("previous_path"))
                    if path and (not scope or any(under(path, prefix) for prefix in scope))})
    return tuple(paths[:3])


def fit_prefix(timeline: Timeline, cutoff: int, *, historical_paths: bool) -> tuple[list[Request], list[Label], int]:
    requests, labels = [], []
    declarations = 0
    with timeline.connect() as connection:
        index = Index(connection)
        rows = connection.execute("SELECT position, graph, changes FROM git_advisor_snapshots WHERE position <= ? ORDER BY position", (cutoff,))
        before = index.graph(next(rows))
        for row in rows:
            after = index.graph(row)
            commit = timeline.commits[row["position"]]
            paths = changed_paths(row["changes"], timeline.paths) if historical_paths else ()
            action = request(before, commit.subject, paths)
            requests.append(action)
            labels.append(observed(before, after, action.paths))
            declarations += bool(paths)
            before = after
    return requests, labels, declarations


def case_context(case: Case) -> Request:
    with case.timeline.connect() as connection:
        index = Index(connection)
        before = index.find(case.timeline.commits[case.position - 1].sha)
        if case.base_digest and sha256(before["graph"].encode()).hexdigest() != case.base_digest:
            raise ValueError("An archived plan no longer matches its base graph.")
        return request(index.graph(before), case.intent, case.anchors)


def case_outcome(case: Case, paths: frozenset[str]) -> Label:
    with case.timeline.connect() as connection:
        index = Index(connection)
        before, after = [index.graph(index.find(case.timeline.commits[i].sha)) for i in (case.position - 1, case.position)]
        return observed(before, after, paths)


def compare_scores(values: np.ndarray, vocabulary: tuple[str, ...], outcome: Label) -> dict:
    probability, conditional_size = values[:2]
    distribution = values[2:]
    count = outcome.edits.total()
    score = {"movement_brier": float((probability - bool(count)) ** 2),
             "size_mae": float(abs(probability * conditional_size - count)),
             "conditional_size_mae": float(abs(conditional_size - count)) if count and distribution.any() else None,
             "share_tv": None, "direction_cosine": None, "type_recall_at_3": None, "semantic_recall_at_3": None}
    if not count or not distribution.any():
        return score
    actual = np.array([outcome.edits[kind] / count for kind in vocabulary])
    actual_norm = np.linalg.norm(list(outcome.edits.values())) / count
    top = sorted((i for i, weight in enumerate(distribution) if weight > 0),
                 key=lambda i: (-distribution[i], vocabulary[i]))
    semantic_top = [i for i in top if " CONTAINS " not in vocabulary[i]][:3]
    semantic_actual = {kind for kind in outcome.edits if " CONTAINS " not in kind}
    score.update(share_tv=float((np.abs(distribution - actual).sum() + 1 - actual.sum()) / 2),
                 direction_cosine=float((distribution @ actual) / (np.linalg.norm(distribution) * actual_norm)),
                 type_recall_at_3=len({vocabulary[i] for i in top[:3]} & outcome.edits.keys()) / len(outcome.edits),
                 semantic_recall_at_3=(len({vocabulary[i] for i in semantic_top} & semantic_actual) / len(semantic_actual)
                                       if semantic_actual else None))
    return score


def paired_interval(cases: list[dict]) -> list[float] | None:
    differences = np.array([case["scores"]["local_jepa"]["share_tv"] - case["scores"]["local_supervised"]["share_tv"]
                            if case["local_edges"] else np.nan for case in cases])
    n = len(differences)
    starts = np.random.default_rng(42).integers(0, n, (2000, (n + 4) // 5, 1))
    indices = ((starts + np.arange(5)) % n).reshape(2000, -1)[:, :n]
    draws = differences[indices]
    supported = np.isfinite(draws).any(axis=1)
    return np.quantile(np.nanmean(draws[supported], axis=1), [.025, .975]).tolist() if supported.any() else None


def evaluate(name: str, sources: list[tuple[Timeline, int]], cases: list[Case], output: Path, *, declared: bool) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    cohort = {"schema": "local-jepa-cohort-v1", "arm": name, "seeds": SEEDS, "epochs": EPOCHS,
              "primary": "signed edge-type share total variation on local edge movers",
              "training_anchors": "historical Git paths where available" if declared else "inferred from the parent and subject",
              "sources": [{"database": str(data.database), "cutoff": data.commits[cutoff].sha} for data, cutoff in sources],
              "cases": [{"case": case.name, "database": str(case.timeline.database),
                         "base": case.timeline.commits[case.position - 1].sha, "revision": case.timeline.commits[case.position].sha,
                         "intent": case.intent, "recorded_anchors": case.anchors, "captured_at": case.captured_at} for case in cases]}
    lock = write_record(output / "cohort.json", cohort)
    training, labels, declared_count = [], [], 0
    for timeline, cutoff in sources:
        requests, targets, count = fit_prefix(timeline, cutoff, historical_paths=declared)
        training.extend(requests)
        labels.extend(targets)
        declared_count += count
    contexts = [case_context(case) for case in cases]
    forecasts, features, ranks = run_models(training, labels, contexts)
    formatted = {"schema": "local-jepa-forecast-v1", "cohort_sha256": lock["sha256"], "edge_types": features.edits,
                 "cases": [{"case": case.name, "anchors": ctx.anchors, "scope": sorted(ctx.paths),
                            "models": {method: values[i].tolist() for method, values in forecasts.items()}}
                           for i, (case, ctx) in enumerate(zip(cases, contexts, strict=True))]}
    sealed = write_record(output / "forecasts.json", formatted)
    print(f"{name}: {len(training)} fit, {len(cases)} forecasts sealed", flush=True)

    # The held-out successor graphs are first opened here, using the sealed pre-change scopes.
    stored = json.loads((output / "forecasts.json").read_text(encoding="utf-8"))
    vocabulary = tuple(stored["edge_types"])
    results = []
    for case, prediction in zip(cases, stored["cases"], strict=True):
        outcome = case_outcome(case, frozenset(prediction["scope"]))
        scores = {method: compare_scores(np.asarray(values), vocabulary, outcome)
                  for method, values in prediction["models"].items()}
        results.append({"case": case.name, "local_edges": outcome.edits.total(), "global_edges": outcome.global_edges,
                        "known_local_edges": sum(outcome.edits[kind] for kind in vocabulary),
                        "noncontainment_edges": sum(count for kind, count in outcome.edits.items() if " CONTAINS " not in kind),
                        "exact_edits_by_type": dict(outcome.edits), "scores": scores})
    metrics = {}
    for method, first in results[0]["scores"].items():
        metrics[method] = {}
        for metric in first:
            values = [case["scores"][method][metric] for case in results if case["scores"][method][metric] is not None]
            if values:
                metrics[method][metric] = {"mean": mean(values), "cases": len(values)}
    summary = {"schema": "local-jepa-replay-v1", "arm": name, "cohort_sha256": lock["sha256"],
               "forecasts_sha256": sealed["sha256"], "train_count": len(training), "train_with_historical_paths": declared_count,
               "train_movers": sum(bool(label.edits) for label in labels), "edge_types": len(vocabulary),
               "test_count": len(results), "local_movers": sum(bool(case["local_edges"]) for case in results),
               "noncontainment_movers": sum(bool(case["noncontainment_edges"]) for case in results),
               "scope_coverage": sum(case["local_edges"] for case in results) / max(1, sum(case["global_edges"] for case in results)),
               "vocabulary_coverage": sum(case["known_local_edges"] for case in results) / max(1, sum(case["local_edges"] for case in results)),
               "metrics": metrics, "training_effective_ranks": ranks,
               "jepa_minus_supervised_share_tv_95": paired_interval(results) if not declared else None, "cases": results}
    write_record(output / "report.json", summary)
    return summary


def run(fastapi: Path, p2: Path, paired: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    historical = Timeline.open(fastapi)
    cutoff = (len(historical.commits) - 1) * 2 // 3
    historical_cases = [Case(commit.sha, historical, position, commit.subject, ())
                        for position, commit in enumerate(historical.commits) if position > cutoff]
    plans = load_plans(p2, paired)
    original_sha = json.loads((paired / "summary.json").read_text(encoding="utf-8"))["base_sha"]
    python = plans[0].timeline
    anchor = next(i for i, commit in enumerate(python.commits) if commit.sha == original_sha)
    available = min(timestamp(case.captured_at).timestamp() for case in plans)
    if any(commit.timestamp > available for commit in historical.commits + python.commits[:anchor + 1]):
        raise ValueError("Some training commits were unavailable when the plans were captured.")
    output.mkdir(parents=True, exist_ok=False)
    historical_summary = evaluate("historical", [(historical, cutoff)], historical_cases, output / "historical", declared=False)
    plans_summary = evaluate("declared_plan", [(historical, len(historical.commits) - 1), (python, anchor)], plans,
                             output / "declared-plan", declared=True)
    return {"historical": historical_summary["test_count"], "declared_plan": plans_summary["test_count"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fastapi_index", type=Path)
    parser.add_argument("p2_pilot", type=Path)
    parser.add_argument("paired_pilot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.fastapi_index, args.p2_pilot, args.paired_pilot, args.output), indent=2))
