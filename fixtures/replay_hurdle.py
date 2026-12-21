"""Evaluate the hurdle forecast on the preserved mixed-repository holdout."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import mean, median, quantiles
from time import perf_counter

import numpy as np

from git_advisor.bubble_forecast import leaders
from git_advisor.impact_hurdle import ImpactHurdle, fit_hurdle
from git_advisor.prospective import write_record


def forecasts(root: Path) -> tuple[dict, dict]:
    manifest = json.loads((root / "dataset-manifest.json").read_text(encoding="utf-8"))
    predictions, times = {}, {}
    for repository, data in manifest.items():
        with (np.load(root / "jepa-encoder" / f"{repository}-train.npz", allow_pickle=False) as training,
              closing(sqlite3.connect((root / f"{repository}.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as connection):
            if str(training["cutoff"]) != data["train_through"]:
                raise ValueError(f"Training cutoff differs from the manifest for {repository}.")
            commits = {sha: (position, json.loads(record)) for sha, position, record in connection.execute(
                "SELECT sha, position, commit_record FROM git_advisor_snapshots")}
            revisions = training["revisions"].tolist()
            cutoff = commits[data["train_through"]][0]
            positions = [commits[sha][0] for sha in revisions]
            if positions != sorted(set(positions)) or positions[-1] > cutoff:
                raise ValueError(f"Training revisions are out of order or beyond the cutoff for {repository}.")
            subjects = [commits[sha][1]["subject"] for sha in revisions]
            counts = training["counts"]

        started = perf_counter()
        model = fit_hurdle(subjects, counts)
        fit_seconds = perf_counter() - started
        fit_cases = len(model.totals)
        raw_model = ImpactHurdle(subjects[:fit_cases], counts[:fit_cases])
        historical = ImpactHurdle(subjects, counts).predict("")
        latencies = []
        for entry in data["sample"]:
            revision, parent = entry["revision"], entry["parent"]
            position, request_proxy = commits[revision]
            if position <= cutoff or request_proxy["parents"][:1] != [parent] or revision in predictions:
                raise ValueError(f"Invalid test transition {revision}.")
            intent = request_proxy["subject"]
            started = perf_counter()
            hurdle = model.predict(intent)
            latencies.append((perf_counter() - started) * 1000)
            predictions[revision] = {"hurdle": hurdle, "uncalibrated_hurdle": raw_model.predict(intent),
                                     "historical_hurdle": historical}
        times[repository] = {"fit_ms": fit_seconds * 1000, "predict_p50_ms": median(latencies),
                             "predict_p95_ms": quantiles(latencies, n=20)[-1],
                             "fit_cases": fit_cases, "gate_calibration_cases": model.gate_cases,
                             "interval_calibration_cases": model.interval_cases}
    return predictions, times


def summarize(cases: list[dict]) -> dict:
    def averages(values: list[dict]) -> dict:
        result = {}
        for name in values[0]:
            samples = [row[name] for row in values if row[name] is not None]
            if samples:
                result[name] = {"mean": mean(samples), "cases": len(samples)}
        return result

    return {method: averages([case["scores"][method] for case in cases]) for method in cases[0]["scores"]}


def replay(root: Path) -> dict:
    predictions, timings = forecasts(root)
    # Open the held-out target archive only when all forecasts have been generated.
    archived = [json.loads(line) for line in (root / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(archived) != len(predictions) or {case["revision"] for case in archived} != predictions.keys():
        raise ValueError("The archive differs from the forecast cohort.")
    by_repository = defaultdict(list)
    cases = []
    for case in archived:
        revision = case["revision"]
        actual = case["actual_facts"]
        outside_leads = 0 in case["actual_groups"]
        expected = predictions[revision]
        scores = {"no_change": {"movement_brier": float(bool(actual)), "size_mae": actual}}
        for name, prediction in expected.items():
            group_shares = np.asarray(prediction["group_shares_if_moving"])
            top = leaders(group_shares)[0]
            low, high = prediction["size_interval"]
            scores[name] = {"movement_brier": (prediction["movement_probability"] - bool(actual)) ** 2,
                            "size_mae": abs(prediction["size_point_estimate"] - actual),
                            "interval_coverage": low <= actual <= high, "interval_width": high - low,
                            "mover_interval_coverage": low <= actual <= high if actual else None,
                            "conditional_size_mae": abs(prediction["size_if_moving"] - actual) if actual else None,
                            "leading_group_hit": top in case["actual_groups"] if actual else None,
                            "outside_leading_hit": top == 0 if outside_leads else None,
                            "group_share_error": float(np.abs(group_shares - case["actual_shares"]).sum() / 2) if actual else None}
        for name in ("frequency", "grouped", "text_knn"):
            record = case["methods"][name]
            scores["archived_" + name] = {"conditional_size_mae": abs(record["estimated_facts"] - actual) if actual else None,
                                           "leading_group_hit": record["hit"] if actual else None,
                                           "outside_leading_hit": record["group"] == 0 if outside_leads else None,
                                           "group_share_error": float(np.abs(np.asarray(record["shares"]) - case["actual_shares"]).sum() / 2)
                                           if actual else None}
        result = {"repository": case["repository"], "revision": revision, "actual_facts": actual,
                  "actual_groups": case["actual_groups"], "predictions": expected, "scores": scores}
        cases.append(result)
        by_repository[case["repository"]].append(result)
    return {"schema": "hurdle-replay-v1", "intent": "retrospective_commit_subject", "case_count": len(cases),
            "movers": sum(case["actual_facts"] > 0 for case in cases), "metrics": summarize(cases),
            "by_repository": {name: summarize(rows) for name, rows in by_repository.items()},
            "timings": timings, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="directory with the preserved mixed benchmark and training arrays")
    parser.add_argument("--output", required=True, type=Path, help="new benchmark JSON file")
    args = parser.parse_args()
    report = replay(args.dataset)
    print(json.dumps(write_record(args.output, report) | {"metrics": report["metrics"]}, indent=2))
