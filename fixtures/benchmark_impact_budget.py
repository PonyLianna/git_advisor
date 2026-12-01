"""Measure review budgets against the frozen module impact benchmark."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from git_advisor.llm_review import read, save


def score(cases: list[tuple[dict, dict]], method: str, budget: int) -> dict:
    recalls, hits, unmatched = [], [], []
    for prediction, outcome in cases:
        prefix = prediction["rankings"][method][:budget]
        affected = set(outcome["affected"])
        found = len(affected.intersection(prefix))
        unmatched.append(len(prefix) - found)
        if affected:
            recalls.append(found / len(affected))
            hits.append(bool(found))
    return {"recall": mean(recalls) if recalls else None, "hit_rate": mean(hits) if hits else None,
            "unmatched_per_query": mean(unmatched)}


def run(study: Path, output: Path) -> None:
    source = (study / "forecasts.json").read_bytes()
    digest = sha256(source).hexdigest()
    historical = read(study / "historical-report.json")
    fresh = read(study / "prospective-report.json")
    if any(value != digest for value in (read(study / "forecast-receipt.json")["sha256"],
                                         historical["forecast_sha256"], fresh["forecast_sha256"])):
        raise ValueError("The label reports and receipt must reference the same frozen forecasts.")

    forecasts = json.loads(source)
    predictions = forecasts["historical_predictions"]["held_out_repository"]
    outcomes = historical["results"]["held_out_repository"]["scored"]
    if predictions.keys() != outcomes.keys() or forecasts["prospective_predictions"].keys() != fresh["outcomes"].keys():
        raise ValueError("Every forecast must have corresponding outcomes.")
    paired = {repo: list(zip(rows, outcomes[repo], strict=True)) for repo, rows in predictions.items()}
    if any(pred["id"] != outcome["id"] for cases in paired.values() for pred, outcome in cases):
        raise ValueError("Historical cases do not align by ID.")

    methods = historical["results"]["held_out_repository"]["metrics"]
    first_ranks = {}
    for name, outcome in fresh["outcomes"].items():
        affected = set(outcome["metrics"]["affected"])
        if not outcome["validation"]["passed"] or not affected:
            continue
        rankings = forecasts["prospective_predictions"][name]["rankings"]
        first_ranks[name] = {
            method: next((i for i, path in enumerate(rankings[method], 1) if path in affected), None)
            for method in methods
        }
    by_budget = {}
    for budget in range(1, 6):
        by_budget[budget] = {}
        for method in methods:
            per_repository = {repo: score(cases, method, budget) for repo, cases in paired.items() if cases}
            averages = {}
            for key in ("recall", "hit_rate", "unmatched_per_query"):
                values = [row[key] for row in per_repository.values() if row[key] is not None]
                averages[key] = mean(values) if values else None
            ranks = [case[method] for case in first_ranks.values()]
            by_budget[budget][method] = averages | {
                "per_repository": per_repository,
                "fresh_cases_with_hit": sum(rank is not None and rank <= budget for rank in ranks),
            }
    save(output, {"schema": "module-impact-review-budget-v1", "forecast_sha256": digest,
                  "historical_split": "held_out_repository",
                  "historical_queries": {repo: len(cases) for repo, cases in paired.items()},
                  "historical_movers": {repo: sum(bool(outcome["affected"]) for _, outcome in cases)
                                        for repo, cases in paired.items()},
                  "fresh_first_hit_rank": first_ranks, "by_budget": by_budget})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="directory containing the frozen forecasts and label reports")
    parser.add_argument("--output", type=Path, required=True, help="new budget report file")
    args = parser.parse_args()
    run(args.study, args.output)
