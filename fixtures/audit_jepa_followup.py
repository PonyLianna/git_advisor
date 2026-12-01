"""Diagnose temporal direction and graph candidate coverage on frozen studies."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from fixtures.benchmark_impact_budget import score
from fixtures.replay_temporal import lock_cohort
from fixtures.temporal_models import motif_space
from git_advisor.llm_review import read, save


def file_digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def direction_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    movers = np.any(actual != 0, axis=1)
    overlap = np.einsum("ij,ij->i", actual, predicted)
    predicted_square = np.einsum("ij,ij->i", predicted, predicted)
    factor = np.divide(overlap, predicted_square, out=np.zeros_like(overlap), where=predicted_square > 0)
    movement_oracle = predicted * movers[:, None]
    shrunk_oracle = predicted * np.clip(factor, 0, 1)[:, None]

    def rmse(estimate: np.ndarray) -> float:
        return float(np.linalg.norm(estimate - actual) / np.sqrt(actual.size))

    squared_error = np.square(predicted - actual).sum()
    return {"cases": len(actual), "movers": int(movers.sum()), "positive_direction": int((overlap[movers] > 0).sum()),
            "rmse": {"persistence": rmse(np.zeros_like(actual)), "ordered_jepa_seed_ensemble": rmse(predicted),
                     "oracle_movement_gate": rmse(movement_oracle), "oracle_per_case_shrinkage": rmse(shrunk_oracle)},
            "stationary_squared_error_fraction": float(predicted_square[~movers].sum() / squared_error) if squared_error else None}


def temporal(pilot: Path) -> dict:
    study = pilot / "temporal-p4-residual"
    report = read(study / "report.json")
    cohort = read(study / "cohort.json")
    predictions = study / "predictions.npz"
    cohort_hash, forecast_hash = file_digest(study / "cohort.json"), file_digest(predictions)
    if cohort_hash != report["cohort_sha256"] or forecast_hash != report["predictions_sha256"]:
        raise ValueError("Temporal artifacts differ from their recorded hashes.")
    timelines = lock_cohort(pilot / "mixed-1000")
    if not cohort["residual_target"] or cohort["horizons"][0] != 1 or cohort["tests"].keys() != timelines.keys():
        raise ValueError("Use the original one-step residual cohort.")
    actual, forecasts, by_repo = defaultdict(list), defaultdict(list), defaultdict(dict)
    with np.load(predictions, allow_pickle=False) as frozen:
        for repository, timeline in timelines.items():
            pinned = cohort["tests"][repository]
            check = [(base, timeline.commits[base].sha, timeline.commits[base + 1].sha) for base in timeline.bases]
            if check != [(row["base_position"], row["base_sha"], row["request_sha"]) for row in pinned]:
                raise ValueError(f"The temporal test origins changed for {repository}.")
            base = np.asarray(timeline.bases)
            movement = motif_space(timeline.vectors(base + 1)) - motif_space(timeline.vectors(base))
            for regime in ("within", "transfer"):
                key = f"{regime}/{repository}"
                if not cohort["folds"][key]["enabled"]:
                    continue
                models = [frozen[f"{key}/without_text/jepa_ordered_{seed}"][:, 0, :] for seed in cohort["seeds"]]
                predicted = np.mean(models, axis=0)
                by_repo[regime][repository] = direction_metrics(movement, predicted)
                actual[regime].append(movement)
                forecasts[regime].append(predicted)
    return {"target": "one-step signed-log motif displacement without action text", "cohort_sha256": cohort_hash,
            "prediction_sha256": forecast_hash, "by_repository": dict(by_repo),
            "pooled": {name: direction_metrics(np.concatenate(rows), np.concatenate(forecasts[name]))
                       for name, rows in actual.items()}}


def reciprocal_rank_fusion(*rankings: list[str]) -> list[str]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, path in enumerate(ranking, 1):
            scores[path] += 1 / (60 + rank)
    return sorted(scores, key=lambda path: (-scores[path], path))


def graph_candidates(pilot: Path) -> dict:
    study = pilot / "module-impact-jepa-2026-11-30"
    digest = file_digest(study / "forecasts.json")
    forecast, labels = (read(study / name) for name in ("forecasts.json", "historical-report.json"))
    if digest != labels["forecast_sha256"] or digest != read(study / "forecast-receipt.json")["sha256"]:
        raise ValueError("The recorded module-impact forecasts changed.")
    forecasts = forecast["historical_predictions"]["held_out_repository"]
    observed = labels["results"]["held_out_repository"]["scored"]
    if forecasts.keys() != observed.keys():
        raise ValueError("Module-impact repository sets differ.")
    by_repo = {}
    for repository, candidates in forecasts.items():
        rows, pool_recall, top5_oracle, base_coverage = [], [], [], []
        for pred, outcome in zip(candidates, observed[repository], strict=True):
            if pred["id"] != outcome["id"]:
                raise ValueError(f"Mismatched candidate and outcome in {repository}.")
            ranking = pred["rankings"]
            union = reciprocal_rank_fusion(ranking["retrieval"], ranking["reachability"])
            rows.append((pred | {"rankings": ranking | {"fusion": union}}, outcome))
            if affected := set(outcome["affected"]):
                found = len(affected.intersection(union))
                pool_recall.append(found / len(affected))
                top5_oracle.append(min(5, found) / len(affected))
                base_coverage.append(len(affected.intersection(pred["candidates"])) / len(affected))
        by_repo[repository] = {"queries": len(rows), "movers": len(pool_recall),
                               "at_5": {method: score(rows, method, 5) for method in ("retrieval", "reachability", "fusion")},
                               "union_pool_recall": mean(pool_recall) if pool_recall else None,
                               "oracle_top5_recall_in_union": mean(top5_oracle) if top5_oracle else None,
                               "coverage_in_base_candidates": mean(base_coverage) if base_coverage else None}
    macro = {}
    for method in ("retrieval", "reachability", "fusion"):
        macro[method] = {}
        for metric in ("recall", "hit_rate", "unmatched_per_query"):
            values = [row["at_5"][method][metric] for row in by_repo.values()]
            available = [value for value in values if value is not None]
            macro[method][metric] = mean(available) if available else None
    for field in ("union_pool_recall", "oracle_top5_recall_in_union", "coverage_in_base_candidates"):
        macro[field] = mean(row[field] for row in by_repo.values() if row[field] is not None)
    return {"forecasts_sha256": digest, "by_repository": by_repo, "macro": macro}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, {"schema": "jepa-followup-diagnostics-v1", "temporal": temporal(args.pilot),
                       "graph_candidates": graph_candidates(args.pilot)})
    print(f"Saved frozen-study diagnostics to {args.output}.", flush=True)


if __name__ == "__main__":
    main()
