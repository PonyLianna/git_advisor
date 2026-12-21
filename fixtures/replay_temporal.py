"""Compare chronological, parent-only, and shuffled-history forecasts on a locked cohort."""

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import torch

from fixtures.temporal_models import (Coordinates, EPOCHS, HORIZONS, LOOKBACK, SEEDS, Whitening, baselines,
                                      motif_space, train_jepa)
from git_advisor.jepa import TEXT_DIMENSIONS, hashed
from git_advisor.project_space import words
from git_advisor.prospective import write_record


FAMILY = {"cataclysm-bn": "cataclysm", "cataclysm-dda": "cataclysm"}
MODES = ("parent", "ordered", "shuffled")
MIN_TRAINING = 24


@dataclass(frozen=True)
class Commit:
    sha: str
    timestamp: int
    scoped: bool


@dataclass(frozen=True)
class Timeline:
    path: Path
    commits: list[Commit]
    cutoff: int
    bases: list[int]

    def connect(self):
        return closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True))

    def contexts(self, bases: list[int]) -> np.ndarray:
        locations = np.asarray(bases)[:, None] + np.arange(-LOOKBACK, 1)
        return self.vectors(locations)

    def targets(self, bases: list[int]) -> np.ndarray:
        return self.vectors(np.asarray(bases)[:, None] + HORIZONS)

    def vectors(self, locations: np.ndarray) -> np.ndarray:
        positions, inverse = np.unique(locations, return_inverse=True)
        with self.connect() as connection:
            values = [json.loads(connection.execute("SELECT vector FROM git_advisor_snapshots WHERE position = ?",
                                                    (int(position),)).fetchone()[0]) for position in positions]
        return np.asarray(values)[inverse].reshape((*locations.shape, len(values[0])))

    def actions(self, bases: list[int]) -> np.ndarray:
        with self.connect() as connection:
            records = [connection.execute("SELECT commit_record FROM git_advisor_snapshots WHERE position = ?",
                                          (base + 1,)).fetchone()[0] for base in bases]
        return np.stack([hashed(set(words(json.loads(record)["subject"])), TEXT_DIMENSIONS) for record in records])


def lock_cohort(dataset: Path) -> dict[str, Timeline]:
    manifest = json.loads((dataset / "dataset-manifest.json").read_text(encoding="utf-8"))
    timelines = {}
    for repository, profile in manifest.items():
        path = dataset / f"{repository}.sqlite"
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            commits = [Commit(sha, time, bool(scoped)) for sha, time, scoped in connection.execute(
                "SELECT sha, json_extract(commit_record, '$.timestamp'), changes <> '[]' "
                "FROM git_advisor_snapshots ORDER BY position")]
        cutoff = profile["training_transitions"]
        if (commits[0].sha != profile["first"] or commits[-1].sha != profile["tip"]
                or commits[cutoff].sha != profile["train_through"]):
            raise ValueError(f"The benchmark index changed for {repository}.")
        prior_sample = {case["revision"] for case in profile["sample"]}
        # Holdout membership depends on Git scope and position, never on extracted movement.
        bases = [position - 1 for position, commit in enumerate(commits)
                 if position > cutoff and commit.scoped and commit.sha not in prior_sample
                 and position - 1 + max(HORIZONS) < len(commits)]
        if not bases:
            raise ValueError(f"The reserved cohort is empty for {repository}.")
        timelines[repository] = Timeline(path, commits, cutoff, bases)
    return timelines


def fresh_training(timeline: Timeline, cutoff: int) -> list[int]:
    return [base for base in range(LOOKBACK, cutoff - max(HORIZONS) + 1) if timeline.commits[base + 1].scoped]


def available_prefix(timeline: Timeline, timestamp: int) -> int:
    boundary = next((i for i, commit in enumerate(timeline.commits[:timeline.cutoff + 1])
                     if commit.timestamp > timestamp), timeline.cutoff + 1)
    return boundary - 1


def folds(timelines: dict[str, Timeline]) -> dict:
    output = {}
    for repository, target in timelines.items():
        dates = [target.commits[base].timestamp for base in target.bases]
        available = min(dates)
        for regime in ("within", "transfer"):
            sources = {}
            for name, training in timelines.items():
                if regime == "within":
                    if repository != name:
                        continue
                    cutoff = training.cutoff
                else:
                    if FAMILY.get(name, name) == FAMILY.get(repository, repository):
                        continue
                    # Use only a contiguous prefix available by the earliest target base date.
                    cutoff = available_prefix(training, available)
                bases = fresh_training(training, cutoff)
                if bases:
                    sources[name] = {"cutoff_position": cutoff, "cutoff_sha": training.commits[cutoff].sha,
                                     "cutoff_timestamp": training.commits[cutoff].timestamp, "bases": bases}
            count = sum(len(source["bases"]) for source in sources.values())
            output[f"{regime}/{repository}"] = {"sources": sources, "train_count": count,
                                                "test_count": len(target.bases), "earliest_test_base": available,
                                                "enabled": count >= MIN_TRAINING}
    return output


@dataclass(frozen=True)
class Corpus:
    context: np.ndarray
    future: np.ndarray
    actions: np.ndarray


def training_corpus(timelines: dict[str, Timeline], sources: dict) -> Corpus:
    contexts, targets, actions = [], [], []
    for repository, source in sources.items():
        data = timelines[repository]
        bases = source["bases"]
        if max(bases) + max(HORIZONS) > source["cutoff_position"]:
            raise ValueError("A training target crosses the fold cutoff.")
        contexts.append(data.contexts(bases))
        targets.append(data.targets(bases))
        actions.append(data.actions(bases))
    return Corpus(np.concatenate(contexts), np.concatenate(targets), np.concatenate(actions))


def forecasts(train: Corpus, context: np.ndarray, actions: np.ndarray, *, regularized: bool = False,
              residual_target: bool = False) -> tuple[dict, dict, Coordinates]:
    dimension = train.context.shape[-1]
    transform = Coordinates.fit(np.concatenate((train.context.reshape(-1, dimension), train.future.reshape(-1, dimension))))
    x, y, query = transform.encode(train.context), transform.encode(train.future), transform.encode(context)
    output = baselines(x, y, train.actions, query, actions)
    learned = {}
    whitening = Whitening.fit(np.concatenate((x.reshape(-1, dimension), y.reshape(-1, dimension)))) if regularized else None
    for mode in MODES:
        for seed in SEEDS:
            name = f"jepa_{mode}_{seed}"
            model = train_jepa(x, y, train.actions, mode, seed, whitening, residual_target=residual_target)
            output[name], latent, parent = model.forecast(query, actions)
            learned[name] = (model, latent, parent)
    return {name: delta * transform.scale for name, delta in output.items()}, learned, transform


def errors(values: dict, delta: np.ndarray) -> dict:
    losses = {model: np.mean(np.square(predicted - delta), axis=-1) for model, predicted in values.items()}
    for mode in MODES:
        # Aggregate seeds inside a case. They share the same observed target.
        losses["jepa_" + mode] = np.mean([losses[f"jepa_{mode}_{seed}"] for seed in SEEDS], axis=0)
    return losses


def metrics(losses: dict, movers: np.ndarray) -> dict:
    models = [name for name in losses if not name.startswith("jepa_") or name.split("_")[-1] in MODES]
    result = {}
    for horizon, offset in zip(HORIZONS, range(len(HORIZONS)), strict=True):
        active = movers[:, offset]
        score = {}
        for model in models:
            error = losses[model][:, offset]
            score[model] = {"rmse": float(np.sqrt(error.mean())),
                            "mover_rmse": float(np.sqrt(error[active].mean())) if active.any() else None,
                            "stationary_rmse": float(np.sqrt(error[~active].mean())) if (~active).any() else None}
        result[str(horizon)] = {"cases": len(active), "movers": int(active.sum()), "scores": score}
    return result


def paired_intervals(per_repository: list[dict]) -> dict:
    comparisons = [("jepa_ordered", "persistence"), ("jepa_ordered", "jepa_parent"),
                   ("jepa_ordered", "jepa_shuffled"), ("ridge_ordered", "ridge_parent")]
    rng = np.random.default_rng(412)
    samples = []
    for losses in per_repository:
        cases = len(losses["persistence"])
        starts = rng.integers(0, cases, (2000, (cases + 4) // 5, 1))
        samples.append(((starts + np.arange(5)) % cases).reshape(2000, -1)[:, :cases])
    result = {}
    for candidate, control in comparisons:
        differences = [losses[candidate] - losses[control] for losses in per_repository]
        bootstrap = np.concatenate([delta[selection] for delta, selection in zip(differences, samples, strict=True)], axis=1)
        interval = np.quantile(bootstrap.mean(axis=1), [.025, .975], axis=0).T
        mean = np.concatenate(differences).mean(axis=0)
        result[f"{candidate}_minus_{control}"] = {str(h): {"mean_mse_difference": float(mean[i]),
                                                           "paired_interval_95": interval[i].tolist()}
                                                     for i, h in enumerate(HORIZONS)}
    return result


def run(dataset: Path, output: Path, *, regularized: bool = False, residual_target: bool = False) -> dict:
    torch.set_num_threads(1)
    timelines = lock_cohort(dataset)
    schedule = folds(timelines)
    output.mkdir(parents=True, exist_ok=False)
    tests = {name: [{"base_position": base, "base_sha": data.commits[base].sha,
                     "request_sha": data.commits[base + 1].sha} for base in data.bases]
             for name, data in timelines.items()}
    locked = write_record(output / "cohort.json", {"schema": "temporal-cohort-v1", "lookback": LOOKBACK,
                                                   "horizons": HORIZONS, "seeds": SEEDS, "epochs": EPOCHS,
                                                   "regularized_jepa": regularized, "residual_target": residual_target,
                                                   "folds": schedule, "tests": tests,
                                                   "primary": "one-step signed-log motif RMSE without action text"})
    work, pending, cached_contexts = {}, {}, {}
    for name, fold in schedule.items():
        if not fold["enabled"]:
            continue
        repository = name.partition("/")[2]
        data = timelines[repository]
        if repository not in cached_contexts:
            cached_contexts[repository] = (data.contexts(data.bases), data.actions(data.bases))
        context, retrospective_actions = cached_contexts[repository]
        train = training_corpus(timelines, fold["sources"])
        for mode in ("without_text", "with_subject"):
            if mode == "without_text":
                fitted = Corpus(train.context, train.future, np.empty((len(train.context), 0)))
                actions = np.empty((len(context), 0))
            else:
                fitted, actions = train, retrospective_actions
            key = f"{name}/{mode}"
            started = perf_counter()
            predicted, learned, coordinates = forecasts(fitted, context, actions, regularized=regularized,
                                                      residual_target=residual_target)
            elapsed = perf_counter() - started
            work.update({f"{key}/{model}": value for model, value in predicted.items()})
            pending[key] = {"learned": learned, "coordinates": coordinates, "seconds": elapsed, "models": list(predicted)}
            print(f"{key}: {len(fitted.context)} fit, {len(context)} sealed forecasts ({elapsed:.2f}s)", flush=True)

    destination = output / "predictions.npz"
    np.savez_compressed(destination, **work)
    prediction_sha = sha256(destination.read_bytes()).hexdigest()
    # No held-out successor vectors are opened before the prediction artifact is committed to disk.
    observed = {name: data.targets(data.bases) for name, data in timelines.items()}
    results, pooled = {}, defaultdict(list)
    with np.load(destination, allow_pickle=False) as sealed:
        for key, job in pending.items():
            regime, repository, mode = key.split("/")
            actual = observed[repository]
            parent = cached_contexts[repository][0][:, -1:, :]
            delta = motif_space(actual) - motif_space(parent)
            movers = (actual != parent).any(axis=-1)
            loss = errors({name: sealed[f"{key}/{name}"] for name in job["models"]}, delta)
            latent_scores = {}
            transformed = job["coordinates"].encode(actual)
            for name, (model, forecast, base) in job["learned"].items():
                target = model.targets(transformed)
                prediction_error = np.mean((forecast - target) ** 2, axis=-1)
                persistence_error = np.mean((base - target) ** 2, axis=-1)
                latent_scores[name] = {"training_effective_rank": model.rank,
                                       "horizons": {str(h): {"mover_mse": float(prediction_error[movers[:, i], i].mean()),
                                                             "persistence_mover_mse": float(persistence_error[movers[:, i], i].mean())}
                                                    for i, h in enumerate(HORIZONS) if movers[:, i].any()}}
            pooled[f"{regime}/{mode}"].append((loss, movers))
            results[key] = {"horizons": metrics(loss, movers), "latent": latent_scores, "fit_and_forecast_seconds": job["seconds"]}
    aggregate = {}
    for group, entries in pooled.items():
        losses = [loss for loss, _ in entries]
        combined = {name: np.concatenate([loss[name] for loss in losses]) for name in losses[0]}
        aggregate[group] = {"horizons": metrics(combined, np.concatenate([movers for _, movers in entries])),
                            "paired_comparisons": paired_intervals(losses)}
    return {"schema": "temporal-replay-v1", "cohort_sha256": locked["sha256"], "predictions_sha256": prediction_sha,
            "by_fold": results, "pooled": aggregate, "skipped_folds": [key for key, fold in schedule.items() if not fold["enabled"]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="directory with the preserved mixed index and manifest")
    parser.add_argument("--output", required=True, type=Path, help="new directory for cohort, predictions, and results")
    parser.add_argument("--regularized-jepa", action="store_true", help="use train-only whitening and stronger anti-collapse losses")
    parser.add_argument("--residual-target", action="store_true", help="learn changes between two EMA target embeddings")
    args = parser.parse_args()
    report = run(args.dataset, args.output, regularized=args.regularized_jepa, residual_target=args.residual_target)
    print(json.dumps(write_record(args.output / "report.json", report), indent=2))
