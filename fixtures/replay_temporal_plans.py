"""Replay Temporal JEPA against the original plan inputs from a sealed paired pilot."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch

from fixtures.replay_temporal import (Commit, Corpus, Timeline, available_prefix, errors, forecasts,
                                      fresh_training, lock_cohort, training_corpus)
from fixtures.temporal_models import HORIZONS, motif_space
from git_advisor.jepa import TEXT_DIMENSIONS, hashed
from git_advisor.project_space import words
from git_advisor.prospective import timestamp, write_record


def read_cases(pilot: Path) -> tuple[list, Timeline]:
    trial = json.loads((pilot / "summary.json").read_text(encoding="utf-8"))
    cases, anchor = [], None
    for task in trial["tasks"]:
        directory = pilot / task["task_id"]
        decision = (directory / "decisions.json").read_bytes()
        if sha256(decision).hexdigest() != task["decision_sha256"]:
            raise ValueError("The paired decision checksum changed.")
        for candidate, evidence in json.loads(decision)["candidates"].items():
            artifact = (directory / f"{candidate}-forecast.json").read_bytes()
            captured = json.loads(artifact)
            actual = task["outcomes"][candidate]
            available = timestamp(captured["request"]["available_at"])
            forecast_time = timestamp(captured["captured_at"])
            decision_time = timestamp(task["decided_at"])
            committed = timestamp(actual["outcome_committed_at"])
            if sha256(artifact).hexdigest() != evidence["forecast_sha256"] or not available <= forecast_time <= decision_time < committed:
                raise ValueError("Each replayed action must come from its original pre-implementation capture.")
            database = directory / f"{candidate}.sqlite"
            with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
                rows = connection.execute("SELECT sha, json_extract(commit_record, '$.timestamp'), changes <> '[]' "
                                          "FROM git_advisor_snapshots ORDER BY position").fetchall()
            cutoff = len(rows) - 2
            if rows[cutoff][0] != trial["base_sha"] or rows[-1][0] != actual["revision"]:
                raise ValueError("An alternative index differs from its archived parent or outcome.")
            timeline = Timeline(database, [Commit(sha, time, bool(scoped)) for sha, time, scoped in rows], cutoff, [cutoff])
            if anchor is not None and anchor.commits[:cutoff + 1] != timeline.commits[:cutoff + 1]:
                raise ValueError("Paired plans must share a common indexed history.")
            anchor = timeline
            cases.append((task["task_id"], candidate, captured, timeline))
    if anchor is None:
        raise ValueError("The paired pilot has no saved cases.")
    return cases, anchor


def replay(dataset: Path, pilot: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    cases, anchor = read_cases(pilot)
    context = np.repeat(anchor.contexts(anchor.bases), len(cases), axis=0)
    actions = np.stack([hashed(set(words(capture["request"]["intent"])), TEXT_DIMENSIONS) for _, _, capture, _ in cases])
    available = int(min(timestamp(capture["captured_at"]).timestamp() for _, _, capture, _ in cases))
    timelines = lock_cohort(dataset)
    sources = {}
    for name, timeline in timelines.items():
        cutoff = available_prefix(timeline, available)
        bases = fresh_training(timeline, cutoff)
        if bases:
            sources[name] = {"bases": bases, "cutoff_position": cutoff, "cutoff_sha": timeline.commits[cutoff].sha}
    within = {"pythonqepest": {"bases": fresh_training(anchor, anchor.cutoff), "cutoff_position": anchor.cutoff,
                               "cutoff_sha": anchor.commits[anchor.cutoff].sha}}
    output.mkdir(parents=True, exist_ok=False)
    locked = write_record(output / "cohort.json", {"schema": "temporal-plan-cohort-v1", "within": within, "transfer": sources,
                                                  "cases": [{"task": task, "candidate": candidate,
                                                             "base_sha": capture["request"]["base_sha"],
                                                             "original_capture": capture["captured_at"]}
                                                            for task, candidate, capture, _ in cases]})
    predicted = {}
    for name, data, training in (("within", {"pythonqepest": anchor}, within), ("transfer", timelines, sources)):
        corpus = training_corpus(data, training)
        for mode in ("without_text", "with_plan"):
            control = (Corpus(corpus.context, corpus.future, np.empty((len(corpus.context), 0)))
                       if mode == "without_text" else corpus)
            prompt = np.empty((len(cases), 0)) if mode == "without_text" else actions
            result, _, _ = forecasts(control, context, prompt)
            predicted.update({f"{name}/{mode}/{model}": values[:, :1, :] for model, values in result.items()})
            print(f"{name}/{mode}: sealed {len(cases)} predictions from {len(corpus.context)} training bases", flush=True)
    predictions = output / "predictions.npz"
    np.savez_compressed(predictions, **predicted)
    digest = sha256(predictions.read_bytes()).hexdigest()
    # Outcome vectors are read only after predictions leave the forecast stage.
    target = np.concatenate([timeline.vectors(np.array([[timeline.cutoff + HORIZONS[0]]])) for _, _, _, timeline in cases])
    delta = motif_space(target) - motif_space(context[:, -1:, :])
    per_case = [{"task": task, "candidate": candidate, "motif_mover": bool(np.any(delta[i]))}
                for i, (task, candidate, _, _) in enumerate(cases)]
    with np.load(predictions, allow_pickle=False) as sealed:
        results = {}
        for name in ("within", "transfer"):
            for mode in ("without_text", "with_plan"):
                prefix = f"{name}/{mode}/"
                loss = errors({key.removeprefix(prefix): sealed[key] for key in sealed.files if key.startswith(prefix)}, delta)
                results[f"{name}/{mode}"] = {key: float(np.sqrt(value.mean())) for key, value in loss.items()}
                for i, case in enumerate(per_case):
                    case[f"{name}/{mode}"] = {key: float(np.sqrt(value[i, 0])) for key, value in loss.items()}
    return {"schema": "temporal-plan-replay-v1", "cohort_sha256": locked["sha256"], "predictions_sha256": digest,
            "horizon": 1, "pooling_unit": "candidate", "unique_base_count": 1, "cases": per_case, "rmse": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("paired_pilot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(write_record(args.output / "report.json", replay(args.dataset, args.paired_pilot, args.output)))
