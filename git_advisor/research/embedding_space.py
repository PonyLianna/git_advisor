from dataclasses import dataclass
import json

import numpy as np

from git_advisor.core.graph import DIMENSIONS, ENCODER_VERSION, embed
from git_advisor.core.index import Index
from git_advisor.research.records import Action
from git_advisor.research.placement import Proposal


VARIANCE_WINDOW = 8


@dataclass(frozen=True)
class Projection:
    center: np.ndarray
    axes: np.ndarray
    explained: tuple[float, ...]

    @classmethod
    def fit(cls, values: np.ndarray, dimensions: int = 2) -> "Projection":
        if (values.ndim != 2 or not values.shape[0] or not values.shape[1] or dimensions < 1
                or not np.isfinite(values).all()):
            raise ValueError("PCA needs finite repository embeddings.")
        center = values.mean(axis=0)
        _, singular, basis = np.linalg.svd(values - center, full_matrices=False)
        axes = np.zeros((dimensions, values.shape[1]))
        variance = np.zeros(dimensions)
        total = float(singular @ singular)
        if total:
            components = min(dimensions, int(np.count_nonzero(singular > np.finfo(float).eps * max(values.shape) * singular[0])))
            for component in range(components):
                axis = basis[component]
                sign = -1 if axis[np.argmax(np.abs(axis))] < 0 else 1
                axes[component] = axis * sign
                variance[component] = singular[component] ** 2 / total
        return cls(center, axes, tuple(float(value) for value in variance))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.center) @ self.axes.T


def snapshots(index: Index, scope: str, through: str | None = None) -> tuple[list[dict], np.ndarray]:
    tip = index.find(through)
    whole = scope in {"", "."}
    cols = "vector" if whole else "graph"
    records = index.connection.execute(
        f"SELECT commit_record, {cols} FROM git_advisor_snapshots WHERE position <= ? ORDER BY position", (tip["position"],)
    )
    commits, values = [], []
    matched = whole
    for record in records:
        commits.append(json.loads(record["commit_record"]))
        if whole:
            values.append(json.loads(record["vector"]))
        else:
            graph = index.graph(record, scope)
            matched = matched or bool(graph.nodes)
            values.append(embed(graph))
    if not matched:
        raise ValueError(f"Scope {scope!r} did not match a file, module, or node in the indexed history.")
    return commits, np.asarray(values, dtype=float)


def points(commits: list[dict], values: np.ndarray, projection: Projection) -> list[dict]:
    result = []
    coordinates = projection.transform(values)
    for offset, (commit, xyz) in enumerate(zip(commits, coordinates, strict=True)):
        previous = commits[offset - 1]["sha"] if offset else None
        step = projected_step = variance = None
        if previous is not None:
            step = float(np.linalg.norm(values[offset] - values[offset - 1]))
            projected_step = float(np.linalg.norm(xyz - coordinates[offset - 1]))
            window = values[max(0, offset + 1 - VARIANCE_WINDOW):offset + 1]
            variance = float(np.var(window, axis=0).sum())
        result.append({"sha": commit["sha"], "subject": commit["subject"], "action": commit["action"],
                       "parent": previous, "timestamp": commit["timestamp"], "xy": xyz[:2].tolist(),
                       "xyz": xyz.tolist(), "delta_norm": step, "projected_delta_norm": projected_step,
                       "rolling_variance": variance})
    return result


def describe(index: Index, scope: str, model=None) -> dict:
    commits, values = snapshots(index, scope)
    projection = Projection.fit(values, 3)
    observed = points(commits, values, projection)
    status = "Train a predictor to replay the held-out forecasts."
    forecasts = []
    if model is not None:
        try:
            model.validate(index, commits[-1]["position"])
            model_scope = model.metadata["scope"]
            if model_scope != scope:
                raise ValueError(f"The predictor was trained on scope {model_scope!r}.")
            evaluation = model.metadata["evaluation"]
            if evaluation["holdout_provenance"].get("supplied_plan"):
                raise ValueError("The predictor's holdout used supplied actions. Replay those with the benchmark command.")
            first = index.find(evaluation["holdout_from"])["position"]
            last = index.find(evaluation["holdout_through"])["position"]
            for position in range(first, last + 1):
                commit = commits[position]
                action = Action(commit["action"] or "unlabeled", commit["subject"])
                expected = values[position - 1] + model.predict(values[position - 1].tolist(), action)[:DIMENSIONS]
                xyz = projection.transform(expected).tolist()
                forecasts.append({"sha": commit["sha"], "parent": commits[position - 1]["sha"],
                                  "xy": xyz[:2], "xyz": xyz,
                                  "rmse": float(np.sqrt(np.mean((expected - values[position]) ** 2)))})
            status = "Holdout replay uses each parent graph and its successor's commit subject."
        except ValueError as error:
            status = str(error)
    return space_record(scope, projection, observed) | {"forecast_status": status, "forecasts": forecasts}


def space_record(scope: str, projection: Projection, observed: list[dict]) -> dict:
    return {"scope": scope, "encoder": ENCODER_VERSION, "method": "pca", "explained_variance": projection.explained[:2],
            "center": projection.center.tolist(), "axes": projection.axes[:2].tolist(), "points": observed,
            "trajectory": {"axes": projection.axes.tolist(), "explained_variance": projection.explained,
                           "variance_window": VARIANCE_WINDOW, "encoder_dimensions": DIMENSIONS}}


def predict_space(index: Index, revision: str, model, change: Action | Proposal) -> dict:
    from git_advisor.research.transition_model import forecast

    base = index.find(revision)
    model.validate(index, base["position"])
    scope = model.metadata["scope"]
    commits, values = snapshots(index, scope, base["sha"])
    projection = Projection.fit(values, 3)
    observed = points(commits, values, projection)
    state = values[-1]
    successor = index.connection.execute(
        "SELECT * FROM git_advisor_snapshots WHERE position = ?", (base["position"] + 1,)
    ).fetchone()
    actual = None
    if successor is not None:
        commit = json.loads(successor["commit_record"])
        if commit["parents"][:1] == [base["sha"]]:
            actual_state = np.asarray(json.loads(successor["vector"]) if scope == "." else embed(index.graph(successor, scope)))
            actual = {"sha": successor["sha"], "subject": commit["subject"], "timestamp": commit["timestamp"],
                      "xyz": projection.transform(actual_state).tolist(), "vector": actual_state.tolist(),
                      "no_change_rmse": rmse(actual_state, state)}

    if isinstance(change, Proposal):
        report = forecast(index, base["sha"], change, model)
        candidates = report["candidates"]
        unresolved = report["unresolved_dependencies"]
    else:
        delta = model.predict(state.tolist(), change)[:DIMENSIONS]
        candidates = [{"candidate": "Planned change", "status": "available", "delta": delta.tolist(),
                       "predicted_after": (state + delta).tolist(), "delta_norm": float(np.linalg.norm(delta))}]
        unresolved = []

    for candidate in candidates:
        if candidate["status"] != "available":
            continue
        expected = np.asarray(candidate["predicted_after"])
        if not np.isfinite(expected).all():
            raise ValueError("The predictor returned a non-finite forecast.")
        xyz = projection.transform(expected)
        movement = xyz - np.asarray(observed[-1]["xyz"])
        candidate.update(xyz=xyz.tolist(), xyz_delta=movement.tolist(), projected_delta_norm=float(np.linalg.norm(movement)),
                         actual_rmse=rmse(expected, actual["vector"]) if actual else None)

    evaluation = model.metadata["evaluation"]
    prediction = {"revision": base["sha"], "base_vector": state.tolist(), "base_xyz": observed[-1]["xyz"],
                  "trained_through": model.metadata["trained_through"], "model": model.metadata["model"],
                  "training_samples": evaluation["training_samples"], "intent": change.intent,
                  "action": change.action if isinstance(change, Proposal) else change.label,
                  "holdout": {"samples": evaluation["holdout_samples"], "provenance": evaluation["holdout_provenance"],
                              "from": evaluation["holdout_from"], "through": evaluation["holdout_through"],
                              "forecast_rmse": evaluation["controls"]["conditioned"]["delta_rmse"],
                              "no_change_rmse": evaluation["controls"]["no_change"]["delta_rmse"]},
                  "candidates": candidates, "next_observed": actual, "unresolved_dependencies": unresolved}
    return space_record(scope, projection, observed) | {"schema": "forecast-space-v1", "prediction": prediction,
                                                      "forecast_status": "", "forecasts": []}


def rmse(left, right) -> float:
    return float(np.sqrt(np.mean(np.square(np.subtract(left, right)))))
