"""Forecast expected occupancy changes in the exact graph coordinate space."""

from collections import Counter
import json
from math import sqrt

import numpy as np

from git_advisor.research.direction import HALF_LIFE, action_tag, length
from git_advisor.research.embedding_space import Projection, points, space_record
from git_advisor.research.placement import terms
from git_advisor.research.structure_benchmark import Step, collect
from git_advisor.research.structure_embedding import VERSION, Coordinate, coordinates, displacement, orientation


MODEL = "structural-history-v1"
NEIGHBORS = 8
PLOT_HISTORY = 120


def subject_terms(subject: str) -> set[str]:
    if subject.startswith("Merge pull request ") and " from " in subject:
        subject = subject.split(" from ", 1)[1].partition("/")[2]
    return terms(subject)


def predict(history: list[Step], state: set[Coordinate], action: str, intent: str) -> tuple[dict, list[dict]]:
    query = subject_terms(intent)
    matches = []
    for age, step in enumerate(reversed(history)):
        if not (step.exact or step.files):
            continue
        topic = subject_terms(step.commit["subject"])
        overlap = len(query & topic) / len(query | topic) if query or topic else 0.0
        tagged = action != "unlabeled" and action_tag(step.commit)[0] == action
        weight = (overlap + .25 * tagged) * 2 ** (-age / HALF_LIFE)
        if weight:
            matches.append((weight, -age, step))
    matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    # One no-change reference of unit weight shrinks forecasts with little evidence.
    total = 1 + sum(weight for weight, _, _ in matches[:NEIGHBORS])
    predicted = Counter()
    references = []
    for weight, _, step in matches[:NEIGHBORS]:
        supported = {key: sign for key, sign in step.exact.items() if (key in state) == (sign < 0)}
        predicted.update({key: weight * sign / total for key, sign in supported.items()})
        references.append({"sha": step.commit["sha"], "subject": step.commit["subject"],
                           "weight": weight / total, "observed_facts": len(step.exact),
                           "applicable_facts": len(supported)})
    return dict(predicted), references


def errors(expected: dict, actual: dict, seen: set[Coordinate]) -> dict:
    error = length({key: expected.get(key, 0) - actual.get(key, 0) for key in expected.keys() | actual.keys()})
    return {"l2": error, "no_change_l2": length(actual),
            "actual_changed": len(actual), "unseen_actual": len(actual.keys() - seen),
            "matched_direction": sum(sign * expected.get(key, 0) > 0 for key, sign in actual.items()),
            **orientation(expected, actual)}


def initial_state(base_state: set[Coordinate], history: list[Step]) -> set[Coordinate]:
    state = set(base_state)
    for step in reversed(history):
        apply(state, step.exact, sign=-1)
    return state


def apply(state: set[Coordinate], delta: dict, sign: int = 1) -> None:
    for key, value in delta.items():
        if sign * value > 0:
            state.add(key)
        else:
            state.discard(key)


def run_backtest(index, scope: str, initial: float = .4) -> dict:
    if not 0 < initial < 1:
        raise ValueError("The initial history fraction must be between zero and one.")
    _, history = collect(index, scope, None)
    if len(history) < 2:
        raise ValueError("A forecast benchmark needs at least three snapshots.")
    state = initial_state(coordinates(index.graph(index.find(None), scope)), history)
    seen = state.copy()
    cutoff = max(1, min(len(history) - 1, int(len(history) * initial)))
    trials = []
    for position, step in enumerate(history):
        if position >= cutoff:
            action, _ = action_tag(step.commit)
            predicted, references = predict(history[:position], state, action, step.commit["subject"])
            trials.append({"sha": step.commit["sha"], "references": len(references),
                           **errors(predicted, step.exact, seen)})
        apply(state, step.exact)
        seen.update(step.exact)
    return {"model": MODEL, "scope": scope, "initial_transitions": cutoff, "trials": trials}


def fact_records(delta: dict, node_names: dict, limit: int | None = None) -> list[dict]:
    ordered = sorted(delta, key=lambda key: (-abs(delta[key]), key))
    output = []
    for key in ordered[:limit]:
        if key[0] == "node":
            _, _, kind, name, path = key
            label = f"{kind} {name} in {path}"
        else:
            _, source, relation, target = key
            label = f"{node_names.get(source, source)} {relation} {node_names.get(target, target)}"
        output.append({"coordinate": key, "value": delta[key], "fact": label})
    return output


def build(index, revision: str, scope: str, action: str, intent: str) -> dict:
    base = index.find(revision)
    first, history = collect(index, scope, base["sha"])
    base_state = coordinates(index.graph(base, scope))
    expected, references = predict(history, base_state, action, intent)
    seen = initial_state(base_state, history) | {key for step in history for key in step.exact}
    actual = None
    truth = {}
    successor = index.connection.execute(
        "SELECT * FROM git_advisor_snapshots WHERE position = ?", (base["position"] + 1,)
    ).fetchone()
    if successor is not None:
        commit = json.loads(successor["commit_record"])
        if commit["parents"][:1] == [base["sha"]]:
            truth = displacement(base_state, coordinates(index.graph(successor, scope)))
            actual = {"sha": successor["sha"], "subject": commit["subject"], "timestamp": commit["timestamp"],
                      **errors(expected, truth, seen)}

    # Invariant coordinates cancel out. Coordinates first seen in the successor
    # remain in the accuracy calculation and have no weight in the fitted axes.
    offset = max(0, len(history) - (PLOT_HISTORY - 1))
    recent = history[offset:]
    commits = [history[offset - 1].commit if offset else first] + [step.commit for step in recent]
    changing = sorted({key for step in recent for key in step.exact})
    columns = {key: position for position, key in enumerate(changing)}
    values = np.zeros((len(commits), len(columns)))
    for row, step in enumerate(recent, start=1):
        for key, sign in step.exact.items():
            values[row, columns[key]] = sign
    np.cumsum(values, axis=0, out=values)
    if columns:
        initial = initial_state(base_state, recent)
        values += [key in initial for key in changing]
    projection = Projection.fit(values, 3) if columns else Projection(np.zeros(0), np.zeros((3, 0)), (0., 0., 0.))
    observed = points(commits, values, projection)
    base_xyz = np.array(observed[-1]["xyz"])

    def project_delta(delta: dict) -> np.ndarray:
        projected = np.zeros(3)
        for key, change in delta.items():
            if key in columns:
                projected += projection.axes[:, columns[key]] * change
        return projected

    delta_xyz = project_delta(expected)
    if actual is not None:
        observed_xyz = project_delta(truth)
        actual["xyz"] = (base_xyz + observed_xyz).tolist()
        actual["projected_l2"] = float(np.linalg.norm(delta_xyz - observed_xyz))

    node_names = {key[1]: f"{key[3]} ({key[4]})" for key in sorted(seen) if key[0] == "node"}
    node_names.update({key[1]: f"{key[3]} ({key[4]})" for key in sorted(base_state) if key[0] == "node"})
    if actual is not None:
        new_names = {key[1]: f"{key[3]} ({key[4]})" for key in sorted(truth) if key[0] == "node" and truth[key] > 0}
        actual["delta"] = fact_records(truth, node_names | new_names)
    forecast_facts = fact_records(expected, node_names)
    evidence = {"instruction": "Review likely architecture changes using the forecast and reference commits. "
                "Distinguish earlier Git observations from the forecast. Cite supporting commits, identify missing "
                "evidence and suggest what to inspect in code.",
                "scope": scope, "base_revision": base["sha"], "action": action, "plan": intent,
                "model": MODEL, "coordinates": "Signed expected changes to exact node and edge occupancy",
                "limitations": "The forecaster uses earlier graph identities. A zero movement can reflect sparse history. "
                "The 3D plot shows only variation represented by the base-history PCA axes.",
                "base_xyz": base_xyz.tolist(), "predicted_xyz": (base_xyz + delta_xyz).tolist(),
                "projected_delta_norm": float(np.linalg.norm(delta_xyz)), "full_delta_norm": length(expected),
                "reference_commits": references, "forecast_facts": forecast_facts[:20],
                "total_forecast_facts": len(expected)}
    prediction = {"revision": base["sha"], "base_coordinates": sorted(base_state), "base_xyz": base_xyz.tolist(),
                  "model": MODEL, "history_transitions": len(history), "intent": intent,
                  "action": action, "references": references, "next_observed": actual,
                  "candidates": [{"candidate": "Expected structural movement", "status": "available",
                                  "delta": forecast_facts, "delta_norm": length(expected),
                                  "projected_delta_norm": float(np.linalg.norm(delta_xyz)),
                                  "xyz_delta": delta_xyz.tolist(), "xyz": (base_xyz + delta_xyz).tolist()}]}
    space = space_record(scope, projection, observed)
    space["trajectory"]["encoder_dimensions"] = len(seen)
    return space | {"schema": "structural-forecast-space-v1", "encoder": VERSION, "prediction": prediction,
                    "projection_coordinates": changing, "forecast_status": "", "forecasts": [], "llm_review": evidence}
