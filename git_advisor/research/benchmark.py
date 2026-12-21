from collections import Counter
from math import isfinite, sqrt

import numpy as np

from git_advisor.research.embedding_space import Projection, points, snapshots
from git_advisor.core.graph import DIMENSIONS, ENCODER_VERSION
from git_advisor.core.index import Index
from git_advisor.research.transition_model import features, fit_holdout
from git_advisor.research.records import Transition, plans_by_revision, transitions


def pooled(folds: list[dict]) -> dict:
    methods = sorted({name for fold in folds for name in fold["controls"]})
    result = {}
    for name in methods:
        totals = Counter()
        for fold in folds:
            if name not in fold["controls"]:
                continue
            metrics = fold["controls"][name]
            n = fold["holdout_samples"]
            changed = fold["nonzero_holdout_deltas"]
            links = fold["holdout_transitions_with_attachments"]
            totals.update(scored=n, changed=changed, link_cases=links,
                          square_error=n * metrics["delta_rmse"] ** 2,
                          changed_square_error=changed * (metrics["nonzero_delta_rmse"] or 0) ** 2,
                          recall=links * (metrics["attachment_recall_at_5"] or 0))
        result[name] = {"scored": totals["scored"], "changed": totals["changed"], "link_cases": totals["link_cases"],
                        "delta_rmse": sqrt(totals["square_error"] / totals["scored"]),
                        "nonzero_delta_rmse": sqrt(totals["changed_square_error"] / totals["changed"]) if totals["changed"] else None,
                        "attachment_recall_at_5": totals["recall"] / totals["link_cases"] if totals["link_cases"] else None}
    return result


def comparison(row: Transition, training: list[Transition], weights: np.ndarray, actual_error: float) -> dict | None:
    if not any(row.delta):
        return None
    for older in reversed(training):
        action = older.action
        if (action.label != row.action.label or action == row.action or not any(older.delta)
                or older.delta == row.delta):
            continue
        if (action.anchor is not None and action.anchor.id not in row.before.nodes
                or any(node.id not in row.before.nodes for _, node in action.dependencies)):
            continue
        predicted = (features(row.state, action) @ weights)[:DIMENSIONS]
        decoy_error = float(np.sqrt(np.mean((predicted - row.delta) ** 2)))
        result = "tie" if abs(actual_error - decoy_error) <= 1e-9 else "win" if actual_error < decoy_error else "loss"
        return {"decoy": older.revision, "result": result, "recorded_action_rmse": actual_error,
                "decoy_action_rmse": decoy_error}
    return None


def backtest(index: Index, through: str | None, scope: str, plans: list[dict],
             folds: int = 3, initial: float = .4, penalty: float = 1.0) -> dict:
    if not isfinite(initial) or not 0 < initial < 1 or not isfinite(penalty) or penalty <= 0 or folds < 1:
        raise ValueError("Use a positive fold count and penalty, and an initial training fraction between zero and one.")
    rows = transitions(index, through, scope, plans_by_revision(index, plans))
    if len(rows) < 2 or not any(row.before.nodes for row in rows):
        raise ValueError("A benchmark needs at least three indexed commits with a graph in the selected scope.")
    start = max(1, min(len(rows) - 1, int(initial * len(rows))))
    if len(rows) - start < folds:
        raise ValueError("There are fewer test transitions than folds. Reduce --folds or --initial.")
    bounds = [start + (len(rows) - start) * step // folds for step in range(folds + 1)]
    commits, values = snapshots(index, scope, through)
    projection = Projection.fit(values)
    observed = points(commits, values, projection)
    results, trials = [], []
    for fold, (left, right) in enumerate(zip(bounds[:-1], bounds[1:], strict=True), start=1):
        training, holdout = rows[:left], rows[left:right]
        weights, _, predictions, evaluation = fit_holdout(training, holdout, penalty)
        results.append({"fold": fold, "trained_through": training[-1].revision} | evaluation)
        for row_index, row in enumerate(holdout):
            actual_delta = np.asarray(row.delta)
            projections = {}
            for name, forecast in predictions.items():
                predicted_delta = forecast[row_index, :DIMENSIONS]
                projections[name] = {"xy": projection.transform(np.asarray(row.state) + predicted_delta).tolist(),
                                     "rmse": float(np.sqrt(np.mean((predicted_delta - actual_delta) ** 2)))}
            trials.append({"sha": row.revision, "parent": row.parent, "fold": fold,
                           "provenance": row.action.provenance, "models": projections, "graph_changed": row.graph_changed,
                           "nonzero_delta": any(row.delta),
                           "action_pair": comparison(row, training, weights, projections["conditioned"]["rmse"])})
    pairs = Counter(row["action_pair"]["result"] for row in trials if row["action_pair"])
    return {"encoder": ENCODER_VERSION, "scope": scope, "first_revision": commits[0]["sha"],
            "last_revision": commits[-1]["sha"], "commits": len(commits), "folds": results, "pooled": pooled(results),
            "graph_changes": sum(row["graph_changed"] for row in trials),
            "graph_changes_without_embedding_delta": sum(row["graph_changed"] and not row["nonzero_delta"] for row in trials),
            "same_base_actions": {"wins": pairs["win"], "losses": pairs["loss"], "ties": pairs["tie"]},
            "space": {"method": "pca", "explained_variance": projection.explained, "points": observed}, "trials": trials}
