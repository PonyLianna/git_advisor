"""Replay forecast misses and departures from a frozen pre-change direction."""

from math import acos, degrees, isclose, isfinite, sqrt

import numpy as np

from git_advisor.research.direction import HALF_LIFE, MIN_SUPPORT
from git_advisor.research.embedding_space import snapshots
from git_advisor.core.graph import DIMENSIONS, ENCODER_VERSION
from git_advisor.core.index import Index
from git_advisor.research.placement import repo_path, required_text


def magnitude(vector: np.ndarray) -> float:
    return float(np.linalg.norm(vector))


def angle(left: np.ndarray, right: np.ndarray) -> float | None:
    scale = magnitude(left) * magnitude(right)
    if scale == 0:
        return None
    return degrees(acos(float(np.clip(left @ right / scale, -1, 1))))


def departure(vector: np.ndarray, reference: np.ndarray) -> dict:
    perpendicular = magnitude(vector - float(vector @ reference) * reference) if np.any(reference) else None
    return {"distance": magnitude(vector), "heading_degrees": angle(vector, reference), "off_axis_distance": perpendicular}


def references(steps: np.ndarray) -> list[tuple[np.ndarray, int]]:
    result = []
    direction = np.zeros(steps.shape[1])
    decay = 2 ** (-1 / HALF_LIFE)
    support = 0
    for vector in steps:
        scale = magnitude(direction)
        result.append((direction / scale if support >= MIN_SUPPORT and scale else np.zeros_like(direction), support))
        direction *= decay
        size = magnitude(vector)
        if size:
            support += 1
            direction += vector / size
    return result


def compare_followup(values: np.ndarray, offsets: np.ndarray, reference: np.ndarray, initial: np.ndarray, position: int) -> dict:
    before = departure(offsets[position - 1], reference)
    after = departure(offsets[position], reference)
    return {"before": before, "after": after,
            "distance_recovered": before["distance"] - after["distance"],
            "step_against_incident_degrees": angle(values[position] - values[position - 1], initial)}


def forecast_errors(report: dict | None, scope: str, commits: list[dict], steps: np.ndarray) -> dict[str, dict]:
    if report is None:
        return {}
    positions = {row["sha"]: offset for offset, row in enumerate(commits)}
    if (not isinstance(report, dict) or report.get("encoder") != ENCODER_VERSION or report.get("scope") != scope
            or report.get("first_revision") != commits[0]["sha"] or report.get("last_revision") not in positions
            or not isinstance(report.get("trials"), list)):
        raise ValueError("Use a benchmark-predictor report from the same indexed timeline and scope.")
    errors = {}
    for trial in report["trials"]:
        try:
            sha = trial["sha"]
            position = positions[sha]
            prediction = float(trial["models"]["conditioned"]["rmse"])
            baseline = float(trial["models"]["no_change"]["rmse"])
            if (position == 0 or position > positions[report["last_revision"]] or trial["parent"] != commits[position - 1]["sha"]
                    or sha in errors or not isfinite(prediction) or prediction < 0
                    or not isclose(baseline, magnitude(steps[position - 1]) / sqrt(DIMENSIONS), rel_tol=1e-8, abs_tol=1e-8)):
                raise ValueError
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError("The benchmark contains a trial inconsistent with the selected history.") from error
        errors[sha] = {"forecast_rmse": prediction, "no_change_rmse": baseline, "excess_rmse": prediction - baseline}
    return errors


def replay(index: Index, scope: str, through: str | None, report: dict | None, cases: list[dict],
           top: int, horizon: int) -> dict:
    scope = repo_path(scope)
    commits, values = snapshots(index, scope, through)
    steps = np.diff(values, axis=0)
    axes = references(steps)
    errors = forecast_errors(report, scope, commits, steps)
    positions = {row["sha"]: offset for offset, row in enumerate(commits)}

    def locate(revision, purpose: str) -> int:
        sha = index.find(required_text(revision, purpose))["sha"]
        if sha not in positions:
            raise ValueError("Case revisions must be in the selected history.")
        return positions[sha]

    def describe(start: int, end: int, followups: list[dict], label: str | None = None) -> dict:
        if not 0 < start <= end < len(commits):
            raise ValueError("An incident needs an indexed parent and a valid start and end.")
        direction, support = axes[start - 1]
        offsets = values - values[start - 1]
        initial = offsets[end]

        def event(position: int) -> dict:
            commit = commits[position]
            return {"sha": commit["sha"], "subject": commit["subject"], "commits_after_incident": position - end,
                    **compare_followup(values, offsets, direction, initial, position),
                    "forecast": errors.get(commit["sha"])}

        verified = []
        for followup in followups:
            if not isinstance(followup, dict):
                raise ValueError("Each follow-up needs a revision and evidence.")
            position = locate(followup.get("revision"), "a follow-up revision")
            if position <= end:
                raise ValueError("A follow-up must occur after the incident.")
            verified.append(event(position) | {"evidence": required_text(followup.get("evidence"), "follow-up evidence"),
                                               "source": followup.get("source")})

        limit = min(end + horizon, len(commits) - 1)
        observed = []
        for position in range(end + 1, limit + 1):
            change = event(position)
            reverse = change["step_against_incident_degrees"]
            if reverse is not None and reverse > 90 and change["distance_recovered"] > 0:
                observed.append(change)
        observed.sort(key=lambda item: (-item["distance_recovered"], item["commits_after_incident"]))
        return {"label": label, "base": commits[start - 1]["sha"], "start": commits[start]["sha"], "end": commits[end]["sha"],
                "subject": commits[end]["subject"], "prior_nonzero_steps": support,
                "incident": departure(initial, direction), "forecast": errors.get(commits[end]["sha"]) if start == end else None,
                "recorded_followups": verified, "observed_counter_moves": observed[:3],
                "observed_window_end": {"sha": commits[limit]["sha"], **departure(offsets[limit], direction)}}

    ranked_movement = sorted(range(1, len(commits)), key=lambda position: -magnitude(steps[position - 1]))
    off_axis = [(position, departure(step, direction)["off_axis_distance"])
                for position, (step, (direction, _)) in enumerate(zip(steps, axes, strict=True), 1) if np.any(step) and np.any(direction)]
    off_axis.sort(key=lambda entry: -entry[1])
    ranked_error = sorted((positions[sha] for sha, scores in errors.items() if scores["excess_rmse"] > 0),
                          key=lambda position: -errors[commits[position]["sha"]]["excess_rmse"])
    reviewed = []
    for case in cases:
        start = locate(case.get("start"), "a start revision")
        end = locate(case.get("end", case.get("start")), "an end revision")
        followups = case.get("followups", [])
        if not isinstance(followups, list):
            raise ValueError("Use an array of follow-ups for each case.")
        reviewed.append(describe(start, end, followups, case.get("label")))
    return {"encoder": ENCODER_VERSION, "scope": scope, "through": commits[-1]["sha"],
            "reference_half_life_commits": HALF_LIFE, "search_horizon_commits": horizon,
            "largest_movements": [describe(p, p, []) for p in ranked_movement[:top] if magnitude(steps[p - 1])],
            "largest_off_axis_movements": [describe(p, p, []) for p, _ in off_axis[:top]],
            "largest_excess_forecast_errors": [describe(p, p, []) for p in ranked_error[:top]],
            "reviewed_cases": reviewed}
