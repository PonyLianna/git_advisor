"""Capture forecasts at the indexed tip and score them in a separate run."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import expm1
from pathlib import Path
from statistics import mean

import numpy as np

from git_advisor.research.bubble_forecast import BubbleMap, build_map, group_features, leaders, planned_file_paths, planned_path_evidence, samples, shares, train, uncertainty
from git_advisor.core.graph import embed
from git_advisor.research.graph_actions import residual_history
from git_advisor.research.impact_hurdle import NEIGHBORS, TextHistory, fit_hurdle, nearest
from git_advisor.core.index import Index
from git_advisor.core.index import index_identity
from git_advisor.research.records import Action
from git_advisor.research.placement import required_text, under
from git_advisor.research.structure_embedding import coordinates, displacement


FORECAST_SCHEMA = "prospective-forecast-v1"
REPORT_SCHEMA = "prospective-benchmark-v1"


class InsufficientForecastHistory(ValueError):
    pass


def timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("Timestamps must include a timezone, for example 2026-11-28T12:00:00Z.")
    return parsed.astimezone(timezone.utc)


def request_at(value: dict, base_sha: str, started: datetime, *, base_label: str = "current indexed tip") -> dict:
    fields = {"case_id", "base_sha", "kind", "source", "available_at", "intent"}
    if not isinstance(value, dict) or value.keys() - {"planned_paths"} != fields:
        raise ValueError("Provide case_id, base_sha, kind, source, available_at, intent, and optional planned_paths.")
    request = {key: required_text(value[key], key) for key in value if key != "planned_paths"}
    if "planned_paths" in value:
        request["planned_paths"] = planned_file_paths(value["planned_paths"])
    if request["base_sha"] != base_sha:
        raise ValueError(f"Capture requires the full SHA of the {base_label} as base_sha.")
    if request["kind"] not in {"issue", "plan"}:
        raise ValueError("The request kind must be issue or plan.")
    if timestamp(request["available_at"]) > started:
        raise ValueError("The request must be available before forecast capture starts.")
    return request


def model_result(probability: float, fractions: np.ndarray | None, size: float | None) -> dict:
    return {"movement_probability": probability,
            "group_shares_if_moving": fractions.tolist() if fractions is not None else None,
            "size_if_moving": size,
            "size_point_estimate": probability * size if size is not None else 0.}


def forecast(index: Index, value: dict, scope: str, depth: int, count: int | None) -> dict:
    return forecast_many(index, [value], scope, depth, count)[0]


def forecast_many(index: Index, values: list[dict], scope: str, depth: int, count: int | None,
                  *, revision: str | None = None, footprints: dict[str, Counter] | None = None) -> list[dict]:
    started = datetime.now(timezone.utc)
    base = index.find(revision)
    base_label = "selected forecast base" if revision is not None else "current indexed tip"
    requests = [request_at(value, base["sha"], started, base_label=base_label) for value in values]
    if base["position"] == 0:
        raise InsufficientForecastHistory("The selected base has no earlier indexed transitions.")
    region = build_map(index, base["sha"], scope, depth, count, paths_only=True)
    rows, state = samples(index, region, base["sha"], with_types=bool(footprints))
    counts = np.asarray([row.counts for row in rows])
    totals = np.array([row.counts.sum() for row in rows])
    moving = np.flatnonzero(totals)
    if not len(moving):
        raise InsufficientForecastHistory("The selected scope has no earlier graph-moving transitions.")
    probability = (1 + len(moving)) / (2 + len(rows))
    allocations = np.stack([rows[i].counts.sum(axis=0) / totals[i] for i in moving])
    prior = allocations.mean(axis=0)
    size = float(totals[moving].mean())
    motifs = embed(index.graph(base, region.space["scope"]))
    occupancy = region.occupancy(state, region.locations(state))
    subjects = [row.commit["subject"] for row in rows]
    text = TextHistory(subjects)
    ridge = train(rows)
    hurdle = fit_hurdle(subjects, counts)
    identity = index_identity(index)
    common = {"schema": FORECAST_SCHEMA, "captured_at": datetime.now(timezone.utc).isoformat(),
              "index": identity, "base_graph_sha256": sha256(base["graph"].encode()).hexdigest(),
              "scope": region.space["scope"], "depth": depth, "groups": region.groups,
              "assignment": region.clustering["assignment"], "training_transitions": len(rows),
              "training_movers": len(moving)}
    forecasts = []
    history_types = [(row.commit["sha"], row.fact_types) for row in rows] if footprints else []
    for request in requests:
        similarities = text.similarities(request["intent"])
        ranked = nearest(similarities)
        neighbors = ranked[:NEIGHBORS]
        gate = (probability + sum(similarities[i] for i in neighbors if totals[i])) / (
            1 + sum(similarities[i] for i in neighbors))
        moving_neighbors = [i for i in ranked if totals[i]][:NEIGHBORS]
        text_shares, text_size = prior, size
        if moving_neighbors:
            weights = [similarities[i] for i in moving_neighbors]
            targets = np.stack([rows[i].counts.sum(axis=0) for i in moving_neighbors])
            text_shares = np.average(targets / totals[moving_neighbors, None], axis=0, weights=weights)
            text_size = float(np.average(totals[moving_neighbors], weights=weights))

        action = Action("unlabeled", request["intent"])
        grouped = ridge.scores(group_features(motifs, occupancy, action))["grouped"]
        structural_shares = shares(grouped[:-1]).sum(axis=0)
        predictions = {
            "stationary": model_result(0., None, None),
            "historical": model_result(probability, prior, size),
            "text_retrieval": model_result(gate, text_shares, text_size),
            "structural_ridge": model_result(gate, structural_shares if structural_shares.any() else prior,
                                             expm1(max(0., grouped[-1]))),
            "hurdle": uncertainty(rows, request["intent"], hurdle=hurdle),
        }
        forecasts.append(common | {"request": request, "predictions": predictions,
                         "planned_path_evidence": planned_path_evidence(region, request.get("planned_paths", []), identity["paths"]),
                         "retrieval_evidence": {"movement": [rows[i].commit["sha"] for i in neighbors],
                                                "impact": [rows[i].commit["sha"] for i in moving_neighbors]}})
        required = (footprints or {}).get(request["case_id"])
        if required:
            declared_paths = [path for path in request.get("planned_paths", []) if under(path, region.space["scope"])
                              and (not identity["paths"] or any(under(path, prefix) for prefix in identity["paths"]))]
            bounded = [(row.commit["sha"], row.fact_types) for row in rows if len(row.commit["parents"]) == 1
                       and 0 < len(row.changed_files) <= len(declared_paths)]
            forecasts[-1]["residual_forecast"] = residual_history(required, bounded) | {
                "selection": "single-parent transitions within the declared file count", "file_budget": len(declared_paths),
                "unrestricted_control": residual_history(required, history_types)}
    return forecasts


def record_bytes(record: dict) -> bytes:
    return (json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def write_record(destination: Path, record: dict) -> dict:
    data = record_bytes(record)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        output.write(data)
    return {"file": str(destination.resolve()), "sha256": sha256(data).hexdigest()}


def score(index: Index, manifest: Path) -> dict:
    entries = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Provide a nonempty JSON array of forecast, forecast_sha256, and revision records.")
    identity = index_identity(index)
    cases = []
    seen_ids, seen_revisions = set(), set()
    for entry in entries:
        if not isinstance(entry, dict) or entry.keys() != {"forecast", "forecast_sha256", "revision"}:
            raise ValueError("Each outcome needs forecast, forecast_sha256, and revision.")
        path = manifest.parent / required_text(entry["forecast"], "forecast")
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        if digest != entry["forecast_sha256"]:
            raise ValueError(f"Forecast checksum differs from the outcome manifest for {path}.")
        saved = json.loads(data)
        if not isinstance(saved, dict) or saved.get("schema") != FORECAST_SCHEMA or saved.get("index") != identity:
            raise ValueError("Use a compatible prospective forecast from this indexed timeline and scope.")
        request = saved["request"]
        base = index.find(request["base_sha"])
        actual = index.find(required_text(entry["revision"], "revision"))
        record = json.loads(actual["commit_record"])
        if actual["sha"] != entry["revision"] or record["parents"][:1] != [base["sha"]] or actual["position"] != base["position"] + 1:
            raise ValueError("The outcome must be the full SHA of the indexed direct first-parent successor.")
        if not timestamp(saved["captured_at"]).timestamp() < record["timestamp"] <= datetime.now(timezone.utc).timestamp():
            raise ValueError("The outcome's Git committer timestamp must fall after capture and at or before scoring.")
        if sha256(base["graph"].encode()).hexdigest() != saved["base_graph_sha256"]:
            raise ValueError("The indexed base graph changed since the forecast was captured.")
        if request["case_id"] in seen_ids or actual["sha"] in seen_revisions:
            raise ValueError("Score each case ID and outcome revision once per report.")
        seen_ids.add(request["case_id"])
        seen_revisions.add(actual["sha"])

        scope = saved["scope"]
        region = BubbleMap({"scope": scope, "depth": saved["depth"]}, {"assignment": saved["assignment"]}, saved["groups"])
        before = coordinates(index.graph(base, scope))
        after = coordinates(index.graph(actual, scope))
        delta = displacement(before, after)
        mass = region.movement(delta, region.locations(before), region.locations(after)).sum(axis=0)
        fractions = mass / len(delta) if delta else mass
        actual_leaders = leaders(fractions)
        outside = 0 in actual_leaders
        path_evidence = saved.get("planned_path_evidence", [])
        comparisons = {}
        for name, prediction in saved["predictions"].items():
            expected = prediction["group_shares_if_moving"]
            best = leaders(np.asarray(expected)) if expected is not None else []
            interval = prediction.get("size_interval")
            comparisons[name] = prediction | {
                "movement_brier": (prediction["movement_probability"] - bool(delta)) ** 2,
                "size_error": abs(prediction["size_point_estimate"] - len(delta)),
                "leading_group_hit": bool(best and best[0] in actual_leaders) if delta and expected is not None else None,
                "group_share_error": float(np.abs(fractions - expected).sum() / 2) if delta and expected is not None else None,
                "conditional_size_error": abs(prediction["size_if_moving"] - len(delta)) if delta and expected is not None else None,
                "interval_covered": interval[0] <= len(delta) <= interval[1] if interval is not None else None,
                "interval_width": interval[1] - interval[0] if interval is not None else None,
                "outside_leading_hit": bool(best and best[0] == 0) if outside and expected is not None else None,
            }
        cases.append({"case_id": request["case_id"], "kind": request["kind"], "scope": scope,
                      "source": request["source"], "available_at": request["available_at"],
                      "captured_at": saved["captured_at"], "base_sha": base["sha"], "revision": actual["sha"],
                      "outcome_committed_at": datetime.fromtimestamp(record["timestamp"], timezone.utc).isoformat(),
                      "forecast_sha256": digest,
                      "changed_facts": len(delta), "groups": region.groups, "actual_group_shares": fractions.tolist(),
                      "actual_leading_groups": actual_leaders, "planned_path_evidence": path_evidence,
                      "predictions": comparisons})

    metrics = {}
    names = dict.fromkeys(name for case in cases for name in case["predictions"])
    for name in names:
        estimates = [case["predictions"][name] for case in cases if name in case["predictions"]]
        metrics[name] = {}
        for field in ("movement_brier", "size_error", "leading_group_hit", "group_share_error", "conditional_size_error",
                      "interval_covered", "interval_width", "outside_leading_hit"):
            measured = [item[field] for item in estimates if item[field] is not None]
            metrics[name][field] = {"mean": mean(measured) if measured else None, "cases": len(measured)}
    path_cases = [case for case in cases if any(item["status"] != "outside_scope" for item in case["planned_path_evidence"])]
    outside_cases = [case for case in path_cases if 0 in case["actual_leading_groups"]]
    flagged = [case for case in path_cases if any(item["status"] == "outside_map" for item in case["planned_path_evidence"])]
    outside_hits = sum(0 in case["actual_leading_groups"] for case in flagged)
    return {"schema": REPORT_SCHEMA, "index": identity, "cases": cases, "metrics": metrics,
            "outside_path_detection": {"cases_with_in_scope_paths": len(path_cases), "flagged": len(flagged),
                                       "outside_leaders": len(outside_cases), "hits": outside_hits},
            "case_count": len(cases), "movers": sum(case["changed_facts"] > 0 for case in cases)}
