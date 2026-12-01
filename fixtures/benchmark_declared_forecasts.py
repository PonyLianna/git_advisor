"""Replay declared structural effects on sealed outcomes and the FastAPI planning pair."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import sqlite3
from statistics import mean

from git_advisor.graph_actions import Endpoint, NodeOperation, Operation, endpoints, footprint, parse_operation, project, score
from git_advisor.index import Index
from git_advisor.prospective import InsufficientForecastHistory, forecast_many, timestamp, write_record


PILOT = Path(".pilot")
QEP = PILOT / "collateral-pythonqepest-ixmdp91o"
CLICK = PILOT / "python-only-transfer/external-action-plans/click-3847"
FASTAPI = PILOT / "planning-stage-3/replay"
PACKET = PILOT / "planning-stage-2/packet.json"


def load(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def load_index(path: Path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def add_archived_prerequisites(graph, edges: list[dict], paths: list[str]) -> tuple:
    """Translate exact historical endpoint claims to the live format's explicit node operations."""
    known = {Endpoint.node(node) for node in graph.nodes.values()}
    operations = tuple(map(parse_operation, edges))
    required = set()
    for edge in operations:
        if edge.change != "add":
            continue
        for node in endpoints(edge):
            if node not in known and node.path in paths and node.kind in {"file", "function", "class"}:
                required.add(node)
                file = Endpoint(node.path, "file", PurePosixPath(node.path).name)
                if file not in known:
                    required.add(file)
    return tuple(NodeOperation("add", item) for item in sorted(required)) + operations


def prepare(index: Index, source: dict, scope: str, cohort: str, cases: list[tuple[dict, tuple]]) -> list[dict]:
    base = index.find(source["base_sha"])
    digest = sha256(base["graph"].encode()).hexdigest()
    if digest != source["base_graph_sha256"]:
        raise ValueError("The base graph differs from the archived forecast.")
    graph = index.graph(base)
    items, requests, signatures = [], [], {}
    for plan, operations in cases:
        key = plan["case_id"]
        projected = project(graph, operations, scope, tuple(index.settings()["paths"]))
        validated = tuple(parse_operation(row["operation"]) for row in projected["facts"])
        if validated:
            signatures[key] = footprint(validated)
        items.append({"case_id": key, "cohort": cohort, "scope": scope, "base_sha": base["sha"],
                      "base_graph_sha256": digest, "original_capture": source["captured_at"], "projection": projected})
        requests.append({"case_id": key, "base_sha": base["sha"], "kind": "plan", "source": cohort,
                         "available_at": source["captured_at"], "intent": plan["intent"],
                         "planned_paths": plan["planned_paths"]})
    try:
        forecasts = forecast_many(index, requests, scope, 3, None, revision=base["sha"], footprints=signatures)
    except InsufficientForecastHistory:
        forecasts = [{} for _ in items]
    for item, forecast in zip(items, forecasts, strict=True):
        baseline = forecast["predictions"]["hurdle"]["size_point_estimate"] if forecast else None
        declared = item["projection"]["declared_count"]
        residual = forecast.get("residual_forecast", {})
        clamped = max(baseline, declared) if baseline is not None else declared
        item.update(history_median=baseline, residual_forecast=residual, clamped_history=clamped,
                    structured_total=residual.get("total_if_fulfilled", clamped),
                    unrestricted_total=residual.get("unrestricted_control", {}).get("total_if_fulfilled", clamped))
    return items


def capture(output: Path) -> None:
    qep, qep_sha = load(QEP / "forecasts.json")
    qep_input, source_digest = load(QEP / "plans.json")
    if source_digest != qep["plan_sha256"]:
        raise ValueError("The archived pythonQEPest declarations have changed.")
    with load_index(QEP / "base.sqlite") as connection:
        index = Index(connection)
        graph = index.graph(index.find(qep["base_sha"]))
        plans = [(plan, add_archived_prerequisites(graph, plan["declared_edges"], plan["planned_paths"]))
                 for plan in qep_input["cases"]]
        items = prepare(index, qep, ".", "archived_pythonqepest", plans)

    click, click_sha = load(CLICK / "forecasts.json")
    if load(CLICK / "capture-receipt.json")[0]["sha256"] != click_sha:
        raise ValueError("The archived Click capture has changed.")
    rename = (NodeOperation("remove", Endpoint.parse(click["rename"][0])),
              NodeOperation("add", Endpoint.parse(click["rename"][1])))
    changes = rename + tuple(map(parse_operation, click["deduced_edges"]))
    plan = {"case_id": "rename", "intent": click["intent"], "planned_paths": [click["anchor"]]}
    with load_index(CLICK / "base.sqlite") as connection:
        items.extend(prepare(Index(connection), click, "src/click", "archived_click", [(plan, changes)]))

    bundle, packet_sha = load(PACKET)
    packet = bundle["packet"]
    fastapi = packet["forecast"]["common"] | {"base_sha": packet["repository"]["base_sha"]}
    by_id = {row["id"]: row for row in packet["request"]["alternatives"]}
    crud = "backend/app/crud.py"
    target = Endpoint(crud, "function", "get_user_by_email")
    plans = []
    for key, name in (("crud-helper", "is_email_in_use"), ("route-helper", "_is_email_in_use")):
        raw = by_id[key]
        helper = Endpoint(raw["anchor"], "function", name)
        plans.append((raw | {"case_id": key}, (NodeOperation("add", helper), Operation("add", helper, "CALLS", target))))
    with load_index(PILOT / "planning-stage-2/fastapi.sqlite") as connection:
        items.extend(prepare(Index(connection), fastapi, fastapi["scope"], "reconstructed_fastapi", plans))
    for item in items:
        residual = item["residual_forecast"]
        print(item["cohort"], item["case_id"], "declared", item["projection"]["declared_count"],
              "history", item["history_median"], "support", residual.get("support"), "combined", item["structured_total"], flush=True)
    write_record(output / "predictions.json", {"schema": "declared-forecast-replay-v1", "cases": items,
                 "archived_sha256": {"archived_pythonqepest": qep_sha, "archived_click": click_sha, "reconstructed_fastapi": packet_sha},
                 "replayed_at": datetime.now(timezone.utc).isoformat()})


def outcome(item: dict, archived: dict) -> tuple[Path, str]:
    key, cohort = item["case_id"], item["cohort"]
    if cohort == "archived_pythonqepest":
        outcomes, _ = load(QEP / "outcomes.json")
        if outcomes["forecast_sha256"] != archived[cohort]:
            raise ValueError("pythonQEPest outcome provenance changed.")
        row = next(row for row in outcomes["outcomes"] if row["case_id"] == key and row["passed"])
        return QEP / row["index"], row["revision"]
    if cohort == "archived_click":
        row, _ = load(CLICK / "implementation.json")
        if row["forecast_sha256"] != archived[cohort]:
            raise ValueError("Click outcome provenance changed.")
        return CLICK / "candidate.sqlite", row["revision"]
    packet, packet_sha = load(PACKET)
    paired, _ = load(FASTAPI / "report.json")
    if packet_sha != archived[cohort] or packet["packet_id"] != paired["planning_packet_id"]:
        raise ValueError("FastAPI outcome provenance changed.")
    return FASTAPI / f"{key}.sqlite", paired["outcomes"][key]["revision"]


def errors(rows: list[dict], method: str, target: str) -> dict:
    values = [abs(row[method] - row[target]) for row in rows if row.get(method) is not None]
    return {"mae": mean(values) if values else None, "cases": len(values)}


def grade(output: Path) -> None:
    predictions, digest = load(output / "predictions.json")
    rows = []
    for item in predictions["cases"]:
        path, sha = outcome(item, predictions["archived_sha256"])
        with load_index(path) as connection:
            index = Index(connection)
            base, child = index.find(item["base_sha"]), index.find(sha)
            recorded = json.loads(child["commit_record"])
            if (sha256(base["graph"].encode()).hexdigest() != item["base_graph_sha256"]
                    or recorded["parents"][:1] != [base["sha"]] or recorded["timestamp"] <= timestamp(item["original_capture"]).timestamp()):
                raise ValueError("The outcome must be the archived direct child of the forecast base.")
            ops = tuple(parse_operation(row["operation"]) for row in item["projection"]["facts"])
            result = score(index.graph(base, item["scope"]), index.graph(child, item["scope"]), ops)
        rows.append(item | result | {"revision": sha, "declared_only": item["projection"]["declared_count"],
                     "residual_estimate": item["residual_forecast"].get("residual_median")})

    cohorts = {}
    for cohort in dict.fromkeys(row["cohort"] for row in rows):
        subset = [row for row in rows if row["cohort"] == cohort]
        supported = [row for row in subset if row["residual_estimate"] is not None]
        cohorts[cohort] = {"cases": len(subset), "projected": sum(row["declared_only"] for row in subset),
                           "fulfilled": sum(row["fulfilled"] for row in subset), "actual": sum(row["total"] for row in subset),
                           "total_mae": {method: errors(subset, method, "total") for method in
                                         ("history_median", "declared_only", "clamped_history", "unrestricted_total", "structured_total")},
                           "residual_supported": {"historical_analogue": errors(supported, "residual_estimate", "residual"),
                                                  "zero": errors([row | {"zero": 0} for row in supported], "zero", "residual")}}
    print(json.dumps(cohorts, indent=2), flush=True)
    write_record(output / "report.json", {"schema": predictions["schema"], "predictions_sha256": digest,
                 "cohorts": cohorts, "cases": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("capture", "grade"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"capture": capture, "grade": grade}[args.phase](args.output.resolve())
