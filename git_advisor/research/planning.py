"""Compare alternatives on a frozen project snapshot and record a pre-edit decision."""

from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from git_advisor.core.dependency_paths import adjacency, distances_and_paths
from git_advisor.research.graph_actions import footprint, parse_operation, parse_operations, project, projected_call_cycles
from git_advisor.research.jepa_data import index_identity
from git_advisor.research.placement import planned_file_paths, required_text, under
from git_advisor.research.reuse import ReusePlan, shortlist
from git_advisor.core.source import reuse_catalog


SCHEMA = """
CREATE TABLE IF NOT EXISTS packets (id TEXT PRIMARY KEY, body BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS decisions (packet_id TEXT PRIMARY KEY, body BLOB NOT NULL);
"""
FOCUS = {"both", "dependent", "dependency"}
MAX_IMPACT = 8


def record(value, required: set[str], optional: tuple[str, ...] = ()) -> dict:
    if not isinstance(value, dict) or required - value.keys() or value.keys() - required - set(optional):
        raise ValueError("Expected fields " + ", ".join(sorted(required)) + ".")
    return value


def text_list(value, description: str) -> list[str]:
    if not isinstance(value, list) or not 1 <= len(value) <= 12:
        raise ValueError(f"Enter 1 to 12 {description}.")
    return [required_text(item, description) for item in value]


def parse_request(data, index) -> tuple[dict, object]:
    data = record(data, {"base_sha", "task", "alternatives"}, ("scope",))
    revision = required_text(data["base_sha"], "the full base commit SHA")
    base = index.find(revision)
    if base["sha"] != revision:
        raise ValueError("Use the full SHA of the indexed base commit.")
    scope = required_text(data.get("scope", "."), "a forecast scope")
    if scope != ".":
        scope = planned_file_paths([scope])[0]
    raw = record(data["task"], {"id", "intent", "acceptance_checks"})
    task = {"id": required_text(raw["id"], "a task ID"), "intent": required_text(raw["intent"], "a task description"),
            "acceptance_checks": text_list(raw["acceptance_checks"], "acceptance checks")}
    if not isinstance(data["alternatives"], list) or not 2 <= len(data["alternatives"]) <= 4:
        raise ValueError("Provide two to four alternatives for the same task.")
    plans = []
    for raw in data["alternatives"]:
        raw = record(raw, {"id", "intent", "anchor", "planned_paths", "focus"}, ("reuse", "declarations"))
        key = required_text(raw["id"], "an alternative ID")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", key):
            raise ValueError("Use alternative IDs of up to 32 letters, digits, underscores or hyphens.")
        focus = raw["focus"]
        if not isinstance(focus, str) or focus not in FOCUS:
            raise ValueError("Choose caller-side, dependency-side, or both for impact review.")
        intent = required_text(raw["intent"], "an alternative description")
        anchor = planned_file_paths([raw["anchor"]])[0]
        paths = planned_file_paths(raw["planned_paths"])
        if not paths:
            raise ValueError("Declare at least one edited file for each alternative.")
        reuse = None
        if raw.get("reuse") is not None:
            arguments = record(raw["reuse"], {"intent", "positional"}, ("keywords", "return_shape"))
            reuse = asdict(ReusePlan.from_record(arguments | {"revision": revision, "anchor": anchor}))
            reuse["keywords"] = list(reuse["keywords"])
            del reuse["revision"], reuse["anchor"]
        plan = {"id": key, "intent": intent, "anchor": anchor, "planned_paths": paths, "focus": focus, "reuse": reuse}
        if "declarations" in raw:
            plan["declarations"] = [asdict(operation) for operation in parse_operations(raw["declarations"])]
        plans.append(plan)
    if len({plan["id"] for plan in plans}) != len(plans):
        raise ValueError("Use a distinct ID for each alternative.")
    return {"base_sha": revision, "scope": scope, "task": task, "alternatives": plans}, base


def impact_paths(plan: dict, tracked: set[str], links: dict) -> dict:
    root = plan["anchor"]
    if root not in tracked:
        return {"status": "anchor_unavailable", "modules": []}
    anchors = (root,)
    distances, witnesses = distances_and_paths(links, anchors, max_hops=3)
    directional = {side: distances_and_paths(links, anchors, direction=side, max_hops=3) for side in
                   ("dependent", "dependency")}
    focus = plan["focus"]
    preferred, preferred_witnesses = directional.get(focus, (distances, witnesses))
    additional = set(distances) - set(plan["planned_paths"]) - {root}
    ranked = sorted(additional, key=lambda path: (path not in preferred, preferred.get(path, distances[path]), path))
    modules = []
    for path in ranked[:MAX_IMPACT]:
        chain = preferred_witnesses if path in preferred else witnesses
        cursor, trail = path, []
        while cursor in chain:
            previous, hop = chain[cursor]
            trail.append({"from": previous, **asdict(hop)})
            cursor = previous
        sides = [side for side, (reached, _) in directional.items() if path in reached]
        modules.append({"path": path, "hops": len(trail), "sides": sides, "evidence": trail[::-1]})
    return {"status": "available", "method": "directed paths through the pinned graph", "reachable": len(additional),
            "max_hops": 3, "modules": modules}


def forecast_alternatives(index, request: dict, opened: str, footprints: dict) -> tuple[dict, dict]:
    entries = [{"case_id": plan["id"], "base_sha": request["base_sha"], "kind": "plan",
                "source": request["task"]["id"], "available_at": opened,
                "intent": plan["intent"], "planned_paths": plan["planned_paths"]} for plan in request["alternatives"]]
    try:
        from git_advisor.research.project_space import EmptyProjectSpace
        from git_advisor.research.prospective import InsufficientForecastHistory, forecast_many
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        return {"status": "unavailable", "reason": "Install the predictor dependencies to estimate edit size."}, {}
    try:
        forecasts = forecast_many(index, entries, request["scope"], 3, None, revision=request["base_sha"], footprints=footprints)
    except (InsufficientForecastHistory, EmptyProjectSpace) as error:
        return {"status": "unavailable", "reason": str(error)}, {}
    common_fields = ("schema", "captured_at", "index", "base_graph_sha256", "scope", "depth", "groups", "assignment",
                     "training_transitions", "training_movers")
    common = {field: forecasts[0][field] for field in common_fields}
    return {"status": "available", "basis": "Historical graph changes and plan text. Use declared edits and call paths to review the concrete plan.",
            "common": common}, {
        row["request"]["case_id"]: {key: value for key, value in row.items() if key not in common} for row in forecasts}


def compare(index, data, reuse_examples: list[dict]) -> dict:
    request, base = parse_request(data, index)
    opened = datetime.now(timezone.utc).isoformat()
    graph = index.graph(base)
    settings = index.settings()
    tracked = {node.path for node in graph.nodes.values() if node.kind == "file"}
    links = adjacency(graph, tracked)
    source = settings.get("source_name", settings.get("git_dir"))
    identity = index_identity(index)
    catalog, catalog_error = None, None
    if any(plan["reuse"] is not None for plan in request["alternatives"]):
        try:
            catalog = reuse_catalog(index, base["sha"], settings)
        except (OSError, ValueError) as error:
            catalog_error = str(error)
    projections = {plan["id"]: project(graph, parse_operations(plan["declarations"]), request["scope"], tuple(identity["paths"]))
                   for plan in request["alternatives"] if plan.get("declarations")}
    operations = {key: tuple(parse_operation(row["operation"]) for row in projection["facts"])
                  for key, projection in projections.items() if projection["facts"]}
    footprints = {key: footprint(facts) for key, facts in operations.items()}
    forecast, outcomes = forecast_alternatives(index, request, opened, footprints)
    alternatives = []
    for plan in request["alternatives"]:
        reuse = {"status": "not_requested"}
        if plan["reuse"] is not None:
            if catalog is None:
                reuse = {"status": "unavailable", "reason": catalog_error}
            else:
                try:
                    invocation = ReusePlan.from_record(plan["reuse"] | {"anchor": plan["anchor"], "revision": base["sha"]})
                    reuse = {"status": "available", "evidence": shortlist(invocation, catalog, graph, source, base["sha"], reuse_examples)}
                except ValueError as error:
                    reuse = {"status": "unavailable", "reason": str(error)}
        paths = [{"path": path, "status": "indexed" if path in tracked else "absent_at_base"
                  if not identity["paths"] or any(under(path, prefix) for prefix in identity["paths"]) else "outside_index"}
                 for path in plan["planned_paths"]]
        alternatives.append({"id": plan["id"], "declared_paths": paths, "reuse": reuse,
                             "impact": impact_paths(plan, tracked, links), "forecast": outcomes.get(plan["id"])})
        if plan["id"] in projections:
            alternatives[-1]["declared_structure"] = projections[plan["id"]]
            cycles = projected_call_cycles(graph, operations.get(plan["id"], ()))
            if cycles:
                alternatives[-1]["projected_call_cycles"] = cycles
    return {"schema": "planning-evidence-v1", "captured_at": datetime.now(timezone.utc).isoformat(),
            "repository": {"source": source, "base_sha": base["sha"], "index": identity,
                           "base_graph_sha256": sha256(base["graph"].encode()).hexdigest(),
                           "diagnostic_count": len(graph.diagnostics), "diagnostics": graph.diagnostics[:8]},
            "request": request, "forecast": forecast, "alternatives": alternatives}


class PlanningLog:
    def __init__(self, path: Path):
        self.path = path

    def save(self, packet: dict) -> dict:
        data = packet_bytes(packet)
        packet_id = sha256(data).hexdigest()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection:
            connection.executescript(SCHEMA)
            with connection:
                connection.execute("INSERT OR IGNORE INTO packets VALUES (?, ?)", (packet_id, data))
        return {"packet_id": packet_id, "packet": packet, "decision": None}

    def open(self, packet_id: str, *, write: bool = False) -> sqlite3.Connection:
        if not isinstance(packet_id, str) or not re.fullmatch(r"[0-9a-f]{64}", packet_id) or not self.path.is_file():
            raise ValueError("Unknown planning packet.")
        return sqlite3.connect(self.path.resolve().as_uri() + ("?mode=rw" if write else "?mode=ro"), uri=True)

    @staticmethod
    def stored(connection: sqlite3.Connection, packet_id: str) -> tuple[dict, dict | None]:
        row = connection.execute("SELECT body FROM packets WHERE id = ?", (packet_id,)).fetchone()
        if row is None or sha256(row[0]).hexdigest() != packet_id:
            raise ValueError("Unknown or altered planning packet.")
        decision = connection.execute("SELECT body FROM decisions WHERE packet_id = ?", (packet_id,)).fetchone()
        return json.loads(row[0]), json.loads(decision[0]) if decision else None

    def read(self, packet_id: str) -> dict:
        with closing(self.open(packet_id)) as connection:
            packet, decision = self.stored(connection, packet_id)
        return {"packet_id": packet_id, "packet": packet, "decision": decision}

    def decide(self, data) -> dict:
        data = record(data, {"packet_id", "choice", "rationale", "next_checks"}, ("author",))
        choice = data["choice"]
        decision = {"choice": choice, "rationale": required_text(data["rationale"], "the decision rationale"),
                    "next_checks": text_list(data["next_checks"], "next checks"),
                    "author": required_text(data.get("author", "viewer"), "the decision author")}
        packet_id = data["packet_id"]
        with closing(self.open(packet_id, write=True)) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                packet, existing = self.stored(connection, packet_id)
                if choice is not None and (not isinstance(choice, str) or choice not in {row["id"] for row in packet["alternatives"]}):
                    raise ValueError("Choose an alternative from this packet or defer the decision.")
                if existing is not None:
                    if any(existing[key] != value for key, value in decision.items()):
                        raise ValueError("This packet already has a recorded decision. Compare again to make a new choice.")
                    return existing
                decision.update(schema="planning-decision-v1", packet_id=packet_id, base_sha=packet["request"]["base_sha"],
                                recorded_at=datetime.now(timezone.utc).isoformat())
                connection.execute("INSERT INTO decisions VALUES (?, ?)", (packet_id, json.dumps(decision)))
        return decision


def packet_bytes(packet: dict) -> bytes:
    return json.dumps(packet, sort_keys=True, allow_nan=False).encode("utf-8")
