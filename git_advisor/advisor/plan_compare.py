"""Compact planning comparison used by `advise --ollama-model` (research-free product core)."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import re

from git_advisor.core.dependency_paths import adjacency, distances_and_paths
from git_advisor.core.index import index_identity
from git_advisor.domain.normalization import required_text

FOCUS = {"both", "dependent", "dependency"}
MAX_IMPACT = 8


def _record(value, required: set[str], optional: tuple[str, ...] = ()) -> dict:
    if not isinstance(value, dict) or required - value.keys() or value.keys() - required - set(optional):
        raise ValueError("Expected fields " + ", ".join(sorted(required)) + ".")
    return value


def _text_list(value, description: str) -> list[str]:
    if not isinstance(value, list) or not 1 <= len(value) <= 12:
        raise ValueError(f"Enter 1 to 12 {description}.")
    return [required_text(item, description) for item in value]


def parse_request(data: dict, index) -> tuple[dict, dict]:
    data = _record(data, {"base_sha", "task", "alternatives"}, ("scope",))
    revision = required_text(data["base_sha"], "the full base commit SHA")
    base = index.find(revision)
    if base["sha"] != revision:
        raise ValueError("Use the full SHA of the indexed base commit.")
    scope = required_text(data.get("scope", "."), "a forecast scope").replace("\\", "/")
    raw = _record(data["task"], {"id", "intent", "acceptance_checks"})
    task = {"id": required_text(raw["id"], "a task ID"), "intent": required_text(raw["intent"], "a task description"),
            "acceptance_checks": _text_list(raw["acceptance_checks"], "acceptance checks")}
    if not isinstance(data["alternatives"], list) or not 2 <= len(data["alternatives"]) <= 4:
        raise ValueError("Provide two to four alternatives for the same task.")
    plans = []
    for raw in data["alternatives"]:
        raw = _record(raw, {"id", "intent", "anchor", "planned_paths", "focus"}, ("reuse", "declarations"))
        key = required_text(raw["id"], "an alternative ID")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", key):
            raise ValueError("Use alternative IDs of up to 32 letters, digits, underscores or hyphens.")
        focus = raw["focus"]
        if focus not in FOCUS:
            raise ValueError("Choose caller-side, dependency-side, or both for impact review.")
        plans.append({"id": key, "intent": required_text(raw["intent"], "an alternative description"),
                      "anchor": required_text(raw["anchor"], "an anchor path").replace("\\", "/"),
                      "planned_paths": [required_text(path, "a planned file path").replace("\\", "/") for path in raw["planned_paths"]],
                      "focus": focus, "reuse": raw.get("reuse"), "declarations": raw.get("declarations")})
    if len({plan["id"] for plan in plans}) != len(plans):
        raise ValueError("Use a distinct ID for each alternative.")
    return {"base_sha": revision, "scope": scope, "task": task, "alternatives": plans}, base


def _impact_paths(plan: dict, tracked: set[str], links: dict) -> dict:
    root = plan["anchor"]
    if root not in tracked:
        return {"status": "anchor_unavailable", "modules": []}
    anchors = (root,)
    distances, witnesses = distances_and_paths(links, anchors, max_hops=3)
    directional = {side: distances_and_paths(links, anchors, direction=side, max_hops=3) for side in ("dependent", "dependency")}
    preferred, preferred_witnesses = directional.get(plan["focus"], (distances, witnesses))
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


def compare(index, data: dict, reuse_examples: list | None = None) -> dict:
    request, base = parse_request(data, index)
    graph = index.graph(base)
    settings = index.settings()
    tracked = {node.path for node in graph.nodes.values() if node.kind == "file"}
    links = adjacency(graph, tracked)
    identity = index_identity(index)
    source = settings.get("source_name", settings.get("git_dir"))
    alternatives = []
    for plan in request["alternatives"]:
        reuse = {"status": "unavailable", "reason": "Reuse planning was retired with the research layer."} if plan.get("reuse") else {"status": "not_requested"}
        paths = [{"path": path, "status": "indexed" if path in tracked else "absent_at_base"}
                 for path in plan["planned_paths"]]
        alternatives.append({"id": plan["id"], "declared_paths": paths, "reuse": reuse,
                             "impact": _impact_paths(plan, tracked, links), "forecast": None})
    return {"schema": "planning-evidence-v1", "captured_at": datetime.now(timezone.utc).isoformat(),
            "repository": {"source": source, "base_sha": base["sha"], "index": identity,
                           "base_graph_sha256": sha256(base["graph"].encode()).hexdigest(),
                           "diagnostic_count": len(graph.diagnostics), "diagnostics": graph.diagnostics[:8]},
            "request": request, "forecast": {"status": "unavailable", "reason": "Forecast research layer archived."},
            "alternatives": alternatives}
