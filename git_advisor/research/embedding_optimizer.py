"""Project graph edits into a fixed embedding space and rank eligible scenarios."""

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from math import dist
from statistics import median_low

import numpy as np

from git_advisor.core.dependency_paths import adjacency
from git_advisor.research.embedding_space import Projection
from git_advisor.core.graph import DIMENSIONS, ENCODER_VERSION, Graph, embed, graph_delta
from git_advisor.research.graph_actions import Endpoint, NodeOperation, delta_footprint, footprint, parse_operation, parse_operations, project, projected_call_cycles, residual_history
from git_advisor.extractors.native_cpp import language as native_language
from git_advisor.research.placement import under
from git_advisor.research.planning import impact_paths, parse_request, record
from git_advisor.research.structure_embedding import coordinates, displacement


REFERENCE_LIMIT = 64
WEIGHT_TOLERANCE = 0.25
DEFAULT_WEIGHTS = {"embedding_distance": 1, "changed_facts": 1, "cross_file_additions": 2, "residual_median": 0}


def materialize(base: Graph, operations: tuple) -> Graph:
    """Apply validated projected edits to an isolated graph using stable hypothetical IDs."""
    graph = Graph(base.nodes.copy(), base.edges.copy(), list(base.diagnostics))
    ids = {Endpoint.node(node): key for key, node in base.nodes.items()}
    edges = [op for op in operations if not isinstance(op, NodeOperation)]
    for op in edges:
        if op.change == "remove":
            del graph.edges[ids[op.source], op.relation, ids[op.target]]
    removed = {ids[op.node] for op in operations if isinstance(op, NodeOperation) and op.change == "remove"}
    if any(source in removed or target in removed for source, _, target in graph.edges):
        raise ValueError("Removing a node also affects an edge outside the projection. Expand the scope or resolve its endpoints.")
    for node_id in removed:
        del graph.nodes[node_id]
    for op in operations:
        if isinstance(op, NodeOperation) and op.change == "add":
            ref = op.node
            encoded = json.dumps([ref.path, ref.kind, ref.name], ensure_ascii=True).encode("ascii")
            key = "scenario:" + sha256(encoded).hexdigest()
            if key in graph.nodes:
                raise ValueError("A hypothetical node ID conflicts with an indexed node.")
            ids[ref] = graph.add_node(key, ref.kind, ref.name, ref.path, 0)
    for op in edges:
        if op.change == "add":
            graph.add_edge(ids[op.source], op.relation, ids[op.target], op.source.path, 0, "scenario-declaration")
    return graph


def objective(index, base, scope: str, base_vector: list[int], value) -> tuple[list, dict, str | None]:
    controls = record(value, set(), ("weights", "target_sha", "target_vector"))
    weights = DEFAULT_WEIGHTS | record(controls.get("weights", {}), set(), tuple(DEFAULT_WEIGHTS))
    if any(type(x) not in (float, int) or not 0 <= x <= 1000 for x in weights.values()) or not any(weights.values()):
        raise ValueError("Use weights from 0 to 1000 and at least one positive weight.")
    if "target_sha" in controls and "target_vector" in controls:
        raise ValueError("Choose one target revision or one target vector.")
    if "target_sha" in controls:
        sha = controls["target_sha"]
        if not isinstance(sha, str) or not sha:
            raise ValueError("Specify an indexed target commit SHA.")
        reference = index.find(sha)
        if reference["sha"] != sha or reference["position"] > base["position"]:
            raise ValueError("Use the full SHA of a target commit at or before the base.")
        graph = index.graph(reference, scope)
        if not graph.nodes:
            raise ValueError("The target commit has no indexed nodes in the requested scope.")
        return embed(graph), weights, sha
    target = controls.get("target_vector", base_vector)
    if (not isinstance(target, list) or len(target) != DIMENSIONS
            or any(type(x) not in (float, int) or not -1.e12 <= x <= 1.e12 for x in target)):
        raise ValueError(f"Provide a finite target vector with {DIMENSIONS} typed-motif coordinates.")
    return target, weights, None if "target_vector" in controls else base["sha"]


def reference_window(index, base, scope: str) -> tuple[list, list]:
    rows = index.connection.execute("SELECT * FROM git_advisor_snapshots WHERE position <= ? ORDER BY position DESC LIMIT ?",
                                    (base["position"], REFERENCE_LIMIT)).fetchall()
    records, samples = [], []
    previous_sha, previous = None, None
    for row in reversed(rows):
        commit = json.loads(row["commit_record"])
        graph = index.graph(row, scope)
        state = coordinates(graph)
        records.append({"sha": commit["sha"], "vector": embed(graph)})
        if previous is not None and commit.get("parents") == [previous_sha]:
            paths = {path for change in json.loads(row["changes"]) for path in (change["path"], change.get("previous_path"))
                     if path and under(path, scope)}
            if paths:
                samples.append((commit["sha"], len(paths), delta_footprint(displacement(previous, state))))
        previous_sha, previous = commit["sha"], state
    return records, samples


def graph_evidence(before: Graph, after: Graph, plan: dict, scope: str) -> dict:
    paths = set(plan["planned_paths"]) | {plan["anchor"]}
    tracked = {node.path for graph in (before, after) for node in graph.nodes.values() if node.kind == "file"}
    links = adjacency(after, tracked) if scope != "." else {}
    boundary = [{"from": path, **asdict(hop)} for path in sorted(paths) if under(path, scope)
                for hop in links.get(path, ()) if not under(hop.target, scope)]
    has_native_path = any(native_language(path) for path in paths)
    return {"unrepresented_paths": sorted(paths - tracked),
            "diagnostics": [item for item in before.diagnostics if item["path"] in paths
                            or (has_native_path and item["kind"] == "native_parser_unavailable")],
            "boundary_dependency_count": len(boundary), "boundary_dependencies": boundary[:12]}


def recommendation(ranking: list[dict], best: list[str], weights: dict) -> dict:
    """Check the preferred score across independent ranges for active objective weights."""
    reasons = []
    gaps = []
    if len(best) != 1:
        reasons.append("no_unique_score_leader")
    elif len(ranking) < 2:
        reasons.append("only_one_projected_plan")
    else:
        leader = ranking[0]
        for other in ranking[1:]:
            terms = [weight * (other["metrics"][name] - leader["metrics"][name])
                     for name, weight in weights.items() if weight]
            gaps.append({"alternative": other["id"], "score_gap": sum(terms),
                         "minimum_gap": sum(term - WEIGHT_TOLERANCE * abs(term) for term in terms)})
        if any(row["minimum_gap"] <= 1.e-9 for row in gaps):
            reasons.append("ranking_sensitive_to_weights")
    for row in ranking:
        evidence = row["graph_evidence"]
        if evidence["unrepresented_paths"] or evidence["diagnostics"] or evidence["boundary_dependency_count"]:
            reasons.append("incomplete_graph_evidence")
            break
    return {"status": "review_required" if reasons else "stable_projection",
            "preferred": best[0] if not reasons else None, "reasons": reasons,
            "weight_tolerance": WEIGHT_TOLERANCE, "score_gaps": gaps}


def simulate(graph: Graph, base_scope: Graph, plan: dict, scope: str, paths: tuple, samples: list, target: list) -> dict:
    result = {"id": plan["id"], "intent": plan["intent"], "status": "ineligible"}
    if not plan.get("declarations"):
        return result | {"reason": "Supply exact graph additions or removals for this alternative."}
    projection = project(graph, parse_operations(plan["declarations"]), scope, paths)
    result["declared_structure"] = projection
    if projection["rejected"] or not projection["facts"]:
        return result | {"reason": "Some graph declarations could not be resolved at the base."}
    operations = tuple(parse_operation(row["operation"]) for row in projection["facts"])
    cycles = projected_call_cycles(graph, operations)
    if cycles:
        return result | {"reason": "The declared changes introduce an indexed call cycle.", "call_cycles": cycles}
    try:
        updated_graph = materialize(graph, operations)
    except ValueError as error:
        return result | {"reason": str(error)}
    updated = updated_graph.scope(scope)
    delta = graph_delta(base_scope, updated)
    cross = sum(edge["relation"] != "CONTAINS" and updated.nodes[edge["source"]].path != updated.nodes[edge["target"]].path
                for edge in delta["added_edges"])
    analogues = [(sha, facts) for sha, files, facts in samples if files <= len(plan["planned_paths"])]
    forecast = residual_history(footprint(operations), analogues)
    sizes = [sum(facts.values()) for _, facts in analogues]
    prior = {"support": len(sizes), "median_observed_total": median_low(sizes),
             "observed_range": [min(sizes), max(sizes)]} if len(sizes) >= 3 else {"support": len(sizes)}
    tracked = {node.path for node in updated.nodes.values() if node.kind == "file"}
    vector = embed(updated)
    return result | {"status": "projected", "vector": vector, "exact_delta": delta, "forecast": forecast,
                     "scope_size_prior": prior, "graph_evidence": graph_evidence(graph, updated_graph, plan, scope),
                     "review_paths": impact_paths(plan, tracked, adjacency(updated, tracked)),
                     "metrics": {"embedding_distance": dist(vector, target),
                                 "changed_facts": len(coordinates(base_scope) ^ coordinates(updated)),
                                 "cross_file_additions": cross, "residual_median": forecast.get("residual_median")}}


def optimize(index, data, controls=None) -> dict:
    request, base = parse_request(data, index)
    scope, sha = request["scope"], base["sha"]
    graph = index.graph(base)
    base_scope = graph.scope(scope)
    if not base_scope.nodes:
        raise ValueError("The base has no indexed graph within this scope.")
    base_vector = embed(base_scope)
    target, weights, target_sha = objective(index, base, scope, base_vector, {} if controls is None else controls)
    reference, samples = reference_window(index, base, scope)
    projection = Projection.fit(np.asarray([row["vector"] for row in reference], dtype=float), 3)
    paths = tuple(index.settings().get("paths", ()))
    alternatives = [simulate(graph, base_scope, plan, scope, paths, samples, target) for plan in request["alternatives"]]
    eligible = [row for row in alternatives if row["status"] == "projected"]
    incomplete = any(weights["residual_median"] and row["metrics"]["residual_median"] is None for row in eligible)
    for row in eligible:
        row["xyz"] = projection.transform(np.asarray(row["vector"])).tolist()
        row["objective_score"] = (None if incomplete else sum(weight * row["metrics"][name]
                                  for name, weight in weights.items() if weight))
    ranking = [] if incomplete else sorted(eligible, key=lambda row: (row["objective_score"], row["id"]))
    best = [row["id"] for row in ranking if row["objective_score"] == ranking[0]["objective_score"]] if ranking else []
    status = ("insufficient_history_for_objective" if incomplete else "no_eligible_scenarios" if not eligible else
              "tied" if len(best) > 1 else "ranked")
    return {"schema": "embedding-optimization-v1", "encoder": ENCODER_VERSION, "request": request,
            "base_graph_sha256": sha256(base["graph"].encode()).hexdigest(), "status": status,
            "best": best, "ranking": [row["id"] for row in ranking], "weights": weights,
            "recommendation": recommendation(ranking, best, weights),
            "base": {"sha": sha, "vector": base_vector, "xyz": projection.transform(np.asarray(base_vector)).tolist()},
            "target": {"sha": target_sha, "vector": target, "xyz": projection.transform(np.asarray(target)).tolist()},
            "projection": {"method": "pca", "reference_shas": [row["sha"] for row in reference],
                           "center": projection.center.tolist(), "axes": projection.axes.tolist(),
                           "explained_variance": list(projection.explained)},
            "historical_transitions": len(samples), "alternatives": alternatives}
