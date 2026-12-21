"""Predict where exact graph movement is concentrated in a fixed e-means map."""

from collections import Counter
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import PurePosixPath

import numpy as np

from git_advisor.research.direction import action_tag
from git_advisor.core.graph import embed
from git_advisor.research.graph_actions import delta_footprint
from git_advisor.research.impact_hurdle import fit_hurdle
from git_advisor.core.index import Index
from git_advisor.research.transition_model import features, fit
from git_advisor.research.records import Action, index_identity
from git_advisor.research.placement import planned_file_paths, under
from git_advisor.research.project_clusters import cluster
from git_advisor.research.project_space import build, group_directory, group_path, unit
from git_advisor.research.structure_benchmark import collect
from git_advisor.research.structure_embedding import Coordinate, coordinates, displacement
from git_advisor.research.structure_forecast import apply, subject_terms


VERSION = "bubble-forecast-v1"


@dataclass(frozen=True)
class BubbleMap:
    space: dict
    clustering: dict
    groups: list[dict]

    def group_for_node(self, coordinate: Coordinate) -> int:
        _, _, kind, _, path = coordinate
        return self.group_for_path(kind, path)

    def group_for_path(self, kind: str, path: str) -> int:
        assignment = self.clustering["assignment"]
        doc = assignment.get(f"doc:{path}")
        if kind == "file" and doc is not None:
            return doc
        scope, depth = self.space["scope"], self.space["depth"]
        directory = group_directory(path, scope, depth) if kind == "module" else group_path(path, scope, depth)
        group = assignment.get(f"module:{directory}")
        # An unseen subdirectory may inherit a mapped parent below the scope.
        # A new top-level module stays outside the map.
        while group is None and directory not in (scope, "."):
            directory = str(PurePosixPath(directory).parent)
            if directory not in (scope, "."):
                group = assignment.get(f"module:{directory}")
        return group or 0

    def locations(self, state: set[Coordinate]) -> dict[str, int]:
        groups = {}
        locations = {}
        for key in state:
            if key[0] == "node":
                location = key[2], key[4]
                if location not in groups:
                    groups[location] = self.group_for_path(*location)
                locations[key[1]] = groups[location]
        return locations

    def groups_for_fact(self, key: Coordinate, locations: dict[str, int]) -> set[int]:
        if key[0] == "node":
            return {self.group_for_node(key)}
        _, source, _, target = key
        return {locations.get(source, 0), locations.get(target, 0)}

    def occupancy(self, state: set[Coordinate], locations: dict[str, int]) -> np.ndarray:
        counts = np.zeros((2, len(self.groups)))
        for key in state:
            if key[0] == "node":
                counts[0, locations[key[1]]] += 1
            else:
                self.add(counts[1], key, locations)
        return unit(np.log1p(counts).ravel())

    def movement(self, delta: dict[Coordinate, int], before: dict[str, int], after: dict[str, int]) -> np.ndarray:
        counts = np.zeros((2, len(self.groups)))
        for key, sign in delta.items():
            self.add(counts[0 if sign > 0 else 1], key, after if sign > 0 else before)
        return counts

    def add(self, counts: np.ndarray, key: Coordinate, locations: dict[str, int]) -> None:
        groups = self.groups_for_fact(key, locations)
        weight = 1 / len(groups)
        for group in groups:
            counts[group] += weight


def build_map(index: Index, revision: str, scope: str, depth: int, count: int | None,
              *, paths_only: bool = False) -> BubbleMap:
    space = build(index, revision, scope, depth, paths_only=paths_only)
    clustering = cluster(space, count)
    members = {group["id"]: [] for group in clustering["groups"]}
    for entity in space["entities"]:
        members[clustering["assignment"][entity["id"]]].append(entity)
    entities = {entity["id"]: entity for entity in space["entities"]}
    groups = [{"id": 0, "label": "Outside mapped groups", "xyz": None, "representatives": []}]
    for group in clustering["groups"]:
        selected = members[group["id"]]
        groups.append({"id": group["id"], "label": group["label"],
                       "xyz": np.mean([entity["xyz"] for entity in selected], axis=0).tolist(),
                       "representatives": [entities[key]["path"] for key in group["representatives"]]})
    return BubbleMap(space, clustering, groups)


@dataclass(frozen=True)
class Sample:
    commit: dict
    parent: str
    motifs: np.ndarray
    occupancy: np.ndarray
    counts: np.ndarray
    fact_types: Counter | None = None
    changed_files: frozenset[str] = frozenset()


def samples(index: Index, region: BubbleMap, through: str | None,
            *, with_types: bool = False) -> tuple[list[Sample], set[Coordinate]]:
    scope = region.space["scope"]
    first, steps = collect(index, scope, through)
    first_graph = index.graph(index.find(first["sha"]), scope)
    state = coordinates(first_graph)
    motifs = np.asarray(embed(first_graph))
    previous = first["sha"]
    locations = region.locations(state)
    occupancy = region.occupancy(state, locations)
    output = []
    for step in steps:
        before = occupancy
        if step.exact:
            apply(state, step.exact)
            updated = region.locations(state)
            counts = region.movement(step.exact, locations, updated)
            locations = updated
            occupancy = region.occupancy(state, locations)
        else:
            counts = np.zeros((2, len(region.groups)))
        output.append(Sample(step.commit, previous, motifs, before, counts,
                             delta_footprint(step.exact) if with_types else None,
                             frozenset(step.files) if with_types else frozenset()))
        motifs = motifs + step.motifs
        previous = step.commit["sha"]
    return output, state


def recorded_action(commit: dict) -> Action:
    label, _ = action_tag(commit)
    return Action(label, " ".join(sorted(subject_terms(commit["subject"]))))


def group_features(motifs: list[int] | np.ndarray, occupancy: np.ndarray, action: Action) -> tuple[np.ndarray, np.ndarray]:
    base = features(motifs, action)
    return base, np.concatenate((base, occupancy))


@dataclass(frozen=True)
class BubblePredictor:
    prior: np.ndarray
    weights_plain: np.ndarray
    weights_grouped: np.ndarray
    moving: int

    def scores(self, inputs: tuple[np.ndarray, np.ndarray]) -> dict[str, np.ndarray]:
        return {"frequency": self.prior, "motifs": self.prior + inputs[0] @ self.weights_plain,
                "grouped": self.prior + inputs[1] @ self.weights_grouped}


def group_targets(rows: list[Sample]) -> np.ndarray:
    totals = np.array([row.counts.sum() for row in rows])
    fractions = np.stack([row.counts.ravel() for row in rows]) / totals[:, None]
    return np.column_stack((fractions, np.log1p(totals)))


def train(rows: list[Sample]) -> BubblePredictor:
    active = [row for row in rows if row.counts.any()]
    if not active:
        raise ValueError("The selected history has no exact graph movement to train a group forecast.")
    plain, augmented = zip(*(group_features(row.motifs, row.occupancy, recorded_action(row.commit))
                              for row in active), strict=True)
    targets = group_targets(active)
    prior = targets.mean(axis=0)
    return BubblePredictor(prior, fit(np.stack(plain), targets - prior, 1.0),
                           fit(np.stack(augmented), targets - prior, 1.0), len(active))


def shares(values: np.ndarray) -> np.ndarray:
    positive = np.maximum(values.reshape(2, -1), 0)
    total = positive.sum()
    return positive / total if total else positive


def leaders(weights: np.ndarray) -> list[int]:
    return np.flatnonzero(np.isclose(weights, weights.max(), rtol=0, atol=1e-9)).tolist() if weights.any() else []


def ranked(region: BubbleMap, movement: np.ndarray) -> list[dict]:
    mass = movement.sum(axis=0)
    return [group | {"share": float(mass[group["id"]]), "addition_share": float(movement[0, group["id"]]),
                     "removal_share": float(movement[1, group["id"]])}
            for group in sorted(region.groups, key=lambda group: (-mass[group["id"]], group["id"]))]


def planned_path_evidence(region: BubbleMap, paths: list[str], indexed_paths: list[str]) -> list[dict]:
    evidence = []
    for path in paths:
        in_scope = under(path, region.space["scope"]) and (not indexed_paths or any(under(path, p) for p in indexed_paths))
        group = region.group_for_path("file", path) if in_scope else None
        evidence.append({"path": path, "group": group,
                         "status": "outside_scope" if group is None else "outside_map" if group == 0 else "mapped"})
    return evidence


def uncertainty(rows: list[Sample], intent: str, *, hurdle=None) -> dict:
    if hurdle is None:
        hurdle = fit_hurdle([row.commit["subject"] for row in rows], np.stack([row.counts for row in rows]))
    result = hurdle.predict(intent)
    for head in ("movement", "impact"):
        result[head + "_references"] = [rows[i].commit["sha"] for i in result.pop(head + "_reference_positions")]
    return result


def forecast(index: Index, revision: str | None, scope: str, depth: int, count: int | None, action: Action,
             *, paths: tuple[str, ...] = ()) -> dict:
    base = index.find(revision)
    region = build_map(index, base["sha"], scope, depth, count)
    rows, state = samples(index, region, base["sha"])
    model = train(rows)
    locations = region.locations(state)
    motifs = embed(index.graph(base, region.space["scope"]))
    values = model.scores(group_features(motifs, region.occupancy(state, locations), action))
    expected = shares(values["grouped"][:-1])
    forecast_groups = ranked(region, expected)
    best = leaders(expected.sum(axis=0))
    observed = None
    successor = index.connection.execute(
        "SELECT * FROM git_advisor_snapshots WHERE position = ?", (base["position"] + 1,)
    ).fetchone()
    if successor is not None:
        record = json.loads(successor["commit_record"])
        if record["parents"][:1] == [base["sha"]]:
            after = coordinates(index.graph(successor, region.space["scope"]))
            counts = region.movement(displacement(state, after), locations, region.locations(after))
            measured = shares(counts)
            actual = leaders(measured.sum(axis=0))
            observed = {"revision": record["sha"], "subject": record["subject"], "changed_facts": int(counts.sum()),
                        "groups": ranked(region, measured), "leaders": actual,
                        "hit": best[0] in actual if best and actual else None,
                        "share_error": float(np.abs(expected.sum(axis=0) - measured.sum(axis=0)).sum() / 2) if actual else None}

    training = {"transitions": len(rows), "moving": model.moving, "through": base["sha"]}
    hurdle = uncertainty(rows, action.intent)
    path_evidence = planned_path_evidence(region, planned_file_paths(list(paths)), index_identity(index)["paths"])
    comparisons = {kind: leaders(shares(scores[:-1]).sum(axis=0)) for kind, scores in values.items() if kind != "grouped"}
    context = {"instruction": "Review the likely impact regions. Cite module paths and account for outside-map movement. "
                              "Shares estimate how changed graph facts are distributed conditional on a structural change.",
               "revision": base["sha"], "scope": region.space["scope"], "action": action.label, "intent": action.intent,
               "training": training, "groups": forecast_groups, "baseline_leaders": comparisons,
               "hurdle": hurdle, "planned_path_evidence": path_evidence}
    return {"schema": VERSION, "revision": base["sha"], "scope": region.space["scope"], "depth": depth,
            "clustering": region.clustering, "training": training, "intent": action.intent, "action": action.label,
            "estimated_facts": float(np.expm1(max(0, values["grouped"][-1]))),
            "groups": forecast_groups, "leaders": best, "baseline_leaders": comparisons,
            "observed": observed, "hurdle": hurdle, "planned_path_evidence": path_evidence, "llm_review": context}


def benchmark(index: Index, scope: str, depth: int, count: int | None, initial: float) -> dict:
    if not isfinite(initial) or not 0 < initial < 1:
        raise ValueError("The initial training fraction must be between zero and one.")
    shas = [row["sha"] for row in index.connection.execute("SELECT sha FROM git_advisor_snapshots ORDER BY position")]
    if len(shas) < 3:
        raise ValueError("A group benchmark needs at least three snapshots.")
    cutoff = max(1, min(len(shas) - 2, int((len(shas) - 1) * initial)))
    region = build_map(index, shas[cutoff], scope, depth, count)
    rows, _ = samples(index, region, None)
    model = train(rows[:cutoff])
    results = []
    for row in rows[cutoff:]:
        if not row.counts.any():
            continue
        measured = shares(row.counts).sum(axis=0)
        actual = leaders(measured)
        inputs = group_features(row.motifs, row.occupancy, recorded_action(row.commit))
        predictions = {}
        for kind, values in model.scores(inputs).items():
            expected = shares(values[:-1]).sum(axis=0)
            best = leaders(expected)
            predictions[kind] = {"group": best[0] if best else None, "hit": bool(best and best[0] in actual),
                                 "share_error": float(np.abs(expected - measured).sum() / 2)}
        results.append({"revision": row.commit["sha"], "parent": row.parent, "subject": row.commit["subject"],
                        "observed": actual, "shares": measured.tolist(), "methods": predictions})
    metrics = {}
    for kind in ("frequency", "motifs", "grouped"):
        scored = [trial["methods"][kind] for trial in results]
        inside = [trial["methods"][kind] for trial in results if 0 not in trial["observed"]]
        metrics[kind] = {"hits": sum(row["hit"] for row in scored), "inside_hits": sum(row["hit"] for row in inside),
                         "mean_share_error": float(np.mean([row["share_error"] for row in scored])) if scored else None}
    return {"schema": VERSION, "map_revision": shas[cutoff], "through": shas[-1], "scope": region.space["scope"],
            "groups": region.groups, "requested_clusters": region.clustering["k"], "training": cutoff,
            "training_moving": model.moving, "test_transitions": len(rows) - cutoff,
            "moving": len(results), "inside": sum(0 not in trial["observed"] for trial in results),
            "methods": metrics, "trials": results}
