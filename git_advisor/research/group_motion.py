"""Measure changes to fixed e-means groups and evaluate them as forecast inputs."""

from collections import Counter
from dataclasses import dataclass
import json
from math import isfinite
from statistics import mean

import numpy as np

from git_advisor.research.bubble_forecast import BubbleMap, build_map, group_features, group_targets, leaders, recorded_action, samples, shares, train
from git_advisor.core.index import Index
from git_advisor.research.transition_model import fit
from git_advisor.research.project_space import EmptyProjectSpace, build_snapshot


VERSION = "group-motion-v1"
HALF_LIFE = 8
DECAY = 2 ** (-1 / HALF_LIFE)
MOTION_COMPONENTS = {
    "retained_centroid": (0, 1, 2, 3),
    "individual_motion": (4,),
    "membership_turnover": (5, 6),
}


@dataclass(frozen=True)
class Member:
    group: int
    vector: np.ndarray


def members(index: Index, row, region: BubbleMap) -> dict[str, Member]:
    reference = region.space
    try:
        space = (reference if row["sha"] == reference["revision"] else
                 build_snapshot(index, row, reference["scope"], reference["depth"], paths_only=True, encoding=reference))
    except EmptyProjectSpace:
        return {}
    lineages = json.loads(row["lineages"])
    result = {}
    for entity in space["entities"]:
        path, kind = entity["path"], entity["kind"]
        identity = entity["id"] if kind == "module" else f"doc:{lineages.get(path, path)}"
        group = region.group_for_path("file" if kind == "document" else kind, path)
        result[identity] = Member(group, np.asarray(entity["vector"]))
    return result


def partition(state: dict[str, Member], count: int) -> list[dict[str, np.ndarray]]:
    groups = [{} for _ in range(count)]
    for identity, member in state.items():
        groups[member.group][identity] = member.vector
    return groups


def measure(before, after, count: int, projection: dict, include_vectors: bool = False) -> tuple[list, list, np.ndarray]:
    """Separate whole-centroid motion from changes in members present at both revisions."""
    center, axes = np.asarray(projection["center"]), np.asarray(projection["axes"])
    previous = partition({} if before is None else before, count)
    current = partition(after, count)
    features = np.zeros((count, 7))
    records = []
    for group, (old, new) in enumerate(zip(previous, current, strict=True)):
        keys = sorted(old.keys() & new.keys())
        centroid = np.mean(list(new.values()), axis=0) if new else None
        shift = centroid - np.mean(list(old.values()), axis=0) if old and new else None
        delta = np.stack([new[key] - old[key] for key in keys]) if keys else None
        shared = delta.mean(axis=0) if delta is not None else None
        distance = float(np.linalg.norm(shared)) if shared is not None else None
        mean_member = float(np.linalg.norm(delta, axis=1).mean()) if delta is not None else None
        entered = len(new) - len(keys) if before is not None else 0
        left = len(old) - len(keys) if before is not None else 0
        if shared is not None:
            features[group, :3] = axes @ shared
            features[group, 3:5] = distance, mean_member
        population = max(len(old), len(new), 1)
        features[group, 5:] = entered / population, left / population
        record = {"id": group, "members": len(new), "retained": len(keys), "entered": entered, "left": left,
                  "xyz": ((centroid - center) @ axes.T).tolist() if centroid is not None else None,
                  "centroid_shift": float(np.linalg.norm(shift)) if shift is not None else None,
                  "shared_shift": distance, "mean_member_shift": mean_member}
        if include_vectors:
            if shift is not None and shift.any():
                record["centroid_delta"] = shift.tolist()
            if shared is not None and shared.any():
                record["shared_delta"] = shared.tolist()
        records.append(record)
    transfers = Counter((before[key].group, after[key].group) for key in before.keys() & after.keys()
                        if before[key].group != after[key].group) if before is not None else Counter()
    return records, [{"from": source, "to": target, "members": total}
                     for (source, target), total in sorted(transfers.items())], features.ravel()


def timeline(index: Index, region: BubbleMap, through: str, limit: int | None = None,
             *, include_vectors: bool = False) -> tuple[dict, dict[str, np.ndarray]]:
    tip = index.find(through)
    if limit is not None and limit < 2:
        raise ValueError("Use a window of at least two commits.")
    start = max(0, tip["position"] - limit + 1) if limit is not None else 0
    rows = index.connection.execute(
        "SELECT sha, commit_record, graph, lineages FROM git_advisor_snapshots WHERE position BETWEEN ? AND ? ORDER BY position",
        (start, tip["position"]))
    frames, inputs = [], {}
    state, last_record, last_sha = None, None, None
    average = np.zeros(len(region.groups) * 7)
    reference = region.space
    projection = reference["projection"]
    for row in rows:
        commit = json.loads(row["commit_record"])
        if last_sha is not None and commit["parents"][:1] != [last_sha]:
            raise ValueError("Group motion needs consecutive first-parent snapshots.")
        record = row["graph"], row["lineages"]
        current = state if record == last_record else members(index, row, region)
        groups, transfers, signal = measure(state, current, len(region.groups), projection, include_vectors)
        average = DECAY * average + (1 - DECAY) * signal
        frames.append({"revision": row["sha"], "subject": commit["subject"], "position": commit["position"],
                       "groups": groups, "transfers": transfers})
        inputs[row["sha"]] = average
        state, last_record, last_sha = current, record, row["sha"]
    return {"schema": VERSION, "map_revision": reference["revision"], "through": through, "scope": reference["scope"],
            "depth": reference["depth"], "groups": region.groups, "document_mode": "paths",
            "assignment": region.clustering["assignment"],
            "encoding": {field: reference[field] for field in ("vocabulary", "idf", "structure_dimensions", "weights", "projection")},
            "half_life_commits": HALF_LIFE, "frames": frames}, inputs


def build(index: Index, revision: str | None, scope: str, depth: int, count: int | None, limit: int,
          *, include_vectors: bool = False) -> dict:
    base = index.find(revision)["sha"]
    region = build_map(index, base, scope, depth, count, paths_only=True)
    report, _ = timeline(index, region, base, limit, include_vectors=include_vectors)
    return report


def benchmark(index: Index, scope: str, depth: int, count: int | None, initial: float,
              *, selection: dict[str, str] | None = None, ablation: bool = False) -> dict:
    if not isfinite(initial) or not 0 < initial < 1:
        raise ValueError("The initial training fraction must be between zero and one.")
    shas = [row[0] for row in index.connection.execute("SELECT sha FROM git_advisor_snapshots ORDER BY position")]
    if len(shas) < 3:
        raise ValueError("A group motion benchmark needs at least three snapshots.")
    cutoff = max(1, min(len(shas) - 2, int((len(shas) - 1) * initial)))
    if selection is not None and any(selection.get(sha, parent) != parent for parent, sha in zip(shas[cutoff:-1], shas[cutoff + 1:])):
        raise ValueError("A selected case has a parent that differs from the index.")
    if selection is not None and not set(selection).issubset(shas[cutoff + 1:]):
        raise ValueError("Every selected case must be strictly after the fit cutoff.")
    region = build_map(index, shas[cutoff], scope, depth, count, paths_only=True)
    motion, by_base = timeline(index, region, shas[-1])
    frame_by_revision = {frame["revision"]: frame for frame in motion["frames"]}
    rows, _ = samples(index, region, shas[-1])
    model = train(rows[:cutoff])
    active = [row for row in rows[:cutoff] if row.counts.any()]
    norms = [float(np.linalg.norm(by_base[row.parent])) for row in active]
    scale = float(np.sqrt(np.mean(np.square(norms))))

    components = {"motion": tuple(range(7))}
    if ablation:
        components.update(MOTION_COMPONENTS)

    def motion_features(occupancy_inputs, parent, columns):
        motion = by_base[parent].reshape(-1, 7)[:, columns].ravel()
        if scale:
            motion = motion / max(scale, float(np.linalg.norm(motion)))
        else:
            motion = np.zeros_like(motion)
        return np.concatenate((occupancy_inputs, motion))

    bases = [group_features(row.motifs, row.occupancy, recorded_action(row.commit))[1] for row in active]
    targets = group_targets(active) - model.prior
    weights = {name: fit(np.stack([motion_features(base, row.parent, columns)
                                  for base, row in zip(bases, active, strict=True)]), targets, 1.)
               for name, columns in components.items()}
    results = []
    for row in rows[cutoff:]:
        revision = row.commit["sha"]
        if selection is not None and revision not in selection:
            continue
        actual_size = int(row.counts.sum())
        measured = shares(row.counts).sum(axis=0)
        actual = leaders(measured)
        inputs = group_features(row.motifs, row.occupancy, recorded_action(row.commit))
        scores = model.scores(inputs)
        scores.update({name: model.prior + motion_features(inputs[1], row.parent, columns) @ weights[name]
                       for name, columns in components.items()})
        predictions = {}
        for method, values in scores.items():
            expected = shares(values[:-1]).sum(axis=0)
            best = leaders(expected)
            predicted = best[0] if best else None
            estimate = float(np.expm1(max(0., values[-1])))
            predictions[method] = {"group": predicted, "hit": predicted in actual if actual else None,
                                   "share_error": float(np.abs(expected - measured).sum() / 2) if actual else None,
                                   "estimated_facts": estimate, "shares": expected.tolist()}
        results.append({"revision": revision, "parent": row.parent, "subject": row.commit["subject"],
                        "actual_facts": actual_size, "actual_groups": actual, "actual_shares": measured.tolist(),
                        "incoming_motion": frame_by_revision[row.parent]["groups"],
                        "observed_motion": frame_by_revision[revision]["groups"], "methods": predictions})
    moving = [trial for trial in results if trial["actual_facts"]]
    methods = {}
    for method in ("frequency", "motifs", "grouped", *components):
        scored = [trial["methods"][method] for trial in moving]
        methods[method] = {"hits": sum(trial["hit"] for trial in scored),
                           "mean_share_error": float(np.mean([trial["share_error"] for trial in scored])) if scored else None,
                           "size_mae": float(np.mean([abs(trial["methods"][method]["estimated_facts"] - trial["actual_facts"])
                                                      for trial in moving])) if scored else None}
    return {"schema": "group-motion-benchmark-v1", "scope": motion["scope"], "map_revision": shas[cutoff],
            "through": shas[-1], "training": cutoff, "training_moving": model.moving, "test_transitions": len(results),
            "moving": len(moving), "document_mode": motion["document_mode"], "half_life_commits": HALF_LIFE, "feature_scale": scale,
            "groups": region.groups, "methods": methods, "trials": results}


def compare_sizes(report: dict, baseline: str, variants: list[str] | None = None) -> dict:
    if not isinstance(report, dict) or report.get("schema") != "group-motion-benchmark-v1":
        raise ValueError("Choose a JSON report saved by benchmark-group-motion.")
    available = report["methods"]
    if variants is None:
        variants = [name for name in ("grouped", "retained_centroid", "motion")
                    if name != baseline and name in available]
    names = [baseline, *variants]
    if any(name not in available for name in names):
        raise ValueError("Forecast methods available in this report: " + ", ".join(available))
    if not variants or len(set(names)) != len(names):
        raise ValueError("Choose a baseline and one or more distinct comparison methods.")

    def summarize(rows, name, *, leading_group=False):
        pairs = []
        for row in rows:
            prediction = row["methods"][name]
            actual = row["actual_facts"]
            estimated = prediction["estimated_facts"]
            if leading_group:
                group = prediction["group"]
                actual *= row["actual_shares"][group]
                estimated *= prediction["shares"][group]
            pairs.append((actual, estimated))
        return {"cases": len(pairs), "mean_actual_facts": mean(actual for actual, _ in pairs) if pairs else None,
                "mean_predicted_facts": mean(estimated for _, estimated in pairs) if pairs else None,
                "size_mae": mean(abs(actual - estimated) for actual, estimated in pairs) if pairs else None}

    movers = [row for row in report["trials"] if row["actual_facts"] > 0]
    hits = {name: {row["revision"] for row in movers if row["methods"][name]["hit"]} for name in names}
    models = {}
    for name in names:
        correct = [row for row in movers if row["revision"] in hits[name]]
        models[name] = {"all_movers": summarize(movers, name), "correct_leading_group": summarize(correct, name),
                        "size_within_correct_group": summarize(correct, name, leading_group=True)}

    paired = {}
    for variant in variants:
        shared = hits[baseline] & hits[variant]
        both_correct = [row for row in movers if row["revision"] in shared]
        paired[variant] = {
            "both_correct": len(both_correct),
            "baseline_only": sorted(hits[baseline] - hits[variant]),
            "variant_only": sorted(hits[variant] - hits[baseline]),
            "total_size_on_shared_hits": {name: summarize(both_correct, name) for name in (baseline, variant)},
            "leading_group_size_on_shared_hits": {
                name: summarize(both_correct, name, leading_group=True) for name in (baseline, variant)},
        }
    return {"schema": "group-motion-size-comparison-v1", "scope": report["scope"],
            "map_revision": report["map_revision"], "through": report["through"],
            "test_transitions": len(report["trials"]), "moving": len(movers), "baseline": baseline,
            "methods": models, "paired": paired}
