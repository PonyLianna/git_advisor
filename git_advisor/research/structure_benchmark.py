"""Chronological coverage and inverse-movement retrieval for structural embeddings."""

from collections import Counter
from dataclasses import dataclass
import json
from math import gcd, isclose, sqrt

from git_advisor.research.direction import similarity
from git_advisor.core.graph import DIMENSIONS, ENCODER_VERSION, embed, embedding_delta
from git_advisor.core.index import Index
from git_advisor.research.jepa_data import index_identity
from git_advisor.research.placement import repo_path, required_text, under
from git_advisor.research.structure_embedding import Coordinate, VERSION, coordinates, displacement, orientation


@dataclass(frozen=True)
class Step:
    commit: dict
    motifs: list[int]
    exact: dict[Coordinate, int]
    files: set[str]


def collect(index: Index, scope: str, through: str | None) -> tuple[dict, list[Step]]:
    tip = index.find(through)
    prefixes = index_identity(index)["paths"]
    records = index.connection.execute(
        "SELECT commit_record, changes, graph, vector FROM git_advisor_snapshots WHERE position <= ? ORDER BY position",
        (tip["position"],))
    baseline, previous, steps = None, None, []
    previous_graph = None
    matched = False
    for row in records:
        same_graph = previous is not None and row["graph"] == previous_graph
        if not same_graph:
            graph = index.graph(row, scope)
            matched |= bool(graph.nodes)
            state = coordinates(graph)
        commit = json.loads(row["commit_record"])
        motifs = json.loads(row["vector"]) if scope == "." else embed(graph)
        if previous is None:
            baseline = commit
        else:
            sha, previous_state, previous_motifs = previous
            if not commit["parents"] or commit["parents"][0] != sha:
                raise ValueError("Structure benchmarking needs consecutive first-parent snapshots.")
            files = {path for item in json.loads(row["changes"]) for path in (item["path"], item.get("previous_path"))
                     if path and under(path, scope) and (not prefixes or any(under(path, prefix) for prefix in prefixes))}
            dense_delta, _ = embedding_delta(motifs, previous_motifs)
            steps.append(Step(commit, dense_delta, {} if same_graph else displacement(previous_state, state), files))
        previous = commit["sha"], state, motifs
        previous_graph = row["graph"]
    if not matched or not steps:
        raise ValueError("Structure benchmarking needs at least two indexed snapshots in the selected scope.")
    return baseline, steps


def direction_key(movement: dict) -> tuple:
    factor = gcd(*movement.values())
    return tuple(sorted((coordinate, amount // factor) for coordinate, amount in movement.items()))


def dense(vec: list[int]) -> dict[int, int]:
    return {axis: value for axis, value in enumerate(vec) if value}


def coverage(steps: list[Step]) -> dict:
    exact_only, shared = [], []
    for step in steps:
        if step.exact and any(step.motifs):
            shared.append(step)
        elif step.exact:
            exact_only.append({"sha": step.commit["sha"], "subject": step.commit["subject"],
                               "coordinates": len(step.exact), "scoped_files": sorted(step.files)})
        elif any(step.motifs):
            raise ValueError("The motif vector changed without a matching structural change. Check the index encoder version.")
    motif_directions = Counter(direction_key(dense(step.motifs)) for step in shared)
    exact_directions = Counter(direction_key(step.exact) for step in shared)
    return {"transitions": len(steps), "motif_movements": len(shared), "exact_movements": len(shared) + len(exact_only),
            "exact_only": len(exact_only), "exact_only_examples": sorted(exact_only, key=lambda row: -row["coordinates"])[:10],
            "file_edits_without_graph_movement": sum(bool(step.files) and not step.exact for step in steps),
            "direction_collision_population": len(shared),
            "motif_moves_with_repeated_direction": sum(count for count in motif_directions.values() if count > 1),
            "exact_moves_with_repeated_direction": sum(count for count in exact_directions.values() if count > 1)}


def add_motion(exact: Counter, motifs: list[int], step: Step) -> list[int]:
    exact.update(step.exact)
    return [left + right for left, right in zip(motifs, step.motifs, strict=True)]


def path_score(left: set[str], right: set[str]) -> float | None:
    return len(left & right) / len(left | right) if left and right else None


def inverse_cosine(left: dict, right: dict) -> float | None:
    score = similarity(left, right)
    return -score if score is not None else None


def find_origins(steps: list[Step], start: int, end: int, followup: int, lookback: int, width: int) -> dict:
    target = (start, end)
    scores = {name: {} for name in ("exact", "motifs", "paths")}
    query = steps[followup]
    query_motifs = dense(query.motifs)
    first = max(0, followup - lookback)
    if start < first or end - start + 1 > width:
        return {name: {"status": "outside_search"} for name in scores}
    for left in range(first, followup):
        exact = Counter()
        motifs = [0] * DIMENSIONS
        files = set()
        for right in range(left, min(followup, left + width)):
            step = steps[right]
            motifs = add_motion(exact, motifs, step)
            files.update(step.files)
            candidate = (left, right)
            compact = {key: value for key, value in exact.items() if value}
            for name, score in (("exact", inverse_cosine(compact, query.exact)),
                                ("motifs", inverse_cosine(dense(motifs), query_motifs)),
                                ("paths", path_score(files, query.files))):
                if score is not None and score > 0:
                    scores[name][candidate] = score
    return {name: rank_origin(ranked, target, steps) for name, ranked in scores.items()}


def rank_origin(ranked: dict, target: tuple[int, int], steps: list[Step]) -> dict:
    if not ranked:
        return {"status": "no_signal"}
    best = max(ranked.values())
    leaders = [pair for pair, score in ranked.items() if isclose(score, best, rel_tol=0, abs_tol=1e-8)]
    expected = ranked.get(target)
    if target in leaders:
        status = "unique_first" if len(leaders) == 1 else "tied_first"
    else:
        status = "lower" if expected is not None else "unscored_origin"
    rank = 1 + sum(score > expected + 1e-8 for score in ranked.values()) if expected is not None else None
    return {"status": status, "rank": rank, "origin_score": expected, "top_score": best, "top_ties": len(leaders),
            "leading_ranges": [[steps[a].commit["sha"], steps[b].commit["sha"]] for a, b in leaders[:5]]}


def evidence_cases(steps: list[Step], reviewed: list[dict]) -> list[dict]:
    positions = {step.commit["sha"]: index for index, step in enumerate(steps)}

    def locate(revision) -> int | None:
        prefix = required_text(revision, "an evidence revision").lower()
        matches = [index for sha, index in positions.items() if sha.startswith(prefix)]
        if len(matches) > 1:
            raise ValueError(f"Evidence revision {prefix!r} is ambiguous.")
        return matches[0] if matches else None

    links = {}
    for index, step in enumerate(steps):
        target = step.commit.get("reverts")
        if target in positions and positions[target] < index:
            start = positions[target]
            links[start, start, index] = {"kind": "revert", "evidence": "Git revert reference"}
    for case in reviewed:
        followups = case.get("followups", [])
        if not isinstance(followups, list) or any(not isinstance(link, dict) for link in followups):
            raise ValueError("Reviewed incidents need an array of follow-up records.")
        for link in followups:
            if link.get("kind") not in ("revert", "fix"):
                continue
            start, end = locate(case.get("start")), locate(case.get("end", case.get("start")))
            followup = locate(link.get("revision"))
            if None in (start, end, followup):
                raise ValueError("Every reviewed origin and follow-up must have an indexed parent in the selected history.")
            if not start <= end < followup:
                raise ValueError("A follow-up must follow its reviewed incident.")
            links[start, end, followup] = link
    return [evidence | {"start": start, "end": end, "followup": followup}
            for (start, end, followup), evidence in sorted(links.items(), key=lambda item: item[0][-1])]


def benchmark(index: Index, scope: str, through: str | None, cases: list[dict], lookback: int, width: int) -> dict:
    scope = repo_path(scope)
    first, steps = collect(index, scope, through)
    outcomes = []
    for case in evidence_cases(steps, cases):
        start, end, position = case["start"], case["end"], case["followup"]
        origin = Counter()
        motifs = [0] * DIMENSIONS
        for step in steps[start:end + 1]:
            motifs = add_motion(origin, motifs, step)
        correction = steps[position]
        offset = Counter()
        for step in steps[start:position]:
            offset.update(step.exact)
        prior_distance = sqrt(sum(value * value for value in offset.values()))
        offset.update(correction.exact)
        outcomes.append({"start": steps[start].commit["sha"], "end": steps[end].commit["sha"], "followup": correction.commit["sha"],
                         "subject": correction.commit["subject"], "kind": case["kind"], "evidence": case.get("evidence"),
                         "source": case.get("source"), "exact_origin_coordinates": sum(bool(value) for value in origin.values()),
                         "exact_followup_coordinates": len(correction.exact), "prior_distance": prior_distance,
                         "after_distance": sqrt(sum(value * value for value in offset.values())),
                         "exact_orientation": orientation(origin, correction.exact),
                         "motif_orientation": orientation(dense(motifs), dense(correction.motifs)),
                         "retrieval": find_origins(steps, start, end, position, lookback, width) if case["kind"] == "revert" else None})
    return {"scope": scope, "first": first["sha"], "through": steps[-1].commit["sha"], "index": index_identity(index),
            "encoders": {"motif": ENCODER_VERSION, "exact": VERSION}, "lookback": lookback, "max_range": width,
            "coverage": coverage(steps), "evidence_cases": outcomes}
