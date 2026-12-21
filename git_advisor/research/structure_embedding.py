"""Exact sparse coordinates for the structure covered by an indexed graph."""

from collections import Counter
from math import acos, degrees, sqrt

from git_advisor.research.direction import similarity
from git_advisor.core.graph import Graph


VERSION = "exact-structure-v1"
Coordinate = tuple[str, ...]


def coordinates(graph: Graph) -> set[Coordinate]:
    nodes = {("node", node.id, node.kind, node.name, node.path) for node in graph.nodes.values()}
    return nodes | {("edge", source, relation, target) for source, relation, target in graph.edges}


def displacement(before: set[Coordinate], after: set[Coordinate]) -> dict[Coordinate, int]:
    return {key: -1 for key in before - after} | {key: 1 for key in after - before}


def movement(delta: dict[Coordinate, int]) -> dict:
    added = Counter(key[0] for key, sign in delta.items() if sign == 1)
    removed = Counter(key[0] for key, sign in delta.items() if sign == -1)
    return {"delta_l2": sqrt(len(delta)), "added": {kind: added[kind] for kind in ("node", "edge")},
            "removed": {kind: removed[kind] for kind in ("node", "edge")},
            "delta": [{"coordinate": key, "value": delta[key]} for key in sorted(delta)]}


def orientation(delta: dict, reference: dict) -> dict:
    cosine = similarity(delta, reference)
    return {"cosine": cosine, "angle_degrees": degrees(acos(cosine)) if cosine is not None else None}
