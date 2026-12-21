"""Traverse typed file dependencies while retaining source locations."""

from collections import defaultdict, deque
from dataclasses import dataclass

from git_advisor.core.graph import Graph


@dataclass(frozen=True, order=True)
class Hop:
    target: str
    relation: str
    direction: str
    evidence_path: str
    line: int


def adjacency(graph: Graph, paths: set[str]) -> dict[str, list[Hop]]:
    links = defaultdict(dict)
    for edge in graph.edges.values():
        left, right = graph.nodes[edge.source].path, graph.nodes[edge.target].path
        if edge.relation == "CONTAINS" or left == right or left not in paths or right not in paths:
            continue
        for source, target, direction in ((left, right, "dependency"), (right, left, "dependent")):
            key = (target, edge.relation, direction)
            hop = Hop(target, edge.relation, direction, edge.path, edge.line)
            links[source][key] = min(links[source].get(key, hop), hop)
    return {path: sorted(hops.values()) for path, hops in links.items()}


def distances_and_paths(links: dict, anchors: tuple[str, ...], *, direction: str | None = None,
                        max_hops: int | None = None) -> tuple[dict, dict]:
    distances = dict.fromkeys(anchors, 0)
    predecessors = {}
    queue = deque(anchors)
    while queue:
        current = queue.popleft()
        if distances[current] == max_hops:
            continue
        for hop in links.get(current, ()):
            if hop.target not in distances and (direction is None or hop.direction == direction):
                distances[hop.target] = distances[current] + 1
                predecessors[hop.target] = current, hop
                queue.append(hop.target)
    return distances, predecessors
