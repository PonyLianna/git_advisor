"""Observed graph-call cycle detection used by the causal outcomes miner."""

from collections import defaultdict, deque
from dataclasses import asdict, dataclass

from git_advisor.core.graph import Graph, Node


@dataclass(frozen=True, order=True)
class Endpoint:
    path: str
    kind: str
    name: str

    @classmethod
    def node(cls, node: Node) -> "Endpoint":
        return cls(node.path, node.kind, node.name)


def observed_call_cycles(before: Graph, after: Graph) -> list[dict]:
    additions = [(source, target) for source, relation, target in sorted(after.edges.keys() - before.edges.keys())
                 if relation == "CALLS"]
    if not additions:
        return []
    links = defaultdict(dict)
    for (source, relation, target), edge in sorted(after.edges.items()):
        if relation == "CALLS":
            links[source][target] = {"source": asdict(Endpoint.node(after.nodes[source])),
                                     "target": asdict(Endpoint.node(after.nodes[target])),
                                     "origin": "observed", "path": edge.path, "line": edge.line}
    return call_cycles(links, additions)


def call_cycles(links: dict, added_pairs: list) -> list[dict]:
    warnings, seen = [], set()
    for source, target in added_pairs:
        parents = {target: None}
        queue = deque([target])
        while queue and source not in parents:
            current = queue.popleft()
            for neighbor in links.get(current, {}):
                if neighbor not in parents:
                    parents[neighbor] = current
                    queue.append(neighbor)
        if source not in parents:
            continue
        path = [(source, target)]
        cursor = source
        while parents[cursor] is not None:
            previous = parents[cursor]
            path.append((previous, cursor))
            cursor = previous
        signature = frozenset(path)
        if signature not in seen:
            seen.add(signature)
            warnings.append({"kind": "new_call_cycle", "calls": [links[left][right] for left, right in reversed(path)]})
    return warnings
