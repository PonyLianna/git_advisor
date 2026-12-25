"""Observed graph-call cycle detection used by the causal outcomes miner."""

from collections import defaultdict
from dataclasses import asdict, dataclass

import networkx as nx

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
    directed = nx.DiGraph()
    for src, targets in links.items():
        for dst in targets:
            directed.add_edge(src, dst)
    warnings, seen = [], set()
    for source, target in added_pairs:
        if target not in directed or source not in directed:
            continue
        try:
            nodes = nx.shortest_path(directed, target, source)
        except nx.NetworkXNoPath:
            continue
        edges = [*zip(nodes, nodes[1:]), (source, target)]
        signature = frozenset(edges)
        if signature not in seen:
            seen.add(signature)
            warnings.append({"kind": "new_call_cycle", "calls": [links[u][v] for u, v in edges]})
    return warnings
