from collections import Counter
from dataclasses import asdict, dataclass, field
from hashlib import blake2b
from math import sqrt


@dataclass(frozen=True)
class Node:
    id: str
    kind: str
    name: str
    path: str
    line: int


@dataclass(frozen=True)
class Edge:
    source: str
    relation: str
    target: str
    path: str
    line: int
    method: str

    @property
    def key(self) -> tuple[str, str, str]:
        return self.source, self.relation, self.target


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: dict[tuple[str, str, str], Edge] = field(default_factory=dict)
    diagnostics: list[dict] = field(default_factory=list)

    def add_node(self, key: str, kind: str, name: str, path: str, line: int) -> str:
        self.nodes.setdefault(key, Node(key, kind, name, path, line))
        return key

    def add_edge(self, source: str, relation: str, target: str, path: str, line: int, method: str) -> None:
        edge = Edge(source, relation, target, path, line, method)
        self.edges.setdefault(edge.key, edge)

    def diagnostic(self, path: str, line: int, kind: str, detail: str) -> None:
        self.diagnostics.append({"path": path, "line": line, "kind": kind, "detail": detail})

    def as_record(self) -> dict:
        return {
            "nodes": [asdict(self.nodes[key]) for key in sorted(self.nodes)],
            "edges": [asdict(self.edges[key]) for key in sorted(self.edges)],
            "diagnostics": sorted(self.diagnostics, key=lambda d: (d["path"], d["line"], d["kind"], d["detail"])),
        }

    @classmethod
    def from_record(cls, record: dict) -> "Graph":
        nodes = [Node(**node) for node in record["nodes"]]
        edges = [Edge(**edge) for edge in record["edges"]]
        return cls({node.id: node for node in nodes}, {edge.key: edge for edge in edges}, record["diagnostics"])

    def scope(self, anchor: str | None, hops: int = 0) -> "Graph":
        if anchor in {None, "", ".", "/"}:
            return self
        anchor = anchor.strip("/")
        keys = {node.id for node in self.nodes.values()
                if node.id == anchor or node.path == anchor or node.path.startswith(anchor + "/")}
        for _ in range(hops):
            adjacent = {other for source, relation, target in self.edges if relation != "CONTAINS"
                        for node, other in ((source, target), (target, source)) if node in keys}
            keys.update(adjacent)
        return self.induced(keys)

    def induced(self, keys: set[str]) -> "Graph":
        keys = keys & self.nodes.keys()
        paths = {self.nodes[key].path for key in keys}
        return Graph(
            {key: self.nodes[key] for key in keys},
            {key: edge for key, edge in self.edges.items() if edge.source in keys and edge.target in keys},
            [d for d in self.diagnostics if d["path"] in paths],
        )


def graph_delta(before: Graph, after: Graph) -> dict:
    shared = before.nodes.keys() & after.nodes.keys()
    return {
        "added_nodes": [asdict(after.nodes[key]) for key in sorted(after.nodes.keys() - before.nodes.keys())],
        "removed_nodes": [asdict(before.nodes[key]) for key in sorted(before.nodes.keys() - after.nodes.keys())],
        "changed_nodes": [
            {"before": asdict(before.nodes[key]), "after": asdict(after.nodes[key])}
            for key in sorted(shared)
            if (before.nodes[key].path, before.nodes[key].kind, before.nodes[key].name)
            != (after.nodes[key].path, after.nodes[key].kind, after.nodes[key].name)
        ],
        "added_edges": [asdict(after.edges[key]) for key in sorted(after.edges.keys() - before.edges.keys())],
        "removed_edges": [asdict(before.edges[key]) for key in sorted(before.edges.keys() - after.edges.keys())],
    }


ENCODER_VERSION = "typed-motifs-v1"
DIMENSIONS = 256


def embed(graph: Graph) -> list[int]:
    counts: Counter[tuple[str, ...]] = Counter(("node", node.kind) for node in graph.nodes.values())
    incoming: dict[str, Counter] = {key: Counter() for key in graph.nodes}
    outgoing: dict[str, Counter] = {key: Counter() for key in graph.nodes}
    for edge in graph.edges.values():
        source_kind = graph.nodes[edge.source].kind
        target_kind = graph.nodes[edge.target].kind
        counts[("edge", source_kind, edge.relation, target_kind)] += 1
        if edge.relation != "CONTAINS":
            incoming[edge.target][(source_kind, edge.relation)] += 1
            outgoing[edge.source][(edge.relation, target_kind)] += 1
    for key, node in graph.nodes.items():
        for (start_kind, first), left in incoming[key].items():
            for (second, end_kind), right in outgoing[key].items():
                counts[("path", start_kind, first, node.kind, second, end_kind)] += left * right

    vector = [0] * DIMENSIONS
    for feature, count in counts.items():
        number = int.from_bytes(blake2b("\0".join(feature).encode(), digest_size=8).digest(), "big")
        bucket = number % DIMENSIONS
        vector[bucket] += count if number >> 63 == 0 else -count
    return vector


def embedding_delta(current: list[int], previous: list[int]) -> tuple[list[int], float]:
    difference = [value - prior for value, prior in zip(current, previous, strict=True)]
    return difference, sqrt(sum(value * value for value in difference))
