"""Validate and score named structural changes against a pinned graph."""

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from statistics import median_low

from git_advisor.core.graph import Graph, Node
from git_advisor.research.placement import under
from git_advisor.research.structure_embedding import coordinates, displacement


@dataclass(frozen=True, order=True)
class Endpoint:
    path: str
    kind: str
    name: str

    @classmethod
    def node(cls, node: Node) -> "Endpoint":
        return cls(node.path, node.kind, node.name)

    @classmethod
    def parse(cls, value: dict) -> "Endpoint":
        if (not isinstance(value, dict) or value.keys() != {"path", "kind", "name"}
                or any(not isinstance(text, str) or not text.strip() for text in value.values())):
            raise ValueError("Each declared endpoint needs path, kind, and exact name strings.")
        path = value["path"]
        if path != "." and (any(item in {"", ".", ".."} for item in path.split("/")) or any(c in path for c in "\\:\0")):
            raise ValueError("Declared graph endpoints use repository-relative paths.")
        return cls(path, value["kind"], value["name"])


@dataclass(frozen=True, order=True)
class Operation:
    change: str
    source: Endpoint
    relation: str
    target: Endpoint

    @classmethod
    def parse(cls, value: dict) -> "Operation":
        if (not isinstance(value, dict) or value.keys() != {"change", "source", "relation", "target"}
                or value["change"] not in ("add", "remove") or not isinstance(value["relation"], str)
                or not value["relation"].strip()):
            raise ValueError("A declared edge needs an add or remove operation, a relation, and exact endpoints.")
        return cls(value["change"], Endpoint.parse(value["source"]), value["relation"], Endpoint.parse(value["target"]))

    @classmethod
    def fact(cls, change: str, graph: Graph, key: tuple[str, str, str]) -> "Operation":
        source, relation, target = key
        return cls(change, Endpoint.node(graph.nodes[source]), relation, Endpoint.node(graph.nodes[target]))

    def tokens(self) -> str:
        return (f"declare {self.change} {self.source.kind} {self.source.name} {self.source.path} "
                f"{self.relation} {self.target.kind} {self.target.name} {self.target.path}")

    def signed_type(self) -> str:
        return f"{self.change} {self.source.kind} {self.relation} {self.target.kind}"


@dataclass(frozen=True)
class NodeOperation:
    change: str
    node: Endpoint


GraphOperation = NodeOperation | Operation
TYPES = {"CONTAINS", "CALLS", "IMPORTS", "INHERITS", "REFERENCES", "USES_MODEL", "MAPS_TO", "MOUNTS",
         "HANDLED_BY", "SENDS", "REQUESTS"}


def parse_operation(item) -> GraphOperation:
    if isinstance(item, dict) and item.keys() == {"change", "node"}:
        if item["change"] not in ("add", "remove"):
            raise ValueError("A node operation must add or remove the exact named node.")
        return NodeOperation(item["change"], Endpoint.parse(item["node"]))
    return Operation.parse(item)


def parse_operations(value) -> tuple[GraphOperation, ...]:
    if not isinstance(value, list) or len(value) > 64:
        raise ValueError("Supply up to 64 declared graph operations as a JSON array.")
    return tuple(dict.fromkeys(map(parse_operation, value)))


def endpoints(operation: GraphOperation) -> tuple[Endpoint, ...]:
    if isinstance(operation, NodeOperation):
        return (operation.node,)
    return operation.source, operation.target


def fact_identity(operation: GraphOperation) -> tuple:
    if isinstance(operation, NodeOperation):
        return (operation.node,)
    return operation.source, operation.relation, operation.target


def inferred_owner(node: Endpoint) -> Endpoint | None:
    path = PurePosixPath(node.path)
    if node.kind == "file" and node.name == path.name:
        return Endpoint(str(path.parent), "module", path.parent.name or ".")
    if node.kind in {"function", "class"} and path.suffix == ".py" and node.name.isidentifier():
        return Endpoint(node.path, "file", path.name)
    return None


def project(graph: Graph, operations: tuple[GraphOperation, ...], scope: str = ".",
            indexed_paths: tuple[str, ...] = ()) -> dict:
    members = Counter(Endpoint.node(node) for node in graph.nodes.values())
    observed_edges = Counter(fact_identity(Operation.fact("remove", graph, key)) for key in graph.edges)
    relations = TYPES | {edge.relation for edge in graph.edges.values()}
    changes = defaultdict(set)
    for operation in operations:
        changes[fact_identity(operation)].add(operation.change)
    accepted, rejected, introduced, removed = {}, [], set(), set()

    def check(operation: GraphOperation) -> str | None:
        refs = endpoints(operation)
        if any(not under(ref.path, scope) or (indexed_paths and not any(under(ref.path, path) for path in indexed_paths))
               for ref in refs):
            return "outside_scope"
        if len(changes[fact_identity(operation)]) > 1:
            return "conflicting_changes"
        if any(members[ref] > 1 for ref in refs):
            return "ambiguous_endpoint"
        if isinstance(operation, NodeOperation):
            node = operation.node
            if node.kind == "file" and node.name != PurePosixPath(node.path).name:
                return "invalid_file_name"
            if operation.change == "add" and members[node]:
                return "already_present"
            if operation.change == "remove" and not members[node]:
                return "missing_at_base"
        else:
            count = observed_edges[fact_identity(operation)]
            if operation.relation not in relations:
                return "unknown_relation"
            if operation.change == "add":
                if any(ref in removed for ref in refs):
                    return "endpoint_removed"
                if any(ref not in introduced and not members[ref] for ref in refs):
                    return "endpoint_missing"
                if count:
                    return "already_present"
            elif not count:
                return "missing_at_base"
        return None

    for operation in sorted(operations, key=lambda action: isinstance(action, Operation)):
        if reason := check(operation):
            rejected.append({"operation": asdict(operation), "reason": reason})
        else:
            accepted[operation] = "explicit"
            if isinstance(operation, NodeOperation):
                (introduced if operation.change == "add" else removed).add(operation.node)

    for node in sorted(introduced):
        owner = inferred_owner(node)
        if owner is not None:
            edge = Operation("add", owner, "CONTAINS", node)
            if changes[fact_identity(edge)] != {"remove"} and not check(edge):
                accepted.setdefault(edge, "containment_from_new_node")
    if removed:
        for key in sorted(graph.edges):
            edge = Operation.fact("remove", graph, key)
            if (edge.source in removed or edge.target in removed) and not check(edge):
                accepted.setdefault(edge, "incident_to_removed_node")

    return {"declared_count": len(accepted),
            "facts": [{"operation": asdict(operation), "provenance": origin} for operation, origin in accepted.items()],
            "rejected": rejected}


def projected_call_cycles(graph: Graph, operations: tuple[GraphOperation, ...]) -> list[dict]:
    """Find cycles closed by accepted call additions, with a shortest return path for each addition."""
    calls = [op for op in operations if isinstance(op, Operation) and op.relation == "CALLS"]
    additions = sorted(op for op in calls if op.change == "add")
    if not additions:
        return []

    refs = {key: Endpoint.node(node) for key, node in graph.nodes.items()}
    ids = {ref: key for key, ref in refs.items()}
    removed = {ids[op.node] for op in operations if isinstance(op, NodeOperation) and op.change == "remove"}
    removed_calls = {(ids[op.source], ids[op.target]) for op in calls if op.change == "remove"}
    links = defaultdict(dict)
    for key, edge in sorted(graph.edges.items()):
        source, relation, target = key
        if relation == "CALLS" and source not in removed and target not in removed and (source, target) not in removed_calls:
            links[source][target] = {"source": asdict(refs[source]), "target": asdict(refs[target]),
                                     "origin": "indexed", "path": edge.path, "line": edge.line}

    added_pairs = [(ids.get(op.source, op.source), ids.get(op.target, op.target)) for op in additions]
    for op, (source, target) in zip(additions, added_pairs, strict=True):
        links[source][target] = {"source": asdict(op.source), "target": asdict(op.target), "origin": "declared"}

    return call_cycles(links, added_pairs)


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


def footprint(operations: tuple[GraphOperation, ...]) -> Counter:
    return Counter((operation.change, "node", operation.node.kind) if isinstance(operation, NodeOperation)
                   else (operation.change, "edge", operation.relation) for operation in operations)


def delta_footprint(delta: dict) -> Counter:
    return Counter(("add" if sign > 0 else "remove", key[0], key[2]) for key, sign in delta.items())


def residual_history(required: Counter, samples: list[tuple[str, Counter]]) -> dict:
    size = sum(required.values())
    analogues = [(sha, sum(observed.values()) - size) for sha, observed in samples
                 if all(observed[key] >= count for key, count in required.items())]
    result = {"status": "insufficient_analogues", "support": len(analogues), "reference_shas": [sha for sha, _ in analogues[-12:]]}
    if len(analogues) < 3:
        return result
    residual = median_low([count for _, count in analogues])
    return result | {"status": "available", "residual_median": residual, "total_if_fulfilled": size + residual}


def score(before: Graph, after: Graph, operations: tuple[GraphOperation, ...]) -> dict:
    delta = displacement(coordinates(before), coordinates(after))
    nodes = {name: Counter(Endpoint.node(node) for node in graph.nodes.values())
             for name, graph in (("add", after), ("remove", before))}
    observed = Counter()
    for key, sign in delta.items():
        change, graph = ("add", after) if sign > 0 else ("remove", before)
        if key[0] == "edge":
            operation = Operation.fact(change, graph, key[1:])
        else:
            operation = NodeOperation(change, Endpoint.node(graph.nodes[key[1]]))
        observed[operation] += 1
    fulfilled, unmatched = [], []
    for operation in dict.fromkeys(operations):
        unique = all(nodes[operation.change][ref] == 1 for ref in endpoints(operation))
        if unique and observed[operation] == 1:
            fulfilled.append(asdict(operation))
        else:
            unmatched.append(asdict(operation))
    return {"total": len(delta), "fulfilled": len(fulfilled), "residual": len(delta) - len(fulfilled),
            "matched_operations": fulfilled, "unmatched_operations": unmatched}


