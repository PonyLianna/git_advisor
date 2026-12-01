"""Separate exact declared edge operations from observed collateral edits."""

from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath

from fixtures.local_jepa import Label, local_edges, local_state
from git_advisor.graph import Graph
from git_advisor.graph_actions import Endpoint, Operation


@dataclass(frozen=True)
class Collateral:
    label: Label
    fulfilled: tuple[Operation, ...]
    ambiguous: tuple[Operation, ...]
    unmatched: tuple[Operation, ...]
    local_edits: int
    global_edits: int
    residual_paths: frozenset[str]
    residual_types: Counter


def containment_rules(graph: Graph, new_files: tuple[Endpoint, ...],
                      new_symbols: tuple[tuple[Endpoint, Endpoint], ...]) -> tuple[Operation, ...]:
    present = Counter(Endpoint.node(node) for node in graph.nodes.values())
    proven_files = set()
    deductions = []
    for file in new_files:
        directory = PurePosixPath(file.path).parent
        owner = Endpoint(str(directory), "module", directory.name or ".")
        if file.kind == "file" and file.name == PurePosixPath(file.path).name and not present[file] and present[owner] == 1:
            deductions.append(Operation("add", owner, "CONTAINS", file))
            proven_files.add(file)
    for owner, symbol in new_symbols:
        if (owner.kind in {"file", "class"} and symbol.kind in {"function", "class"} and owner.path == symbol.path
                and owner != symbol and (present[owner] == 1 or owner in proven_files) and not present[symbol]):
            deductions.append(Operation("add", owner, "CONTAINS", symbol))
    return tuple(sorted(set(deductions)))


def assess(before: Graph, after: Graph, paths: frozenset[str], declared: tuple[Operation, ...],
           *, noncontainment: bool = False) -> Collateral:
    old, new = local_edges(before, paths), local_edges(after, paths)
    removed = before.edges.keys() - after.edges.keys()
    added = after.edges.keys() - before.edges.keys()
    remaining = {"add": set(added), "remove": set(removed)}
    fulfilled, ambiguous, unmatched = [], [], []
    if declared:
        nodes = {"add": Counter(Endpoint.node(node) for node in after.nodes.values()),
                 "remove": Counter(Endpoint.node(node) for node in before.nodes.values())}
        observed = {change: {Operation.fact(change, graph, key): key for key in changes}
                    for change, graph, changes in (("add", after, added), ("remove", before, removed))}
        for operation in dict.fromkeys(declared):
            scoped_nodes = nodes[operation.change]
            if scoped_nodes[operation.source] > 1 or scoped_nodes[operation.target] > 1:
                ambiguous.append(operation)
                continue
            key = observed[operation.change].get(operation)
            if key is None:
                unmatched.append(operation)
            else:
                remaining[operation.change].remove(key)
                fulfilled.append(operation)
    if noncontainment:
        remaining = {change: {key for key in keys if key[1] != "CONTAINS"} for change, keys in remaining.items()}
    local_add = remaining["add"] & new.keys()
    local_remove = remaining["remove"] & old.keys()
    edits = Counter("add " + new[key] for key in local_add)
    edits.update("remove " + old[key] for key in local_remove)
    # The auxiliary target carries only the residual edge movement. Node counts
    # stay at the parent and fulfilled declarations contribute zero to this target.
    state = local_state(before, paths)
    state.update("edge " + new[key] for key in local_add)
    state.subtract("edge " + old[key] for key in local_remove)
    total = len(added) + len(removed)
    residual_paths = frozenset(graph.nodes[node].path for change, graph in (("add", after), ("remove", before))
                               for source, _, target in remaining[change] for node in (source, target)
                               if graph.nodes[node].kind != "module") if noncontainment else frozenset()
    residual_types = Counter(f"{change} {graph.nodes[source].kind} {relation} {graph.nodes[target].kind}"
                             for change, graph in (("add", after), ("remove", before))
                             for source, relation, target in remaining[change]) if noncontainment else Counter()
    return Collateral(Label(+state, edits, sum(map(len, remaining.values()))), tuple(fulfilled), tuple(ambiguous), tuple(unmatched),
                      len(added & new.keys()) + len(removed & old.keys()), total, residual_paths, residual_types)


def historical_declaration(before: Graph, after: Graph, paths: frozenset[str], seed: int,
                           *, noncontainment: bool = False) -> tuple[Operation, ...]:
    # A retrospective fit example may reveal one observed operation. Prefer a
    # relationship through code over containment, which frequently follows it.
    old, new = local_edges(before, paths), local_edges(after, paths)
    candidates = [Operation.fact("add", after, key) for key in new.keys() - before.edges.keys()]
    candidates.extend(Operation.fact("remove", before, key) for key in old.keys() - after.edges.keys())
    if not candidates:
        return ()
    prioritized = sorted(operation for operation in candidates if operation.relation != "CONTAINS")
    eligible = prioritized if noncontainment else prioritized or sorted(candidates)
    return (eligible[seed % len(eligible)],) if eligible else ()
