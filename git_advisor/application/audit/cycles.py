"""Strongly connected component cycle detection separating hard import cycles from lazy back-edges."""

from collections import Counter, defaultdict

import networkx as nx

from git_advisor.core.graph import Graph


def _tarjan_sccs(nodes: set[str], edges: dict[str, set[str]]) -> list[list[str]]:
    """Find all non-trivial strongly connected components (cycles) deterministically."""
    directed = nx.DiGraph()
    directed.add_nodes_from(sorted(nodes))
    for src in sorted(nodes):
        for dst in sorted(edges.get(src, ())):
            if dst in nodes:
                directed.add_edge(src, dst)
    sccs = [sorted(comp) for comp in nx.strongly_connected_components(directed) if len(comp) > 1]
    sccs.sort()
    return sccs


def detect_cycles(graph: Graph, *, scope: str = ".", limit: int = 8,
                  include_lazy: bool = False) -> list[dict]:
    """Detect file-level dependency cycles, separating hard import-time cycles from lazy runtime-call back-edges."""
    tracked = {n.path for n in graph.nodes.values() if n.kind == "file"}
    import_edges: dict[str, set[str]] = defaultdict(set)
    all_edges: dict[str, set[str]] = defaultdict(set)
    edge_counts: Counter[tuple[str, str]] = Counter()
    import_counts: Counter[tuple[str, str]] = Counter()
    edge_evidence: dict[tuple[str, str], dict] = {}

    for edge in graph.edges.values():
        if edge.relation not in {"CALLS", "IMPORTS", "INHERITS"}:
            continue
        src = graph.nodes[edge.source].path
        dst = graph.nodes[edge.target].path
        if src != dst and src in tracked and dst in tracked:
            all_edges[src].add(dst)
            edge_counts[(src, dst)] += 1
            if edge.relation in {"IMPORTS", "INHERITS"}:
                import_edges[src].add(dst)
                import_counts[(src, dst)] += 1
                edge_evidence[(src, dst)] = {"from": src, "to": dst, "relation": edge.relation, "path": edge.path, "line": edge.line}
            else:
                edge_evidence.setdefault((src, dst), {"from": src, "to": dst, "relation": edge.relation, "path": edge.path, "line": edge.line})

    findings: list[dict] = []
    covered_hard: set[frozenset[str]] = set()

    # 1. Hard import-time cycles (IMPORTS / INHERITS only) — severity = high
    for comp in _tarjan_sccs(tracked, import_edges):
        comp_set = set(comp)
        covered_hard.add(frozenset(comp))
        internal_edges = [(u, v) for u in comp for v in import_edges.get(u, ()) if v in comp_set]
        if not internal_edges:
            continue
        weakest = min(internal_edges, key=lambda uv: (import_counts[uv], edge_counts[uv], uv))
        findings.append({
            "kind": "dependency_cycle",
            "cycle_kind": "import_cycle",
            "severity": "high",
            "cycle_size": len(comp),
            "files": comp,
            "internal_edge_count": len(internal_edges),
            "weakest_edge": edge_evidence[weakest] | {"occurrences": edge_counts[weakest]},
            "lazy_back_edges": [],
            "touched_files": sorted({weakest[0], weakest[1]}),
            "intent": f"Break import-time cycle between {weakest[0]} and {weakest[1]} via shared interface or inversion",
        })

    # 2. Optional lazy runtime-call SCCs (coupled only via function-body lazy imports / CALLS edges) — severity = info
    if include_lazy:
        for comp in _tarjan_sccs(tracked, all_edges):
            if frozenset(comp) in covered_hard:
                continue
            comp_set = set(comp)
            internal_all = [(u, v) for u in comp for v in all_edges.get(u, ()) if v in comp_set]
            lazy_back = [
                edge_evidence[(u, v)] | {"occurrences": edge_counts[(u, v)]}
                for u, v in internal_all
                if import_counts[(u, v)] == 0
            ]
            if not internal_all:
                continue
            weakest = min(internal_all, key=lambda uv: (import_counts[uv] > 0, edge_counts[uv], uv))
            findings.append({
                "kind": "dependency_cycle",
                "cycle_kind": "lazy_runtime_coupling",
                "severity": "info",
                "cycle_size": len(comp),
                "files": comp,
                "internal_edge_count": len(internal_all),
                "weakest_edge": edge_evidence[weakest] | {"occurrences": edge_counts[weakest]},
                "lazy_back_edges": lazy_back[:6],
                "touched_files": sorted({weakest[0], weakest[1]}),
                "intent": f"Review lazy runtime back-edge between {weakest[0]} and {weakest[1]} coupling {len(comp)}-file SCC",
            })

    findings.sort(key=lambda row: (row["severity"] != "high", row["cycle_size"], row["weakest_edge"]["occurrences"], row["files"][0]))
    return findings[:limit]

