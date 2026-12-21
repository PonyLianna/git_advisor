"""Topology signals: god nodes, surprising connections, and GRAPH_REPORT markdown."""

from collections import Counter, defaultdict
from datetime import datetime, timezone

from git_advisor.advisor.audit.shared import IGNORE_SYMBOL_NAMES, NON_SYMBOL_KINDS
from git_advisor.core.graph import Graph
from git_advisor.core.index import Index
from git_advisor.core.snapshots import json_sha256
from git_advisor.research.jepa_data import index_identity
from git_advisor.research.placement import repo_path


REPORT_SCHEMA = "graph-report-v1"
EDGE_SOURCE_BUCKETS = ("SCIP", "AST", "HEURISTIC")


def edge_source_bucket(method: str | None) -> str:
    text = (method or "").lower()
    if "scip" in text:
        return "SCIP"
    if any(token in text for token in ("ast", "python", "typescript", "native", "tree-sitter",
                                       "orm", "fastapi", "reference", "import")):
        return "AST"
    return "HEURISTIC"


def _module_of(path: str) -> str:
    parts = [part for part in path.replace("\\", "/").split("/") if part]
    return parts[0] if len(parts) > 1 else parts[0] if parts else ""


def god_nodes(graph: Graph, *, limit: int = 10, min_degree: int = 2) -> list[dict]:
    """Find high-degree symbol hubs, excluding file/module nodes and one-edge stubs."""
    incident_in: Counter[str] = Counter()
    incident_out: Counter[str] = Counter()
    for edge in graph.edges.values():
        if edge.relation == "CONTAINS":
            continue
        if edge.source in graph.nodes and edge.target in graph.nodes:
            incident_out[edge.source] += 1
            incident_in[edge.target] += 1
    rows: list[dict] = []
    for key, node in graph.nodes.items():
        if node.kind in NON_SYMBOL_KINDS:
            continue
        if not node.name.strip() or node.name in IGNORE_SYMBOL_NAMES:
            continue
        degree = incident_in[key] + incident_out[key]
        if degree < 2 or degree < min_degree:
            continue
        rows.append({
            "id": key,
            "kind": node.kind,
            "name": node.name,
            "path": node.path,
            "line": node.line,
            "degree": degree,
            "in_degree": incident_in[key],
            "out_degree": incident_out[key],
        })
    rows.sort(key=lambda row: (-row["degree"], -row["in_degree"], row["path"], row["name"], row["id"]))
    return rows[:limit]


def surprising_connections(graph: Graph, *, limit: int = 20) -> list[dict]:
    """Cross-module edges that are the sole bridge between two modules or low-confidence."""
    grouped: dict[tuple[str, str], list] = defaultdict(list)
    for edge in graph.edges.values():
        if edge.relation == "CONTAINS":
            continue
        source = graph.nodes.get(edge.source)
        target = graph.nodes.get(edge.target)
        if source is None or target is None or not source.path or not target.path:
            continue
        source_module = _module_of(source.path)
        target_module = _module_of(target.path)
        if not source_module or not target_module or source_module == target_module:
            continue
        sorted_modules = sorted((source_module, target_module))
        pair = (sorted_modules[0], sorted_modules[1])
        grouped[pair].append((edge, source, target, source_module, target_module))
    rows: list[dict] = []
    for pair in sorted(grouped):
        entries = grouped[pair]
        for edge, source, target, source_module, target_module in entries:
            bucket = edge_source_bucket(edge.method)
            sole = len(entries) == 1
            low_confidence = bucket == "HEURISTIC"
            if not sole and not low_confidence:
                continue
            rows.append({
                "source": edge.source,
                "target": edge.target,
                "source_name": source.name,
                "target_name": target.name,
                "source_path": source.path,
                "target_path": target.path,
                "source_module": source_module,
                "target_module": target_module,
                "relation": edge.relation,
                "method": edge.method,
                "source_bucket": bucket,
                "line": edge.line,
                "reason": "sole_bridge" if sole else "low_confidence",
                "confidence": "low" if low_confidence else "medium",
            })
    rows.sort(key=lambda row: (row["reason"] != "sole_bridge", row["source_module"], row["target_module"],
                               row["source_path"], row["line"], row["source"], row["target"]))
    return rows[:limit]


def _markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    return lines


def render_markdown(base_sha: str, scope: str, graph: Graph, edge_sources: dict,
                    gods: list[dict], bridges: list[dict], cycles: list[dict] | None = None) -> str:
    lines = [
        "# Architecture Graph Report",
        "",
        f"- Base revision: `{base_sha}`",
        f"- Scope: `{scope}`",
        f"- Nodes: **{len(graph.nodes)}** · Edges: **{len(graph.edges)}** · Diagnostics: **{len(graph.diagnostics)}**",
        "",
        "## Edge sources (SCIP / AST / HEURISTIC)",
        "",
    ]
    table_rows = [[bucket, str(edge_sources[bucket]["count"]), f"{edge_sources[bucket]['share'] * 100:.1f}%"]
                  for bucket in EDGE_SOURCE_BUCKETS]
    lines.extend(_markdown_table(["Source", "Edges", "Share"], table_rows))
    lines.extend(["", "## God nodes", ""])
    if gods:
        lines.extend(f"- `{row['name']}` ({row['kind']}) at `{row['path']}:{row['line']}` — "
                     f"degree {row['degree']} (in {row['in_degree']} / out {row['out_degree']})"
                     for row in gods)
    else:
        lines.append("_None detected._")
    lines.extend(["", "## Surprising connections", ""])
    if bridges:
        for row in bridges:
            lines.append(
                f"- `{row['source_name']}` (`{row['source_path']}`) → `{row['target_name']}` "
                f"(`{row['target_path']}`) — {row['relation']} via {row['method']} "
                f"({row['reason']}, {row['source_bucket']}, line {row['line']})"
            )
    else:
        lines.append("_None detected._")
    if cycles is not None:
        lines.extend(["", "## Import cycles", ""])
        if cycles:
            for cycle in cycles:
                lines.append(f"- {cycle.get('severity', 'unknown')} cycle ({cycle.get('cycle_size', '?')} nodes): "
                             + ", ".join(f"`{path}`" for path in cycle.get("files", ())))
        else:
            lines.append("_None detected._")
    lines.append("")
    return "\n".join(lines)


def build_graph_report(index: Index, *, revision: str | None = None, scope: str = ".",
                       limit: int = 20) -> dict:
    """Analyze the indexed snapshot graph and render a Markdown architecture report."""
    base = index.find(revision)
    scope_norm = repo_path(scope)
    graph = index.graph(base, None if scope_norm == "." else scope_norm)
    edge_counts = Counter(edge_source_bucket(edge.method) for edge in graph.edges.values())
    total_edges = sum(edge_counts.values())
    edge_sources = {
        bucket: {
            "count": edge_counts.get(bucket, 0),
            "share": round(edge_counts.get(bucket, 0) / total_edges, 4) if total_edges else 0.0,
        }
        for bucket in EDGE_SOURCE_BUCKETS
    }
    gods = god_nodes(graph, limit=limit)
    bridges = surprising_connections(graph, limit=limit)
    cycles: list[dict] = []
    try:
        from git_advisor.advisor.audit.cycles import detect_cycles

        cycles = detect_cycles(graph, scope=scope_norm, limit=limit, include_lazy=False)
    except Exception:  # pragma: no cover - report must degrade gracefully on exotic graphs
        cycles = []
    markdown = render_markdown(base["sha"], scope_norm, graph, edge_sources, gods, bridges, cycles)
    payload = {
        "schema": REPORT_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "index": index_identity(index),
        "base_sha": base["sha"],
        "scope": scope_norm,
        "nodes": len(graph.nodes),
        "edges": total_edges,
        "edge_sources": edge_sources,
        "god_nodes": gods,
        "surprising_connections": bridges,
        "cycles": cycles,
        "markdown": markdown,
    }
    return payload | {"packet_sha256": json_sha256({key: value for key, value in payload.items() if key != "packet_sha256"})}
