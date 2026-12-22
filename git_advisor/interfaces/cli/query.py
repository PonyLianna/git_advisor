"""Product graph/embedding query commands (graph, diff, embed, trajectory, history, inventory)."""

from __future__ import annotations

from collections import Counter
from json import dumps as json_dumps, loads as json_loads
from pathlib import Path
import json
from tempfile import NamedTemporaryFile

from git_advisor.core.graph import DIMENSIONS, ENCODER_VERSION, embed, embedding_delta, graph_delta
from git_advisor.core.index import Index, index_identity
from git_advisor.core import structure_embedding


def vector(index: Index, row, scope: str | None, hops: int) -> list[int]:
    return embed(index.graph(row, scope, hops)) if scope else json.loads(row["vector"])


def save_space(destination: Path, space: dict) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        temporary.write_text(json_dumps(space, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_embedding_result(args, result: dict) -> dict:
    if args.output is None:
        return result
    if args.output.resolve() == args.db.resolve():
        raise ValueError("Save the embedding to a path separate from the SQLite index.")
    save_space(args.output, result)
    return {"file": str(args.output.resolve()), "encoder": result["encoder"],
            "structure_encoder": result.get("structure", {}).get("encoder")}


def query_index(index: Index, args) -> dict:
    if args.command == "explore":
        from git_advisor.application.explore import explore

        result = explore(
            index, query=getattr(args, "query", "") or "", symbol=getattr(args, "symbol", None),
            file=getattr(args, "file", None), revision=getattr(args, "revision", None),
            scope=getattr(args, "scope", ".") or ".", max_tokens=getattr(args, "max_tokens", 2400),
            databases=tuple(getattr(args, "databases", ()) or ()),
            workspace=getattr(args, "workspace", None),
            primary_database=getattr(args, "db", None),
        )
        output = getattr(args, "output", None)
        if output is not None:
            from git_advisor.core.artifacts import write_record

            saved = write_record(output, result)
            return saved | {"schema": result["schema"], "base": result["base"],
                            "targets": [t["symbol"] for t in result.get("targets", [])],
                            "packet_sha256": result["packet_sha256"]}
        return result
    scope = args.scope.replace("\\", "/") if args.scope else None
    hops = args.hops
    if args.command == "graph":
        row = index.find(args.revision)
        return {"revision": row["sha"], "scope": scope} | index.graph(row, scope, hops).as_record()
    if args.command == "history":
        rows = index.rows()
        commits = []
        for row in rows:
            record = json.loads(row["commit_record"])
            commits.append({"position": record.get("position"), "sha": record.get("sha"),
                            "subject": record.get("subject"), "timestamp": record.get("timestamp"),
                            "parents": record.get("parents", []),
                            "changes": len(json.loads(row["changes"]))})
        return {"schema": "history-v1", "count": len(commits), "commits": commits}
    if args.command == "inventory":
        row = index.find(args.revision)
        graph = index.graph(row, scope, hops)
        kinds = Counter(node.kind for node in graph.nodes.values())
        paths = {node.path for node in graph.nodes.values() if node.kind == "file"}
        return {"revision": row["sha"], "scope": scope, "files": len(paths), "nodes": len(graph.nodes),
                "edges": len(graph.edges), "node_kinds": dict(sorted(kinds.items()))}
    if args.command == "diff":
        before, after = index.find(args.before), index.find(args.after)
        prior_graph, next_graph = index.graph(before, scope, hops), index.graph(after, scope, hops)
        prior_vector = embed(prior_graph) if scope else json.loads(before["vector"])
        next_vector = embed(next_graph) if scope else json.loads(after["vector"])
        delta, distance = embedding_delta(next_vector, prior_vector)
        result = {"before": before["sha"], "after": after["sha"], "scope": scope,
                  "encoder": ENCODER_VERSION, "delta_vector": delta, "delta_l2": distance} | graph_delta(prior_graph, next_graph)
        if args.structure:
            exact = structure_embedding.displacement(structure_embedding.coordinates(prior_graph),
                                                     structure_embedding.coordinates(next_graph))
            result["structure"] = {"encoder": structure_embedding.VERSION, "index": index_identity(index),
                                   **structure_embedding.movement(exact)}
        if args.against:
            earlier, later = (index.find(revision) for revision in args.against)
            reference, _ = embedding_delta(vector(index, later, scope, hops), vector(index, earlier, scope, hops))
            comparison = {"before": earlier["sha"], "after": later["sha"],
                          "motifs": structure_embedding.orientation(dict(enumerate(delta)), dict(enumerate(reference)))}
            if args.structure:
                reference_exact = structure_embedding.displacement(
                    structure_embedding.coordinates(index.graph(earlier, scope, hops)),
                    structure_embedding.coordinates(index.graph(later, scope, hops)))
                comparison["structure"] = structure_embedding.orientation(exact, reference_exact)
            result["comparison"] = comparison
        return save_embedding_result(args, result)
    metadata = {"encoder": ENCODER_VERSION, "dimensions": DIMENSIONS, "scope": scope, "hops": hops}
    if args.command == "embed":
        row = index.find(args.revision)
        result = metadata | {"revision": row["sha"], "vector": vector(index, row, scope, hops)}
        if args.structure:
            state = structure_embedding.coordinates(index.graph(row, scope, hops))
            result["structure"] = {"encoder": structure_embedding.VERSION, "index": index_identity(index),
                                   "coordinates": sorted(state)}
        return save_embedding_result(args, result)
    if args.command != "trajectory":
        raise ValueError(f"Unknown query command {args.command!r}.")
    snapshots = []
    prior_graph = None
    prior_vector = None
    prior_structure = None
    for row in index.rows():
        graph = index.graph(row, scope, hops)
        current = embed(graph) if scope else json.loads(row["vector"])
        item = json.loads(row["commit_record"]) | {"vector": current, "delta_vector": None,
                                                   "delta_l2": None, "structural_changes": None}
        if prior_graph is not None:
            difference, distance = embedding_delta(current, prior_vector)
            changes = graph_delta(prior_graph, graph)
            item.update(delta_vector=difference, delta_l2=distance,
                        structural_changes={kind: len(records) for kind, records in changes.items()})
        if args.structure:
            structure = structure_embedding.coordinates(graph)
            if prior_structure is None:
                metadata["structure"] = {"encoder": structure_embedding.VERSION, "index": index_identity(index),
                                         "initial": sorted(structure)}
                item["structure_movement"] = None
            else:
                item["structure_movement"] = structure_embedding.movement(structure_embedding.displacement(prior_structure, structure))
            prior_structure = structure
        snapshots.append(item)
        prior_graph, prior_vector = graph, current
    return save_embedding_result(args, metadata | {"snapshots": snapshots})
