"""TypeScript extractor wrapper around the bundled typescript_graph.cjs compiler-API script."""

import json
from collections import defaultdict
from pathlib import Path
import re
import subprocess

from git_advisor.core.git import decode
from git_advisor.core.graph import Graph


NODE_EXTRACTOR = Path(__file__).with_name("typescript_graph.cjs")


def contract_path(path: str) -> str:
    return re.sub(r"\{[^}/]+\}", "{}", path.split("?", 1)[0].rstrip("/")) or "/"


def inspect_typescript(sources: dict[str, str]) -> dict:
    result = subprocess.run(["node", str(NODE_EXTRACTOR)], input=json.dumps(sources).encode("utf-8"),
                            capture_output=True, check=False)
    if result.returncode:
        detail = decode(result.stderr).strip()
        if "Cannot find module 'typescript'" in detail:
            raise ValueError(
                "TypeScript is required for frontend analysis. Run `npm ci` at the repository root "
                "(or install git-advisor[polyglot])."
            )
        raise ValueError(f"TypeScript analysis failed: {detail}")
    return json.loads(result.stdout)


def link_typescript(graph: Graph, files: dict[str, str], facts: dict) -> None:
    def symbol_key(path: str, name: str | None) -> str:
        return f"{files[path]}::{name}" if name else files[path]

    for item in facts["symbols"]:
        path = item["path"]
        key = symbol_key(path, item["name"])
        graph.add_node(key, item["kind"], item["name"], path, item["line"])
        graph.add_edge(symbol_key(path, item["owner"]), "CONTAINS", key, path, item["line"], "typescript-ast")
    for item in facts["imports"]:
        path = item["path"]
        graph.add_edge(files[path], "IMPORTS", files[item["target"]], path, item["line"], "typescript-import")
    for item in facts["calls"]:
        path = item["path"]
        target = item["target"]
        graph.add_edge(symbol_key(path, item["owner"]), "CALLS", symbol_key(target["path"], target["name"]),
                       path, item["line"], "typescript-symbol")
    graph.diagnostics.extend(facts["diagnostics"])

    endpoints: dict[tuple[str, str], list[str]] = defaultdict(list)
    handler_counts: dict[str, int] = defaultdict(int)
    for edge in graph.edges.values():
        if edge.relation == "HANDLED_BY":
            handler_counts[edge.source] += 1
    for node in graph.nodes.values():
        if node.kind == "endpoint":
            method, _, path = node.name.partition(" ")
            endpoints[method, contract_path(path)].append(node.id)
    for item in facts["requests"]:
        path, line, method, url = item["path"], item["line"], item["method"], item["url"]
        owner = symbol_key(path, item["owner"])
        verb = f"{method} {url}"
        request = graph.add_node(f"{owner}::request:{verb}", "request", verb, path, line)
        graph.add_edge(owner, "SENDS", request, path, line, "typescript-http")
        matches = endpoints.get((method, contract_path(url)), []) if url.startswith("/") and not url.startswith("//") else []
        exact = [key for key in matches if graph.nodes[key].name == f"{method} {url.split('?', 1)[0]}"]
        matches = exact or matches
        if len(matches) == 1 and handler_counts[matches[0]] == 1:
            graph.add_edge(request, "REQUESTS", matches[0], path, line, "http-method-path")
        else:
            graph.diagnostic(path, line, "ambiguous_request" if matches else "unresolved_request", verb)
