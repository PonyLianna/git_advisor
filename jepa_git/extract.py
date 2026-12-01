import ast
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

from .git import FileChange, Repository, TreeEntry, decode, supports_syntax
from .graph import Graph
from .native_graph import NativeGraph, language as native_language
from .python_graph import PythonGraph


EXTRACTOR_VERSION = "architecture-v1.3"
NODE_EXTRACTOR = Path(__file__).with_name("typescript_graph.cjs")


def file_lineages(paths: dict[str, TreeEntry], previous: dict[str, str],
                  changes: list[FileChange], sha: str) -> dict[str, str]:
    moved = {change.path: previous[change.previous_path] for change in changes
             if change.status.startswith("R") and change.previous_path in previous}
    replacements = {change.path for change in changes if change.status.startswith(("A", "C"))}
    return {
        path: moved.get(path) or (previous.get(path) if path not in replacements else None) or f"file:{path}@{sha}"
        for path in paths
    }


def contract_path(path: str) -> str:
    return re.sub(r"\{[^}/]+\}", "{}", path.split("?", 1)[0].rstrip("/")) or "/"


def inspect_typescript(sources: dict[str, str]) -> dict:
    result = subprocess.run(["node", str(NODE_EXTRACTOR)], input=json.dumps(sources).encode("utf-8"),
                            capture_output=True, check=False)
    if result.returncode:
        detail = decode(result.stderr).strip()
        if "Cannot find module 'typescript'" in detail:
            raise ValueError("TypeScript is required for frontend analysis. Run npm ci in this project.")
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


class Extractor:
    def __init__(self, repo: Repository):
        self.repo = repo
        self.native = NativeGraph()
        self.version = EXTRACTOR_VERSION + self.native.identity
        self.blobs: dict[str, bytes] = {}
        self.python: dict[str, ast.Module | SyntaxError] = {}
        self.typescript_paths: dict[str, str] = {}
        self.typescript_facts: dict = {}

    def build(self, paths: dict[str, TreeEntry], files: dict[str, str]) -> Graph:
        syntax_blobs = {entry.oid for path, entry in paths.items() if entry.kind == "file"
                        and (supports_syntax(path) or (self.native.parsers and native_language(path)))}
        self.blobs.update(self.repo.blobs(sorted(syntax_blobs - self.blobs.keys())))
        graph = Graph()
        syntax = {}
        native = {}
        missing_native = []
        typescript: dict[str, str] = {}
        for path, entry in sorted(paths.items()):
            key = files[path]
            graph.add_node(key, entry.kind, PurePosixPath(path).name, path, 1)
            directory = PurePosixPath(path).parent
            child = key
            while True:
                directory_path = str(directory)
                ident = graph.add_node(f"module:{directory_path}", "module", directory.name or ".", directory_path, 1)
                graph.add_edge(ident, "CONTAINS", child, directory_path, 1, "git-tree")
                if directory_path == ".":
                    break
                directory = directory.parent
                child = ident
            if entry.kind != "file":
                continue
            oid = entry.oid
            if native_language(path):
                if self.native.parsers:
                    native[path] = self.native.inspect(path, oid, self.blobs[oid])
                else:
                    missing_native.append(path)
                continue
            if not supports_syntax(path):
                continue
            if path.endswith(".py"):
                if oid not in self.python:
                    try:
                        self.python[oid] = ast.parse(self.blobs[oid])
                    except SyntaxError as error:
                        self.python[oid] = error
                tree = self.python[oid]
                if isinstance(tree, SyntaxError):
                    graph.diagnostic(path, tree.lineno or 1, "syntax_error", tree.msg)
                else:
                    syntax[path] = tree
            else:
                typescript[path] = oid
        PythonGraph(graph, files, syntax).build()
        if native:
            self.native.link(graph, files, native)
        if missing_native:
            graph.diagnostic(missing_native[0], 1, "native_parser_unavailable",
                             f"Install requirements-native.txt for syntax analysis of {len(missing_native)} C and C++ files.")
        if typescript:
            if typescript != self.typescript_paths:
                self.typescript_facts = inspect_typescript({path: decode(self.blobs[oid]) for path, oid in typescript.items()})
                self.typescript_paths = typescript
            link_typescript(graph, files, self.typescript_facts)
        return graph
