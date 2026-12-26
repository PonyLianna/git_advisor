import ast
from pathlib import PurePosixPath

from git_advisor.core.git import FileChange, Repository, TreeEntry, decode, supports_syntax
from git_advisor.core.graph import Graph
from git_advisor.domain.notebook import MAX_NOTEBOOK_BYTES, is_notebook_path
from git_advisor.extractors.native_cpp import NativeGraph, language as native_language
from git_advisor.extractors.notebook import parse_notebook_tree
from git_advisor.extractors.python_ast import PythonGraph
from git_advisor.extractors.treesitter_universal import UniversalTreeSitterExtractor
from git_advisor.extractors.typescript import inspect_typescript, link_typescript


EXTRACTOR_VERSION = "architecture-v1.6"


def file_lineages(paths: dict[str, TreeEntry], previous: dict[str, str],
                  changes: list[FileChange], sha: str) -> dict[str, str]:
    moved = {change.path: previous[change.previous_path] for change in changes
             if change.status.startswith("R") and change.previous_path in previous}
    replacements = {change.path for change in changes if change.status.startswith(("A", "C"))}
    return {
        path: moved.get(path) or (previous.get(path) if path not in replacements else None) or f"file:{path}@{sha}"
        for path in paths
    }




class Extractor:
    def __init__(self, repo: Repository):
        self.repo = repo
        self.native = NativeGraph()
        self.universal = UniversalTreeSitterExtractor()
        self.version = EXTRACTOR_VERSION + self.native.identity + self.universal.identity
        self.blobs: dict[str, bytes] = {}
        self.python: dict[str, ast.Module | SyntaxError] = {}
        self.notebook_cache: dict[str, ast.Module | SyntaxError | None] = {}
        self.typescript_paths: dict[str, str] = {}
        self.typescript_facts: dict = {}

    def build(self, paths: dict[str, TreeEntry], files: dict[str, str]) -> Graph:
        universal_ready = self.universal.available()
        syntax_blobs = {entry.oid for path, entry in paths.items() if entry.kind == "file" and (
            supports_syntax(path)
            or is_notebook_path(path)
            or (self.native.parsers and native_language(path))
            or (universal_ready and self.universal.supports(path))
        )}
        notebook_oids = {
            entry.oid for path, entry in paths.items()
            if entry.kind == "file" and is_notebook_path(path)
        }
        new_blobs = syntax_blobs - self.blobs.keys()
        oversized_notebooks: set[str] = set()
        new_notebooks = notebook_oids & new_blobs
        if new_notebooks:
            sizes = self.repo.blob_sizes(sorted(new_notebooks))
            oversized_notebooks = {
                oid for oid in new_notebooks
                if sizes.get(oid, MAX_NOTEBOOK_BYTES + 1) > MAX_NOTEBOOK_BYTES
            }
        load_oids = sorted(new_blobs - oversized_notebooks)
        if load_oids:
            self.blobs.update(self.repo.blobs(load_oids))
        graph = Graph()
        syntax = {}
        native = {}
        missing_native = []
        typescript: dict[str, str] = {}
        universal_sources: dict[str, str] = {}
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
            if is_notebook_path(path):
                if oid in oversized_notebooks:
                    graph.diagnostic(path, 1, "notebook_too_large",
                                     f"Notebook exceeds {MAX_NOTEBOOK_BYTES} bytes; skipped.")
                    continue
                if oid not in self.notebook_cache:
                    self.notebook_cache[oid] = parse_notebook_tree(self.blobs[oid])
                tree = self.notebook_cache[oid]
                if tree is None:
                    continue
                if isinstance(tree, SyntaxError):
                    self.python[oid] = tree
                    graph.diagnostic(path, tree.lineno or 1, "syntax_error", tree.msg)
                else:
                    self.python[oid] = tree
                    syntax[path] = tree
                continue
            if native_language(path):
                if self.native.parsers:
                    native[path] = self.native.inspect(path, oid, self.blobs[oid])
                elif universal_ready and self.universal.supports(path):
                    universal_sources[path] = oid
                else:
                    missing_native.append(path)
                continue
            if not supports_syntax(path):
                if universal_ready and self.universal.supports(path):
                    universal_sources[path] = oid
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
            try:
                if typescript != self.typescript_paths:
                    self.typescript_facts = inspect_typescript(
                        {path: decode(self.blobs[oid]) for path, oid in typescript.items()})
                    self.typescript_paths = typescript
                link_typescript(graph, files, self.typescript_facts)
            except (OSError, ValueError) as error:
                if universal_ready:
                    universal_sources.update(typescript)
                else:
                    sample = next(iter(sorted(typescript)))
                    graph.diagnostic(
                        sample, 1, "typescript_parser_unavailable",
                        f"TypeScript/JavaScript analysis unavailable for {len(typescript)} file(s): {error} "
                        "Install TypeScript (npm ci at repo root) or git-advisor[polyglot].",
                    )
        if universal_sources:
            facts_by_path = {
                path: self.universal.extract_facts(path, self.blobs[oid])
                for path, oid in universal_sources.items()
            }
            self.universal.link(graph, files, facts_by_path)
        return graph
