"""Capture top-level Python call contracts from an immutable Git tree."""

import ast
from collections import defaultdict
import json

SCHEMA = """
CREATE TABLE IF NOT EXISTS git_advisor_reuse_catalog (
    sha TEXT PRIMARY KEY,
    catalog TEXT NOT NULL
);
"""
MAX_SOURCE_BYTES = 512 * 1024


def callable_records(path: str, tree: ast.Module) -> list[dict]:
    definitions = defaultdict(list)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions[node.name].append(node)
    cards = []
    for name, nodes in definitions.items():
        # Multiple definitions can describe different invocation contracts.
        if len(nodes) != 1 or not isinstance((node := nodes[0]), ast.FunctionDef):
            continue
        annotation = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
        signature = f"({ast.unparse(node.args)}){annotation}"
        description = (ast.get_docstring(node) or "").split("\n\n", 1)[0]
        cards.append({"ref": f"{path}::{name}", "path": path, "name": name, "line": node.lineno,
                      "signature": signature, "description": " ".join(description.split())[:300]})
    return cards


def scan_catalog(repo, sha: str, prefixes: tuple[str, ...], files=None) -> dict:
    entries = repo.files(sha, prefixes) if files is None else files
    paths = {path: entry.oid for path, entry in entries.items() if path.endswith(".py") and entry.kind == "file"}
    sizes = repo.blob_sizes(sorted(set(paths.values())))
    cards, skipped = [], []
    eligible = []
    for path, oid in sorted(paths.items()):
        if sizes.get(oid, MAX_SOURCE_BYTES + 1) > MAX_SOURCE_BYTES:
            skipped.append({"path": path, "reason": "source_unavailable_or_over_size_limit"})
        else:
            eligible.append((path, oid))
    for offset in range(0, len(eligible), 32):
        batch = eligible[offset:offset + 32]
        bodies = repo.blobs(sorted({oid for _, oid in batch}))
        for path, oid in batch:
            try:
                tree = ast.parse(bodies[oid], filename=path)
                cards.extend(callable_records(path, tree))
            except (SyntaxError, RecursionError) as error:
                skipped.append({"path": path, "reason": type(error).__name__})
    return {"python_files": len(paths), "skipped_files": skipped, "cards": cards}


def capture_catalog(connection, repo, sha: str, prefixes: tuple[str, ...], files=None) -> None:
    if connection.execute("SELECT 1 FROM git_advisor_reuse_catalog WHERE sha = ?", (sha,)).fetchone():
        return
    catalog = scan_catalog(repo, sha, prefixes, files)
    connection.execute("INSERT INTO git_advisor_reuse_catalog VALUES (?, ?)", (sha, json.dumps(catalog)))


def read_catalog(connection, sha: str) -> dict | None:
    if connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'git_advisor_reuse_catalog'").fetchone():
        row = connection.execute("SELECT catalog FROM git_advisor_reuse_catalog WHERE sha = ?", (sha,)).fetchone()
        if row is not None:
            return json.loads(row[0])
    return None
