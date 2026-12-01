from collections import Counter
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

from .documents import SCHEMA as DOCUMENT_SCHEMA, capture
from .extract import Extractor, file_lineages
from .native_graph import language as native_language
from .git import Repository, supports_syntax
from .graph import Graph, embed
from .reuse_catalog import SCHEMA as REUSE_SCHEMA, capture_catalog
from .snapshots import load_graph


SCHEMA = """
CREATE TABLE IF NOT EXISTS jepa_index (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    settings TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jepa_snapshots (
    position INTEGER PRIMARY KEY,
    sha TEXT UNIQUE NOT NULL,
    commit_record TEXT NOT NULL,
    changes TEXT NOT NULL,
    graph TEXT NOT NULL,
    lineages TEXT NOT NULL,
    vector TEXT NOT NULL
);
"""


def encode(record) -> str:
    return json.dumps(record, separators=(",", ":"), sort_keys=True)


def write_index(database: Path, repo: Repository, ref: str, start: str | None,
                limit: int | None, prefixes: tuple[str, ...], *,
                source_key: str | None = None, source_name: str | None = None) -> dict:
    tip = repo.resolve(ref)
    shas = repo.history(tip, repo.resolve(start) if start else None, limit)
    extractor = Extractor(repo)
    settings = encode({"source_key": source_key or repo.git_dir, "source_name": source_name or str(repo.path),
                       "paths": prefixes, "extractor": extractor.version})
    database.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(database)) as connection:
        connection.executescript(SCHEMA + DOCUMENT_SCHEMA + REUSE_SCHEMA)
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            cached = connection.execute("SELECT settings FROM jepa_index WHERE id = 1").fetchone()
            indexed = [row[0] for row in connection.execute("SELECT sha FROM jepa_snapshots ORDER BY position")]
            reuse = len(indexed) if cached == (settings,) and shas[:len(indexed)] == indexed else 0
            if not reuse:
                connection.execute("DELETE FROM jepa_snapshots")
                connection.execute("DELETE FROM jepa_reuse_catalog")
                connection.execute("INSERT OR REPLACE INTO jepa_index VALUES (1, ?)", (settings,))
            previous = {}
            if reuse:
                previous = json.loads(connection.execute(
                    "SELECT lineages FROM jepa_snapshots WHERE sha = ?", (indexed[-1],)
                ).fetchone()[0])
            tip_files = None
            for position in range(reuse, len(shas)):
                sha = shas[position]
                commit = repo.commit(sha)
                parent_available = bool(commit.parents)
                if parent_available and position == 0 and repo.shallow:
                    try:
                        repo.resolve(commit.parents[0])
                    except ValueError:
                        parent_available = False
                changes = repo.changes(commit, parent_available)
                record = asdict(commit) | {"position": position, "boundary": position == 0,
                                          "parent_available": parent_available}
                paths = repo.files(sha, prefixes)
                if sha == tip:
                    tip_files = paths
                lineages = file_lineages(paths, previous, changes, sha)
                graph = extractor.build(paths, lineages)
                connection.execute("INSERT INTO jepa_snapshots VALUES (?, ?, ?, ?, ?, ?, ?)", (
                    position, sha, encode(record), encode([asdict(change) for change in changes]),
                    encode(graph.as_record()), encode(lineages), encode(embed(graph)),
                ))
                previous = lineages
            documents = capture(connection, repo, tip, tip_files if not prefixes else None)
            capture_catalog(connection, repo, tip, prefixes, tip_files)

    return {"database": str(database.resolve()), "first": shas[0], "tip": tip, "commits": len(shas),
            "indexed": len(shas) - reuse, "reused": reuse, "paths": list(prefixes), "documents": documents}


class Index:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self.connection.row_factory = sqlite3.Row
        self._compact_cache: dict[int, Graph] = {}

    def rows(self):
        return self.connection.execute("SELECT * FROM jepa_snapshots ORDER BY position")

    def settings(self) -> dict:
        saved = self.connection.execute("SELECT settings FROM jepa_index WHERE id = 1").fetchone()
        return json.loads(saved[0]) if saved else {}

    def description(self) -> dict:
        settings = self.settings()
        return {"source": settings.get("source_name", settings.get("git_dir")), "paths": settings.get("paths", []),
                "revisions": [json.loads(row[0]) for row in self.connection.execute(
                    "SELECT commit_record FROM jepa_snapshots ORDER BY position DESC"
                )]}

    def find(self, revision: str | None) -> sqlite3.Row:
        if revision is None or revision == "HEAD":
            row = self.connection.execute("SELECT * FROM jepa_snapshots ORDER BY position DESC LIMIT 1").fetchone()
            if row is not None:
                return row
            raise ValueError("The index has no snapshots.")
        rows = self.connection.execute("SELECT * FROM jepa_snapshots WHERE substr(sha, 1, ?) = ? LIMIT 2",
                                       (len(revision), revision.lower())).fetchall()
        if not rows:
            raise ValueError(f"Revision {revision!r} is outside the index. Use an indexed commit SHA.")
        if len(rows) != 1:
            raise ValueError(f"Revision prefix {revision!r} is ambiguous.")
        return rows[0]

    def graph(self, row: sqlite3.Row, scope: str | None = None, hops: int = 0) -> Graph:
        return load_graph(self.connection, row["graph"], scope, hops, self._compact_cache)

    def inventory(self, revision: str | None) -> dict:
        row = self.find(revision)
        graph = self.graph(row)
        extractor = json.loads(self.connection.execute("SELECT settings FROM jepa_index WHERE id = 1").fetchone()[0])["extractor"]
        files = [node.path for node in graph.nodes.values() if node.kind == "file"]
        syntax_errors = {d["path"] for d in graph.diagnostics if d["kind"] == "syntax_error"}
        actions = Counter()
        transitions = Counter()
        records = self.connection.execute("SELECT position, commit_record, changes FROM jepa_snapshots")
        for record in records:
            if record["position"] > row["position"]:
                continue
            actions[json.loads(record["commit_record"])["action"] or "unlabeled"] += 1
            transitions.update(change["status"][0] for change in json.loads(record["changes"]))
        return {
            "revision": row["sha"],
            "files": dict(Counter(Path(path).suffix for path in files)),
            "parseable_files": sum(supports_syntax(path) and path not in syntax_errors for path in files),
            "native_adapter": {"enabled_when_indexed": "+native-v" in extractor,
                               "eligible_files": dict(Counter(dialect for path in files if (dialect := native_language(path)))),
                               "partial_files": sum(item["kind"] == "native_partial_parse" for item in graph.diagnostics)},
            "node_kinds": dict(Counter(node.kind for node in graph.nodes.values())),
            "relations": dict(Counter(edge.relation for edge in graph.edges.values())),
            "diagnostics": dict(Counter(diagnostic["kind"] for diagnostic in graph.diagnostics)),
            "action_labels": dict(actions), "file_change_types": dict(transitions),
        }
