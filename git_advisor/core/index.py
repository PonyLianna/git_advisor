from collections import Counter
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from git_advisor.core.census import is_excluded, load_config
from git_advisor.core.documents import SCHEMA as DOCUMENT_SCHEMA, capture
from git_advisor.extractors.base import Extractor, file_lineages
from git_advisor.extractors.native_cpp import language as native_language
from git_advisor.core.git import Repository, supports_syntax
from git_advisor.core.graph import Graph, embed
from git_advisor.extractors.scip_overlay import apply_scip_overlay, parse_scip
from git_advisor.core.snapshots import load_graph


SCHEMA = """
CREATE TABLE IF NOT EXISTS git_advisor_index (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    settings TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS git_advisor_snapshots (
    position INTEGER PRIMARY KEY,
    sha TEXT UNIQUE NOT NULL,
    commit_record TEXT NOT NULL,
    changes TEXT NOT NULL,
    graph TEXT NOT NULL,
    lineages TEXT NOT NULL,
    vector TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS git_advisor_issues (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT '',
    repo TEXT NOT NULL DEFAULT '',
    number INTEGER,
    kind TEXT NOT NULL DEFAULT 'issue',
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    labels TEXT NOT NULL DEFAULT '[]',
    created_at TEXT,
    updated_at TEXT,
    closed_at TEXT,
    merged_at TEXT,
    url TEXT NOT NULL DEFAULT '',
    files TEXT NOT NULL DEFAULT '[]',
    symbols TEXT NOT NULL DEFAULT '[]',
    payload TEXT NOT NULL DEFAULT '{}',
    imported_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_git_advisor_issues_created ON git_advisor_issues(created_at);
"""


def encode(record) -> str:
    return json.dumps(record, separators=(",", ":"), sort_keys=True)


def _scip_guard(database: Path, has_scip: bool, allow_scip_downgrade: bool) -> None:
    if has_scip or allow_scip_downgrade or not database.is_file():
        return
    uri = database.resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            row = connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()
    except sqlite3.Error:
        return
    if not row:
        return
    try:
        settings = json.loads(row[0])
    except (TypeError, json.JSONDecodeError):
        return
    covered = int(settings.get("scip_covered_files", 0) or 0)
    if covered > 0:
        raise ValueError(
            f"This index has {covered} SCIP-covered files from compiler-verified edges. "
            "Pass --scip <file> to keep them, or --allow-scip-downgrade to rebuild AST-only."
        )


def write_index(database: Path, repo: Repository, ref: str, start: str | None,
                limit: int | None, prefixes: tuple[str, ...], *,
                source_key: str | None = None, source_name: str | None = None,
                excludes: tuple[str, ...] = (), scip: Path | None = None,
                allow_scip_downgrade: bool = False) -> dict:
    _scip_guard(database, scip is not None, allow_scip_downgrade)
    scip_bytes = Path(scip).read_bytes() if scip is not None else None
    scip_documents = parse_scip(scip_bytes) if scip_bytes is not None else None
    if scip_documents is not None and not scip_documents:
        raise ValueError(f"SCIP index contains no documents: {scip}")
    scip_covered = len(scip_documents) if scip_documents is not None else 0
    scip_digest = sha256(scip_bytes).hexdigest() if scip_bytes is not None else None
    tip = repo.resolve(ref)
    shas = repo.history(tip, repo.resolve(start) if start else None, limit)
    config_excludes = tuple(load_config(repo.path).get("exclude", [])) if repo.path.is_dir() else ()
    merged_excludes = tuple(dict.fromkeys(
        [item for item in (*config_excludes, *excludes) if isinstance(item, str) and item.strip()]
    ))
    extractor = Extractor(repo)
    settings_dict = {
        "source_key": source_key or repo.git_dir, "source_name": source_name or str(repo.path),
        "paths": prefixes, "extractor": extractor.version,
        "excludes": list(merged_excludes), "scip_covered_files": scip_covered,
    }
    if scip_digest is not None:
        settings_dict["scip_sha256"] = scip_digest
    settings = encode(settings_dict)
    database.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(database)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute("PRAGMA cache_size=-32000")
        connection.execute("PRAGMA mmap_size=134217728")
        connection.executescript(SCHEMA + DOCUMENT_SCHEMA)
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            cached = connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()
            indexed = [row[0] for row in connection.execute("SELECT sha FROM git_advisor_snapshots ORDER BY position")]
            reuse = len(indexed) if cached == (settings,) and shas[:len(indexed)] == indexed else 0
            if not reuse:
                connection.execute("DELETE FROM git_advisor_snapshots")
                connection.execute("INSERT OR REPLACE INTO git_advisor_index VALUES (1, ?)", (settings,))
            previous = {}
            if reuse:
                previous = json.loads(connection.execute(
                    "SELECT lineages FROM git_advisor_snapshots WHERE sha = ?", (indexed[-1],)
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
                if merged_excludes:
                    paths = {path: entry for path, entry in paths.items()
                             if not is_excluded(path, merged_excludes)}
                if sha == tip:
                    tip_files = paths
                lineages = file_lineages(paths, previous, changes, sha)
                graph = extractor.build(paths, lineages)
                if sha == tip and scip_documents is not None:
                    apply_scip_overlay(graph, scip_documents)
                connection.execute("INSERT INTO git_advisor_snapshots VALUES (?, ?, ?, ?, ?, ?, ?)", (
                    position, sha, encode(record), encode([asdict(change) for change in changes]),
                    encode(graph.as_record()), encode(lineages), encode(embed(graph)),
                ))
                previous = lineages
            documents = capture(connection, repo, tip, tip_files if not prefixes else None)

    try:
        from git_advisor.application.outcomes import cache_outcomes
        cache_outcomes(database, scope=".", through=tip, horizon=10)
    except (OSError, ValueError, sqlite3.Error):
        pass
    return {"database": str(database.resolve()), "first": shas[0], "tip": tip, "commits": len(shas),
            "indexed": len(shas) - reuse, "reused": reuse, "paths": list(prefixes), "documents": documents}


def index_identity(index: "Index") -> dict:
    stored = index.connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()
    first = index.connection.execute("SELECT sha FROM git_advisor_snapshots ORDER BY position LIMIT 1").fetchone()
    if stored is None or first is None:
        raise ValueError("Index a repository before running this command.")
    settings = json.loads(stored[0])
    return {"first_revision": first["sha"], "extractor": settings["extractor"], "paths": settings["paths"]}


class Index:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self.connection.row_factory = sqlite3.Row
        self._compact_cache: dict[int, Graph] = {}

    def rows(self):
        return self.connection.execute("SELECT * FROM git_advisor_snapshots ORDER BY position")

    def settings(self) -> dict:
        saved = self.connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()
        return json.loads(saved[0]) if saved else {}

    def description(self) -> dict:
        settings = self.settings()
        from git_advisor.core.issues import issue_count
        return {"source": settings.get("source_name", settings.get("git_dir")), "paths": settings.get("paths", []),
                "revisions": [json.loads(row[0]) for row in self.connection.execute(
                    "SELECT commit_record FROM git_advisor_snapshots ORDER BY position DESC"
                )], "issues_count": issue_count(self.connection)}

    def find(self, revision: str | None) -> sqlite3.Row:
        if revision is None or revision == "HEAD":
            row = self.connection.execute("SELECT * FROM git_advisor_snapshots ORDER BY position DESC LIMIT 1").fetchone()
            if row is not None:
                return row
            raise ValueError("The index has no snapshots.")
        rows = self.connection.execute("SELECT * FROM git_advisor_snapshots WHERE substr(sha, 1, ?) = ? LIMIT 2",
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
        extractor = json.loads(self.connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()[0])["extractor"]
        files = [node.path for node in graph.nodes.values() if node.kind == "file"]
        syntax_errors = {d["path"] for d in graph.diagnostics if d["kind"] == "syntax_error"}
        actions = Counter()
        transitions = Counter()
        records = self.connection.execute("SELECT position, commit_record, changes FROM git_advisor_snapshots")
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
