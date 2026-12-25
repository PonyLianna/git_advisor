from collections import Counter
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from git_advisor.core.census import is_excluded, load_config
from git_advisor.core.documents import SCHEMA as DOCUMENT_SCHEMA, capture
from git_advisor.extractors.base import Extractor, file_lineages
from git_advisor.extractors.native_cpp import language as native_language
from git_advisor.domain.notebook import MAX_NOTEBOOK_BYTES, is_notebook_noise_change, is_notebook_path
from git_advisor.core.git import Repository, decode, supports_syntax
from git_advisor.core.graph import Graph, embed
from git_advisor.extractors.scip_overlay import apply_scip_overlay, parse_scip
from git_advisor.core.snapshots import fast_json_loads, load_graph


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
CREATE TABLE IF NOT EXISTS git_advisor_cross_imports (
    sha TEXT NOT NULL,
    path TEXT NOT NULL,
    module TEXT NOT NULL,
    imported TEXT NOT NULL DEFAULT '',
    line INTEGER NOT NULL,
    PRIMARY KEY (sha, path, module, imported, line)
);
"""


_PACKAGE_NOISE_ROOTS = frozenset({
    "tests", "test", "testing", "docs", "doc", "benchmarks", "scripts", "fixtures",
    "__pycache__", "node_modules", "vendor", "dist", "build", "examples", "example",
})


def normalize_package_name(value: str) -> str:
    """Normalize a project/package/module name to its importable Python-ish spelling."""
    return re.sub(r"[^a-z0-9_]+", "_", str(value).strip().lower().replace("-", "_").replace(".", "_")).strip("_")


def _discover_packages(repo: Repository, tip: str, prefixes: tuple[str, ...]) -> list[str]:
    """Collect package names visible without checking out the repository."""
    names: set[str] = set()

    def _show(rel: str) -> str | None:
        try:
            return decode(repo.run("show", f"{tip}:{rel}"))
        except (OSError, ValueError):
            return None

    pyproject = _show("pyproject.toml")
    if pyproject:
        data: dict = {}
        try:
            import tomllib
            data = tomllib.loads(pyproject)
        except Exception:
            match = re.search(r'(?m)^\s*name\s*=\s*["\']([^"\']+)["\']', pyproject)
            if match:
                data = {"project": {"name": match.group(1)}}
        project = data.get("project") if isinstance(data, dict) else None
        if isinstance(project, dict) and project.get("name"):
            names.add(normalize_package_name(str(project["name"])))
        poetry = ((data.get("tool") or {}).get("poetry") if isinstance(data, dict) else None)
        if isinstance(poetry, dict) and poetry.get("name"):
            names.add(normalize_package_name(str(poetry["name"])))

    package_json = _show("package.json")
    if package_json:
        try:
            payload = json.loads(package_json)
        except json.JSONDecodeError:
            payload = {}
        raw = payload.get("name") if isinstance(payload, dict) else None
        if raw:
            names.add(normalize_package_name(str(raw).rsplit("/", 1)[-1]))

    try:
        entries = repo.files(tip, prefixes)
    except (OSError, ValueError):
        entries = {}
    for path in entries:
        if not path.casefold().endswith((".py", ".pyi", ".ipynb", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java", ".cs", ".rb", ".php")):
            continue
        parts = path.replace("\\", "/").split("/")
        if len(parts) < 2:
            continue
        root = parts[1] if parts[0] in {"src", "lib"} and len(parts) > 2 else parts[0]
        if root and not root.startswith(".") and root.casefold() not in _PACKAGE_NOISE_ROOTS:
            normalized = normalize_package_name(root)
            if normalized:
                names.add(normalized)
    return sorted(name for name in names if name)


def _notebook_change_is_noise(repo: Repository, parent_sha: str, change, paths: dict) -> bool:
    """Filter .ipynb modifications that only touch outputs/metadata/execution_count."""
    if not change.status.startswith("M") or not is_notebook_path(change.path):
        return False
    entry = paths.get(change.path)
    if entry is None or entry.kind != "file":
        return False
    try:
        current_size = repo.blob_sizes([entry.oid]).get(entry.oid, MAX_NOTEBOOK_BYTES + 1)
        if current_size > MAX_NOTEBOOK_BYTES:
            return False
        raw_parent_size = decode(repo.run("cat-file", "-s", f"{parent_sha}:{change.path}")).strip()
        if int(raw_parent_size) > MAX_NOTEBOOK_BYTES:
            return False
        after = repo.blobs([entry.oid])[entry.oid]
        before = repo.run("show", f"{parent_sha}:{change.path}")
    except (OSError, ValueError, KeyError):
        return False
    return is_notebook_noise_change(before, after)


def _extract_ast_imports(tree) -> list[tuple[str, str, int]]:
    """Return `(module, imported_symbol_or_empty, line)` for external imports in a Python AST."""
    import ast as _ast

    found: list[tuple[str, str, int]] = []
    if tree is None or isinstance(tree, SyntaxError):
        return found
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            for alias in node.names:
                found.append((alias.name, "", getattr(node, "lineno", 1)))
        elif isinstance(node, _ast.ImportFrom):
            if getattr(node, "level", 0):
                continue
            module = node.module or ""
            if not module:
                continue
            for alias in node.names:
                found.append((module, "" if alias.name == "*" else alias.name, getattr(node, "lineno", 1)))
    return sorted(set(found))


def _tip_imports(extractor: Extractor, paths: dict) -> list[tuple[str, str, str, int]]:
    """Extract import facts from the tip's already-parsed Python ASTs (zero extra repo reads)."""
    rows: list[tuple[str, str, str, int]] = []
    for path, entry in sorted(paths.items()):
        if entry.kind != "file" or not path.casefold().endswith((".py", ".pyi", ".ipynb")):
            continue
        tree = extractor.python.get(entry.oid)
        for module, imported, line in _extract_ast_imports(tree):
            rows.append((path, module, imported, line))
    return sorted(set(rows))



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
        "packages": _discover_packages(repo, tip, prefixes),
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
            tip_imports: list[tuple[str, str, str, int]] = []
            tip_imports_written = False
            for position in range(reuse, len(shas)):
                sha = shas[position]
                commit = repo.commit(sha)
                parent_available = bool(commit.parents)
                if parent_available and position == 0 and repo.shallow:
                    try:
                        repo.resolve(commit.parents[0])
                    except ValueError:
                        parent_available = False
                raw_changes = repo.changes(commit, parent_available)
                record = asdict(commit) | {"position": position, "boundary": position == 0,
                                          "parent_available": parent_available}
                paths = repo.files(sha, prefixes)
                if merged_excludes:
                    paths = {path: entry for path, entry in paths.items()
                             if not is_excluded(path, merged_excludes)}
                if sha == tip:
                    tip_files = paths
                changes = raw_changes
                if parent_available and commit.parents:
                    changes = [
                        change for change in raw_changes
                        if not _notebook_change_is_noise(repo, commit.parents[0], change, paths)
                    ]
                lineages = file_lineages(paths, previous, changes, sha)
                graph = extractor.build(paths, lineages)
                if sha == tip:
                    tip_imports = _tip_imports(extractor, paths)
                    tip_imports_written = True
                if sha == tip and scip_documents is not None:
                    apply_scip_overlay(graph, scip_documents)
                connection.execute("INSERT INTO git_advisor_snapshots VALUES (?, ?, ?, ?, ?, ?, ?)", (
                    position, sha, encode(record), encode([asdict(change) for change in changes]),
                    encode(graph.as_record()), encode(lineages), encode(embed(graph)),
                ))
                previous = lineages
            if tip_imports_written:
                connection.execute("DELETE FROM git_advisor_cross_imports WHERE sha = ?", (tip,))
                connection.executemany(
                    "INSERT OR IGNORE INTO git_advisor_cross_imports (sha, path, module, imported, line) VALUES (?, ?, ?, ?, ?)",
                    [(tip, path, module, imported, line) for path, module, imported, line in tip_imports],
                )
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
    settings = fast_json_loads(stored[0])
    return {"first_revision": first["sha"], "extractor": settings["extractor"], "paths": settings["paths"]}


class Index:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self.connection.row_factory = sqlite3.Row
        self._compact_cache: dict[int, Graph] = {}
        self._graph_cache: dict[tuple, Graph] = {}
        self._settings_cache: tuple[int, dict] | None = None

    def rows(self):
        return self.connection.execute("SELECT * FROM git_advisor_snapshots ORDER BY position")

    def settings(self) -> dict:
        changes = int(getattr(self.connection, "total_changes", 0))
        cached = self._settings_cache
        if cached is not None and cached[0] == changes:
            return dict(cached[1])
        saved = self.connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()
        data = fast_json_loads(saved[0]) if saved else {}
        self._settings_cache = (changes, data)
        return dict(data)

    def description(self) -> dict:
        settings = self.settings()
        from git_advisor.core.issues import issue_count
        return {"source": settings.get("source_name", settings.get("git_dir")), "paths": settings.get("paths", []),
                "revisions": [fast_json_loads(row[0]) for row in self.connection.execute(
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
        key = (row["sha"], scope, int(hops))
        cached = self._graph_cache.get(key)
        if cached is not None:
            return cached
        graph = load_graph(self.connection, row["graph"], scope, hops, self._compact_cache)
        if len(self._graph_cache) >= 16:
            self._graph_cache.clear()
        self._graph_cache[key] = graph
        return graph

    def cross_imports(self, sha: str) -> list[dict]:
        """Return import facts captured at index time for a snapshot (additive table; empty on old indexes)."""
        try:
            rows = self.connection.execute(
                "SELECT path, module, imported, line FROM git_advisor_cross_imports "
                "WHERE sha = ? ORDER BY path, line, module, imported",
                (sha,),
            ).fetchall()
        except sqlite3.Error:
            return []
        return [{"path": row["path"], "module": row["module"], "imported": row["imported"],
                 "line": int(row["line"])} for row in rows]

    def inventory(self, revision: str | None) -> dict:
        row = self.find(revision)
        graph = self.graph(row)
        extractor = fast_json_loads(self.connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()[0])["extractor"]
        files = [node.path for node in graph.nodes.values() if node.kind == "file"]
        syntax_errors = {d["path"] for d in graph.diagnostics if d["kind"] == "syntax_error"}
        actions = Counter()
        transitions = Counter()
        records = self.connection.execute("SELECT position, commit_record, changes FROM git_advisor_snapshots")
        for record in records:
            if record["position"] > row["position"]:
                continue
            actions[fast_json_loads(record["commit_record"])["action"] or "unlabeled"] += 1
            transitions.update(change["status"][0] for change in fast_json_loads(record["changes"]))
        return {
            "revision": row["sha"],
            "files": dict(Counter(Path(path).suffix for path in files)),
            "parseable_files": sum((supports_syntax(path) or is_notebook_path(path)) and path not in syntax_errors for path in files),
            "native_adapter": {"enabled_when_indexed": "+native-v" in extractor,
                               "eligible_files": dict(Counter(dialect for path in files if (dialect := native_language(path)))),
                               "partial_files": sum(item["kind"] == "native_partial_parse" for item in graph.diagnostics)},
            "node_kinds": dict(Counter(node.kind for node in graph.nodes.values())),
            "relations": dict(Counter(edge.relation for edge in graph.edges.values())),
            "diagnostics": dict(Counter(diagnostic["kind"] for diagnostic in graph.diagnostics)),
            "action_labels": dict(actions), "file_change_types": dict(transitions),
        }
