"""Shared snapshot, compact-graph, commit-history, and canonical hashing primitives."""

from dataclasses import dataclass
from hashlib import sha256
import json
import sqlite3
import zlib

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover - graceful stdlib fallback
    _orjson = None

from git_advisor.core.graph import Graph


def fast_json_loads(raw: str | bytes | bytearray):
    """Fast JSON deserialization via orjson when installed, falling back to stdlib json."""
    return _orjson.loads(raw) if _orjson is not None else json.loads(raw)


def _norm_scope(scope: str) -> str:
    cleaned = scope.replace("\\", "/").strip().strip("/")
    return cleaned or "."


def _under(path: str, prefix: str) -> bool:
    return prefix in {"", "."} or path == prefix or path.startswith(prefix + "/")


@dataclass(frozen=True)
class CommitEntry:
    position: int
    sha: str
    subject: str
    files: tuple[str, ...]


def canonical_bytes(payload: dict) -> bytes:
    """Serialize a dict deterministically to UTF-8 ASCII JSON bytes."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def json_sha256(payload: dict) -> str:
    return sha256(canonical_bytes(payload)).hexdigest()


def compact_graph_id(raw_graph) -> int | None:
    if isinstance(raw_graph, int):
        return raw_graph
    if isinstance(raw_graph, str) and raw_graph.isdigit():
        return int(raw_graph)
    return None


def load_graph(connection: sqlite3.Connection, raw_graph, scope: str | None = None,
               hops: int = 0, cache: dict[int, Graph] | None = None) -> Graph:
    """Load a Graph from either standard JSON text or a compact zlib-compressed `compact_graphs` ID."""
    graph_id = compact_graph_id(raw_graph)
    if graph_id is not None:
        cached = cache.get(graph_id) if cache is not None else None
        if cached is None:
            blob = connection.execute("SELECT data FROM compact_graphs WHERE id = ?", (graph_id,)).fetchone()
            if blob is None:
                raise ValueError(f"Missing compact_graphs row for id {graph_id}.")
            cached = Graph.from_record(fast_json_loads(zlib.decompress(blob[0])))
            if cache is not None:
                if len(cache) >= 8:
                    cache.clear()
                cache[graph_id] = cached
        return cached.scope(scope, hops)
    return Graph.from_record(fast_json_loads(raw_graph)).scope(scope, hops)


def scoped_paths(changes: list[dict], scope: str, indexed_paths: list[str], *,
                 include_previous: bool = False) -> tuple[str, ...]:
    """Filter commit file changes to those inside both `scope` and `indexed_paths`."""
    fields = ("path", "previous_path") if include_previous else ("path",)
    paths = set()
    for item in changes:
        for field in fields:
            path = item.get(field)
            if path and _under(path, scope) and (not indexed_paths or any(_under(path, prefix) for prefix in indexed_paths)):
                paths.add(path)
    return tuple(sorted(paths))


def load_commit_history(index, cutoff_position: int, scope: str = ".") -> list[CommitEntry]:
    """Load strictly causal commit file-change records for positions `1..cutoff_position`."""
    scope = _norm_scope(scope)
    indexed_paths = index.settings().get("paths", [])
    rows = index.connection.execute(
        "SELECT position, sha, commit_record, changes FROM git_advisor_snapshots "
        "WHERE position > 0 AND position <= ? ORDER BY position",
        (cutoff_position,),
    ).fetchall()
    commits: list[CommitEntry] = []
    for row in rows:
        commit = fast_json_loads(row["commit_record"])
        changes = fast_json_loads(row["changes"])
        files = scoped_paths(changes, scope, indexed_paths)
        if files:
            commits.append(CommitEntry(row["position"], row["sha"], commit["subject"], files))
    return commits
