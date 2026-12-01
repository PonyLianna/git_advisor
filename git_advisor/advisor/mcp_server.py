"""Zero-dependency Model Context Protocol (MCP) stdio server for the git_advisor Software World Model.

Exposes 6 structured tools over JSON-RPC 2.0 stdio (supporting both newline-delimited JSON and
Content-Length framing):
  - `git_advisor_list_indexes`        (read-only)  Discover local SQLite indexes under a directory
  - `git_advisor_advise`              (read-only)  Pre-change impact, risk, and compact LLM context forecast
  - `git_advisor_optimize_structure`  (read-only)  Structure-optimization v2 (AST clones, dead code, moves, cycles)
  - `git_advisor_select_tests`        (read-only)  Multi-signal targeted regression test selection
  - `git_advisor_verify_refactor`     (sandboxed)  Isolated `git archive` worktree verifier + live graph delta
  - `git_advisor_agent_loop`          (sandboxed)  Bounded Propose -> Verify -> Refine loop emitting CERTIFIED_SAFE edits
"""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from typing import BinaryIO

from ..index import Index
from ..placement import repo_path
from .advise import advise
from .agent_loop import run_agent_loop
from .structure_audit import optimize_structure
from .test_selector import select_tests
from .verifier import record_verification, verify_refactor


PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "git-advisor", "version": "0.1.0"}

READ_ONLY_TOOL_SCHEMAS = [
    {
        "name": "git_advisor_list_indexes",
        "description": "List available git_advisor SQLite indexes under a directory (with repo source, snapshot count, and tip SHA) so you can pass any index to the other tools via `database`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "root_dir": {"type": "string", "description": "Directory to scan for .sqlite indexes (defaults to current working directory)."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "description": "Maximum indexes to return (default 20)."},
            },
        },
    },
    {
        "name": "git_advisor_advise",
        "description": "Forecast affected files, blast radius, and shift-aware regression risk from a natural-language change intent.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "database": {"type": "string", "description": "Optional path to a git_advisor .sqlite index (overrides server default --db)."},
                "intent": {"type": "string", "description": "Natural-language description of the planned change or issue."},
                "scope": {"type": "string", "description": "Repository-relative directory scope (default '.')."},
                "revision": {"type": "string", "description": "Optional base commit SHA or prefix."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "description": "Number of ranked candidate files (default 5)."},
                "anchors": {"type": "array", "items": {"type": "string"}, "description": "Optional known anchor file paths."},
                "llm_context": {"type": "boolean", "description": "Return compact token-efficient LLM context (default true)."},
            },
            "required": ["intent"],
        },
    },
    {
        "name": "git_advisor_optimize_structure",
        "description": "Detect AST-body code clones, unreferenced dead functions, misplaced files, and import cycles, ranked by risk-adjusted utility.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "database": {"type": "string", "description": "Optional path to a git_advisor .sqlite index (overrides server default --db)."},
                "scope": {"type": "string", "description": "Repository-relative directory scope (default '.')."},
                "revision": {"type": "string", "description": "Optional base commit SHA or prefix."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 30, "description": "Max ranked candidates (default 10)."},
                "llm_context": {"type": "boolean", "description": "Return compact token-efficient plan (default true)."},
            },
        },
    },
    {
        "name": "git_advisor_select_tests",
        "description": "Select minimal targeted regression test files covering touched files, symbols, or an optimize-structure candidate ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "database": {"type": "string", "description": "Optional path to a git_advisor .sqlite index (overrides server default --db)."},
                "touched_files": {"type": "array", "items": {"type": "string"}, "description": "Touched source file paths."},
                "touched_symbols": {"type": "array", "items": {"type": "string"}, "description": "Touched symbol names."},
                "candidate_id": {"type": "string", "description": "Optional optimize-structure candidate ID (e.g. dead-1, dedup-2)."},
                "intent": {"type": "string", "description": "Optional change intent text."},
                "scope": {"type": "string", "description": "Repository-relative scope."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 25, "description": "Max test files to select (default 5)."},
            },
        },
    },
]

EXEC_TOOL_SCHEMAS = [
    {
        "name": "git_advisor_verify_refactor",
        "description": "Verify proposed refactoring edits in a clean isolated git-archive checkout against targeted tests and live dependency graph deltas.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "database": {"type": "string", "description": "Optional path to a git_advisor .sqlite index (overrides server default --db)."},
                "candidate_id": {"type": "string", "description": "Optional optimize-structure candidate ID (auto-generates edits for dead_symbol/misplaced_file)."},
                "edits": {
                    "type": "array",
                    "description": "Structured edit operations ({op: delete_function|replace|write|move|delete_file, path, ...}).",
                    "items": {"type": "object"},
                },
                "intent": {"type": "string", "description": "Short refactoring description."},
                "scope": {"type": "string", "description": "Repository-relative scope."},
                "revision": {"type": "string", "description": "Optional base commit SHA or prefix."},
                "test_cmd": {"type": "array", "items": {"type": "string"}, "description": "Optional explicit argv test command (omit for automatic targeted test selection)."},
                "timeout": {"type": "integer", "minimum": 1, "maximum": 600, "description": "Test timeout in seconds (default 120)."},
                "record": {"type": "boolean", "description": "Persist verified outcome into jepa_verifications SQLite table (default false)."},
            },
        },
    },
    {
        "name": "git_advisor_agent_loop",
        "description": "Run a bounded Propose -> Verify -> Refine loop on a structural candidate and return edits ONLY if CERTIFIED_SAFE.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "database": {"type": "string", "description": "Optional path to a git_advisor .sqlite index (overrides server default --db)."},
                "candidate_id": {"type": "string", "description": "Optional candidate ID (defaults to top unverified Pareto candidate)."},
                "scope": {"type": "string", "description": "Repository-relative scope."},
                "revision": {"type": "string", "description": "Optional base commit SHA or prefix."},
                "ollama_model": {"type": "string", "description": "Optional local Ollama model name for iterative edit drafting."},
                "max_attempts": {"type": "integer", "minimum": 1, "maximum": 10, "description": "Max propose-verify attempts (default 3)."},
                "test_cmd": {"type": "array", "items": {"type": "string"}, "description": "Optional explicit argv test command."},
                "record": {"type": "boolean", "description": "Persist final verification into jepa_verifications (default true)."},
            },
        },
    },
]


def _inspect_sqlite_index(path: Path) -> dict | None:
    try:
        uri = path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            has_idx = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'jepa_index'"
            ).fetchone()
            if not has_idx:
                return None
            settings_row = conn.execute("SELECT settings FROM jepa_index WHERE id = 1").fetchone()
            settings = json.loads(settings_row[0]) if settings_row else {}
            snap_count = conn.execute("SELECT COUNT(*) FROM jepa_snapshots").fetchone()[0]
            tip_row = conn.execute("SELECT sha FROM jepa_snapshots ORDER BY position DESC LIMIT 1").fetchone()
            return {
                "database": str(path.resolve()),
                "source_name": settings.get("source_name"),
                "paths": settings.get("paths", []),
                "snapshots": snap_count,
                "tip_sha": tip_row[0][:12] if tip_row else None,
            }
    except (OSError, ValueError, sqlite3.Error):
        return None


class McpServer:
    """Stateless JSON-RPC 2.0 handler for git_advisor MCP tools (supports per-call `database` switching)."""

    def __init__(self, database: Path | None = None, *, default_scope: str = ".", read_only: bool = False):
        self.database = Path(database) if database is not None else None
        self.default_scope = repo_path(default_scope)
        self.read_only = read_only

    def tools(self) -> list[dict]:
        return list(READ_ONLY_TOOL_SCHEMAS) if self.read_only else [*READ_ONLY_TOOL_SCHEMAS, *EXEC_TOOL_SCHEMAS]

    def _resolve_db(self, args: dict) -> Path:
        raw = args.get("database")
        if raw is not None:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("database must be a non-empty file path.")
            db = Path(raw.strip())
        elif self.database is not None:
            db = self.database
        else:
            raise ValueError("No default --db configured; pass `database` pointing to a git_advisor .sqlite index (or call git_advisor_list_indexes).")
        if not db.is_file():
            raise ValueError(f"SQLite index not found: {db}")
        return db

    def _open_ro(self, db: Path) -> sqlite3.Connection:
        uri = db.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def call_tool(self, name: str, arguments: dict) -> dict:
        args = arguments if isinstance(arguments, dict) else {}

        if name == "git_advisor_list_indexes":
            root = Path(str(args.get("root_dir") or ".")).resolve()
            if not root.is_dir():
                raise ValueError(f"Directory not found: {root}")
            limit = int(args.get("limit", 20))
            found: list[dict] = []
            for p in sorted(root.rglob("*.sqlite")):
                info = _inspect_sqlite_index(p)
                if info is not None:
                    found.append(info)
                    if len(found) >= limit:
                        break
            return {
                "root_dir": str(root),
                "default_database": str(self.database.resolve()) if self.database and self.database.is_file() else None,
                "count": len(found),
                "indexes": found,
            }

        db = self._resolve_db(args)
        scope = repo_path(args.get("scope", self.default_scope))
        revision = args.get("revision")

        if name == "git_advisor_advise":
            intent = str(args.get("intent", "")).strip()
            if not intent:
                raise ValueError("git_advisor_advise requires a non-empty 'intent'.")
            llm_ctx = bool(args.get("llm_context", True))
            with closing(self._open_ro(db)) as conn:
                res = advise(
                    Index(conn),
                    intent,
                    revision=revision,
                    scope=scope,
                    top_k=int(args.get("top_k", 5)),
                    anchors=tuple(args.get("anchors", ())),
                    include_llm_context=llm_ctx,
                )
            return res["llm_context"] if llm_ctx else res

        if name == "git_advisor_optimize_structure":
            llm_ctx = bool(args.get("llm_context", True))
            with closing(self._open_ro(db)) as conn:
                res = optimize_structure(
                    Index(conn),
                    revision=revision,
                    scope=scope,
                    limit=int(args.get("limit", 10)),
                    include_llm_context=llm_ctx,
                )
            return res["llm_context"] if llm_ctx else res

        if name == "git_advisor_select_tests":
            with closing(self._open_ro(db)) as conn:
                return select_tests(
                    Index(conn),
                    touched_files=tuple(args.get("touched_files", ())),
                    touched_symbols=tuple(args.get("touched_symbols", ())),
                    candidate_id=args.get("candidate_id"),
                    intent=str(args.get("intent", "")),
                    revision=revision,
                    scope=scope,
                    limit=int(args.get("limit", 5)),
                )

        if name in {"git_advisor_verify_refactor", "git_advisor_agent_loop"}:
            if self.read_only:
                raise ValueError(f"Tool {name!r} is disabled because the MCP server was started with --read-only.")
            test_cmd = args.get("test_cmd")
            if test_cmd is not None and (not isinstance(test_cmd, list) or not all(isinstance(x, str) and x for x in test_cmd)):
                raise ValueError("test_cmd must be a non-empty list of strings.")
            if name == "git_advisor_verify_refactor":
                with closing(self._open_ro(db)) as conn:
                    res = verify_refactor(
                        Index(conn),
                        revision=revision,
                        scope=scope,
                        candidate_id=args.get("candidate_id"),
                        edits=args.get("edits"),
                        intent=args.get("intent"),
                        test_cmd=test_cmd,
                        timeout=int(args.get("timeout", 120)),
                        record_db=None,
                    )
                if args.get("record", False):
                    res["verification_id"] = record_verification(db, res)
                return res
            else:
                with closing(self._open_ro(db)) as conn:
                    res = run_agent_loop(
                        Index(conn),
                        revision=revision,
                        scope=scope,
                        candidate_id=args.get("candidate_id"),
                        ollama_model=args.get("ollama_model"),
                        max_attempts=int(args.get("max_attempts", 3)),
                        test_cmd=test_cmd,
                        record_db=None,
                    )
                if args.get("record", True) and res.get("final_verification") is not None:
                    res["final_verification"]["verification_id"] = record_verification(
                        db, res["final_verification"]
                    )
                return res

        raise ValueError(f"Unknown MCP tool: {name!r}")

    def handle_message(self, message: dict) -> dict | None:
        """Process one JSON-RPC 2.0 request/notification and return a response dict (or None for notifications)."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": message.get("id") if isinstance(message, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request."},
            }
        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params") or {}

        # Notifications carry no id and expect no reply
        if msg_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": self.tools()}}
        if method == "tools/call":
            tool_name = params.get("name")
            tool_args = params.get("arguments") or {}
            try:
                result = self.call_tool(str(tool_name), tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                        "structuredContent": result,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }


def _read_framed_message(stream: BinaryIO) -> tuple[dict | None, str]:
    """Read one MCP message supporting both newline-delimited JSON and Content-Length framing."""
    while True:
        line = stream.readline()
        if not line:
            return None, "jsonl"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(b"{"):
            return json.loads(stripped.decode("utf-8")), "jsonl"
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            # Consume remaining headers until blank line
            while True:
                hdr = stream.readline()
                if not hdr or not hdr.strip():
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8")), "lsp"


def _write_framed_message(stream: BinaryIO, payload: dict, framing: str) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if framing == "lsp":
        stream.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii"))
        stream.write(encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_stdio(database: Path | None = None, *, default_scope: str = ".", read_only: bool = False,
                stdin: BinaryIO | None = None, stdout: BinaryIO | None = None) -> int:
    """Run the MCP server loop over binary stdio until EOF."""
    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer
    server = McpServer(database, default_scope=default_scope, read_only=read_only)
    while True:
        try:
            msg, framing = _read_framed_message(in_stream)
        except (ValueError, json.JSONDecodeError) as exc:
            _write_framed_message(
                out_stream,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                "jsonl",
            )
            continue
        if msg is None:
            return 0
        reply = server.handle_message(msg)
        if reply is not None:
            _write_framed_message(out_stream, reply, framing)
