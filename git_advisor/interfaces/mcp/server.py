"""Thin JSON-RPC 2.0 stdio MCP adapter backed by the BaseTool registry."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
from typing import BinaryIO

import git_advisor
from git_advisor.domain.normalization import PathNormalizer
from git_advisor.interfaces.mcp.hot_reload import ModuleReloader
from git_advisor.interfaces.mcp.tools import (
    DEFAULT_REGISTRY,
    PRESETS,
    BaseTool,
    RecoverableToolGuidance,
    ToolContext,
    ToolRegistry,
)

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "git-advisor", "version": "2.0.0"}
INSTRUCTIONS = (
    "Start code navigation with git_advisor_explore (symbol, file:symbol, or natural query) for "
    "numbered definitions, 1-2 hop callers/callees, blast radius, and test hints. Use "
    "git_advisor_advise before broad Read/Grep for ranked affected files and compact context. "
    "Tools accept optional `database`; call git_advisor_list_indexes (scans ~/.git-advisor/indexes "
    "and cwd, accepts repo_path) or git_advisor_sync to create/update an index without shell. "
    "Use git_advisor_select_tests for minimal regression tests, git_advisor_gate before commits, "
    "and git_advisor_optimize_structure (supports scopes/exclude/frozen_paths/profile) for clones/dead code/moves/cycles/perf. Verify edits in "
    "git_advisor_verify_refactor or git_advisor_agent_loop; only CERTIFIED_SAFE edits may be applied. "
    "For cross-repo blast radius pass `databases` or `workspace`. Treat stale freshness or coverage warnings as missing evidence."
)


class McpServer:
    """Stateless JSON-RPC handler exposing preset-filtered typed tools."""

    def __init__(self, database: Path | None = None, *, default_scope: str = ".",
                 read_only: bool = False, preset: str = "full",
                 registry: ToolRegistry | None = None, hot_reload: bool = True):
        if preset not in PRESETS:
            raise ValueError(f"Unknown MCP preset {preset!r}; choose one of {', '.join(PRESETS)}.")
        self.database = Path(database) if database is not None else None
        self.default_scope = PathNormalizer.normalize(default_scope)
        self.read_only = read_only
        self.preset = preset
        self._uses_default_registry = registry is None
        self.registry = registry or DEFAULT_REGISTRY
        package_root = Path(git_advisor.__file__).resolve().parent if git_advisor.__file__ else Path().resolve()
        self._reloader = ModuleReloader(
            "git_advisor", package_root,
            exclude=(__name__, "git_advisor.interfaces.mcp.hot_reload", "git_advisor.__main__"),
        ) if hot_reload else None

    def _refresh_code(self) -> None:
        """Reload edited package modules so long-lived stdio sessions do not use stale code."""
        if self._reloader is None:
            return
        reloaded = self._reloader.refresh()
        if reloaded and self._uses_default_registry:
            tools_module = sys.modules.get("git_advisor.interfaces.mcp.tools")
            if tools_module is None:
                tools_module = importlib.import_module("git_advisor.interfaces.mcp.tools")
            registry = getattr(tools_module, "DEFAULT_REGISTRY", None)
            if registry is not None:
                self.registry = registry

    def _available(self) -> list[BaseTool]:
        allowed = set(PRESETS[self.preset])
        tools = [tool for tool in self.registry.tools.values() if tool.name in allowed]
        if self.read_only:
            tools = [tool for tool in tools if tool.read_only]
        return tools

    def tools(self) -> list[dict]:
        self._refresh_code()
        return [tool.schema() for tool in self._available()]

    def call_tool(self, name: str, arguments: dict) -> dict:
        self._refresh_code()
        exposed = {tool.name: tool for tool in self._available()}
        if name not in self.registry.tools:
            raise ValueError(f"Unknown MCP tool: {name!r}")
        tool = self.registry.tools[name]
        if not tool.read_only and self.read_only:
            raise ValueError(f"Tool {name!r} is disabled because the MCP server was started with --read-only.")
        if name not in exposed:
            raise ValueError(f"Tool {name!r} is not exposed by preset {self.preset!r}.")
        args = tool.parse(arguments)
        context = ToolContext(self.database, self.default_scope, self.read_only)
        return tool.execute(args, context)

    def handle_message(self, message: dict) -> dict | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": message.get("id") if isinstance(message, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request."},
            }
        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params") or {}
        if msg_id is None:
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0", "id": msg_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                    "instructions": INSTRUCTIONS,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": self.tools()}}
        if method == "tools/call":
            try:
                result = self.call_tool(str(params.get("name")), params.get("arguments") or {})
                return {
                    "jsonrpc": "2.0", "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                        "structuredContent": result,
                        "isError": False,
                    },
                }
            except RecoverableToolGuidance as exc:
                payload = {"status": exc.status, "guidance": exc.guidance, "message": str(exc)}
                return {
                    "jsonrpc": "2.0", "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0", "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }
        return {
            "jsonrpc": "2.0", "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }


def _read_framed_message(stream: BinaryIO) -> tuple[dict | None, str]:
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
            while True:
                hdr = stream.readline()
                if not hdr or not hdr.strip():
                    break
            return json.loads(stream.read(length).decode("utf-8")), "lsp"


def _write_framed_message(stream: BinaryIO, payload: dict, framing: str) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if framing == "lsp":
        stream.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii"))
        stream.write(encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_stdio(database: Path | None = None, *, default_scope: str = ".", read_only: bool = False,
                stdin: BinaryIO | None = None, stdout: BinaryIO | None = None,
                preset: str = "full", hot_reload: bool = True) -> int:
    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer
    server = McpServer(database, default_scope=default_scope, read_only=read_only, preset=preset,
                       hot_reload=hot_reload)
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
