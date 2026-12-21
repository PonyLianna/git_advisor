"""Compatibility facade: MCP server and typed tools live under `git_advisor.interfaces.mcp`."""

from git_advisor.interfaces.mcp.server import (
    INSTRUCTIONS,
    PROTOCOL_VERSION,
    SERVER_INFO,
    McpServer,
    _read_framed_message,
    _write_framed_message,
    serve_stdio,
)
from git_advisor.interfaces.mcp.tools import (
    DEFAULT_REGISTRY,
    PRESETS,
    BaseTool,
    RecoverableToolGuidance,
    ToolContext,
    ToolRegistry,
)

READ_ONLY_TOOL_SCHEMAS = [tool.schema() for tool in DEFAULT_REGISTRY.tools.values() if tool.read_only]
EXEC_TOOL_SCHEMAS = [tool.schema() for tool in DEFAULT_REGISTRY.tools.values() if not tool.read_only]

__all__ = [
    "BaseTool", "DEFAULT_REGISTRY", "EXEC_TOOL_SCHEMAS", "INSTRUCTIONS", "McpServer", "PRESETS",
    "PROTOCOL_VERSION", "READ_ONLY_TOOL_SCHEMAS", "RecoverableToolGuidance", "SERVER_INFO",
    "ToolContext", "ToolRegistry", "serve_stdio",
]
