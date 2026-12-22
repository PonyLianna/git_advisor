# Connecting MCP to Agents

`git_advisor` runs as an MCP server over stdio (JSON-RPC 2.0, supporting both the new
and `Content-Length` protocols). Agents discover indexes via `git_advisor_list_indexes`
and can pass `database` on every call.

## Automatic installation

```bash
python -m git_advisor install --target antigravity
```

Available targets: `antigravity`, `codex`, `cursor`, `hermes`.

Useful flags:

```bash
# only show what would change
python -m git_advisor install --target cursor --dry-run

# register a minimal tool set (saves system prompt tokens)
python -m git_advisor install --target antigravity --preset minimal

# non-blocking post-commit hook: refreshes the index in the background after each commit
python -m git_advisor install --target antigravity --post-commit-hook --repo /path/to/your-repo

# pre-commit hook: runs the fast gate --staged and aborts the commit only on BLOCK
python -m git_advisor install --target antigravity --pre-commit-gate --repo /path/to/your-repo
```

Re-running is idempotent; an existing config is backed up as `.bak` before modification.

## Manual setup

Example for a JSON client (Antigravity / Cursor):

```json
{
  "mcpServers": {
    "git_advisor": {
      "command": "python",
      "args": ["-m", "git_advisor", "mcp-serve"]
    }
  }
}
```

For Codex (TOML, `~/.codex/config.toml`):

```toml
[mcp_servers.git_advisor]
command = "python"
args = ["-m", "git_advisor", "mcp-serve"]
```

## Tool presets

`python -m git_advisor mcp-serve --preset <preset>`:

| Preset | Available tools |
|---|---|
| `minimal` | `list_indexes`, `advise`, `select_tests` |
| `review` | `minimal` + `optimize_structure`, `gate` |
| `refactor` | `review` + `verify_refactor`, `agent_loop` |
| `full` | all 7 tools (default) |

`--read-only` disables tools that run tests or edits in the sandbox (`verify_refactor`,
`agent_loop`), leaving read-only analysis tools.

The `review` preset (5 tools) is the default for `git-advisor install` and is recommended
for daily work: it avoids paying tokens for all 7 schemas while keeping `advise`,
`select-tests`, `optimize-structure`, and `gate` (plus `list_indexes`).

Long-lived MCP sessions detect changed `git_advisor` source files before serving
`tools/list` and `tools/call` and reload the affected modules in dependency order, so
edits made during development do not require restarting the MCP server.
