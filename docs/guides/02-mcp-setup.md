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
| `minimal` | `list_indexes`, `advise`, `explore`, `select_tests` (4) |
| `review` | `minimal` + `sync`, `optimize_structure`, `gate` (7) |
| `refactor` | `review` + `verify_refactor`, `agent_loop` (9) |
| `full` | all 9 tools (default) |

`--read-only` disables tools that run tests or mutate indexes/sandboxes (`verify_refactor`,
`agent_loop`, `sync`), leaving 6 read-only analysis tools for `review`/`refactor`/`full`
(`list_indexes`, `advise`, `explore`, `optimize_structure`, `select_tests`, and `gate`) and
4 for `minimal` (without `optimize_structure` and `gate`).

The `review` preset (7 tools) is the default for `git-advisor install` and is recommended
for daily work: it avoids paying tokens for all 9 schemas while keeping `advise`, `explore`,
`select-tests`, `optimize-structure`, and `gate` plus `list_indexes` and `git_advisor_sync`
for zero-shell index creation/sync on first use.

## Composite code navigation (`git_advisor_explore`)

Start code-navigation tasks with one `git_advisor_explore` call instead of chaining
`Read`/`Grep`/`advise` calls. It accepts `query` (natural language), `symbol`, or
`file:symbol` and returns a compact payload strictly within `max_tokens` (default `2400`):

- `targets` + verbatim `snippets` with exact line numbers and `source` (`working_tree` when
  the index is fresh, otherwise `revision` + a `freshness` report);
- `callers` and `callees` up to 2 hops with `relation`, original `method`, and
  `source` category (`ast`, `treesitter`, or `scip`);
- local `blast_radius` (dependent files, subsystems, conformal CI when available);
- top-3 `minimal_tests` and a `recommended_test_command` hint without running tests.

Example JSON-RPC arguments:

```json
{"database": "/path/to/repo.sqlite", "symbol": "git_advisor/core/index.py:_scip_guard", "max_tokens": 2400}
```

## Zero-checkout cross-repo federation

`git_advisor_list_indexes` now includes each index's `packages` and top-level `exports`
(discovered from `pyproject.toml`, `package.json`, and graph symbols at index time).
Pass `databases` or `workspace` to `git_advisor_explore` or `git_advisor_advise` to resolve
external imports in sibling SQLite indexes against changed symbols/modules without checking
out the sibling repository:

```json
{"database": "repo_lib.sqlite", "symbol": "helper", "databases": ["repo_app.sqlite"]}
```

A workspace registry can be a JSON/YAML file (`git-advisor-workspace.json`) containing
`{"databases": ["repo_lib.sqlite", "repo_app.sqlite"]}` or a directory of `*.sqlite` files.
Cross-repo results appear under `cross_repo.repos[].affected_files` and `affected_symbols`.

## Incremental index sync and sealed benchmarks

Keep a committed/CI index fresh without truncating history:

```bash
# only new commits since tip_sha; no-op if already current (<100 ms fast path)
git-advisor --db repo.sqlite sync .
```

The workflow template `.github/workflows/git-advisor-sync.yml` restores the previous index
from GitHub Actions cache, runs `sync`, and uploads the refreshed `.sqlite` plus its
`.sha256` as a build artifact. Optional flags: `--scip <file>`, `--cache-outcomes`.

For reproducible A/B measurements use `benchmarks/sealed_runner.py` with
`benchmarks/configs/explore_code_nav_base.json` and `explore_code_nav_delta.json`; records
are written to `benchmarks/sealed/<timestamp>_<slug>_<short_sha>.json` and never overwritten.
`benchmarks/perf_gate.py --seal` and `benchmarks/mcp_benchmark.py --seal` emit single-run
sealed records through the same runner. See [benchmarks/configs/README.md](../../benchmarks/configs/README.md).

Long-lived MCP sessions detect changed `git_advisor` source files before serving
`tools/list` and `tools/call` and reload the affected modules in dependency order, so
edits made during development do not require restarting the MCP server.

## Verification provenance, quarantine, and MemoryHub

Verification reports now carry a `provenance` tag: `verified_pass` for first-attempt
`CERTIFIED_SAFE` results, `repair_converged` after a feedback-driven retry, and
`witness:cluster_disambiguation` when a literal-call witness selected between passing
candidates. `repair_converged` records are quarantined: `retrieve_l1_memory` excludes them
by default, and the cross-repository `MemoryHub` (`cache_dir()/memory_hub.json`, atomic
JSON writes) refuses to store quarantined entries while transferring verified strategies
between repositories via the optional `memory_hub` parameter on `agent_loop`.

## Offline consolidation

`git-advisor consolidate` (CLI product command) validates the index schema/extractor,
archives quarantined and duplicate L1-memory verification records, recalibrates
`OnlineRidge` / `GeometryConformalAbstain` anchors, and updates `HybridImpactRanker` only
when `retention_gate` accepts the candidate (otherwise it reports
`rejected_by_retention_gate` and keeps the previous ranker). The result is a signed
`consolidation-v1` JSON report with `packet_sha256`.
