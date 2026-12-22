# Tests, Benchmarks, and Performance

## Quick checks

```bash
# standard run
python -m unittest discover -s tests

# parallel run (faster on multi-core machines)
python scripts/test_fast.py
```

Individual groups:

```bash
python -m unittest tests.test_census tests.test_python_graph
python -m unittest tests.test_budget_and_envelope
python -m unittest tests.test_breaking_and_gate
python -m unittest tests.test_scip_overlay tests.test_installer
```

## Packaging

```bash
uv build
```

Verify that the wheel contains `extractors/*.cjs` and `viewer/web/*`: these are
package-data entries in `pyproject.toml`.

Publishing to PyPI/TestPyPI and configuring Trusted Publishing is documented in
[07-publishing.md](../guides/07-publishing.md).

## Benchmarks and performance gate

```bash
# offline MCP benchmark (builds a synthetic repository, 7 tools + protocol)
python benchmarks/mcp_benchmark.py --output .benchmark_cache/mcp_stage.json

# lightweight performance + token-budget gate (< 1 minute)
python benchmarks/perf_gate.py --repo .

# cross-repository transfer smoke
python benchmarks/cross_repo_transfer.py --quick
```

`perf_gate.py` checks cold and incremental indexing, `advise` p50/p95, the compact
context budget (≤ 350 tokens), snippets (≤ 2000 tokens), `gate` time (< 500 ms internal),
and `freshness` (< 80 ms). Results are written as JSON, with a non-zero exit code if any
threshold fails.

## Useful scripts

- `scripts/clean_caches.py` — safely cleans `.benchmark_cache` / `.pilot` (clears
  ReadOnly on Windows).
- `scripts/test_fast.py` — runs unittest classes/chunks in parallel subprocesses.

## Rules for new tests

- Cover a new feature with a unit test (pure logic), an integration test (mini Git repo +
  SQLite), and, when it has an MCP interface, a JSON-RPC contract check.
- For MCP, use `isError: false` for recoverable errors (`RecoverableToolGuidance`) and
  `isError: true` for `--read-only` violations or invalid types.
- Any new response field must be additive and must not break existing JSON schemas.
