# Troubleshooting

## `No module named pip`

In an environment without `pip`, use:

```bash
uv pip install -e ".[embeddings,web]"
```

To build a wheel:

```bash
uv build
```

## Windows: `corepack` / `pnpm` are not needed

`git_advisor` is a Python project; Node.js is needed only for the TypeScript extractor
(`typescript_graph.cjs`). If Node is not installed, the Python side works completely.

## Long paths and `PermissionError`

- Default indexes outside the repository are stored in `~/.git-advisor/indexes/`; change
  the path with the `GIT_ADVISOR_INDEX_CACHE_DIR` environment variable.
- If gigabyte-sized local caches remain (`.benchmark_cache`, `.pilot`), clean them safely
  (the script clears the ReadOnly attribute on Windows):

```bash
python scripts/clean_caches.py --dry-run
python scripts/clean_caches.py
```

## CRLF warnings

The repository includes `.gitattributes` (`* text=auto eol=lf`). If Git still warns,
normalize line endings once and rebuild the index.

## `scip-guard` complains about a downgrade

The index already contains SCIP edges, but you ran `index` without `--scip`. Pass `--scip`
or explicitly allow the downgrade: `--allow-scip-downgrade`.

## `advise` is slow or numbers look off

- The first call loads `numpy`; it may take about a second.
- After updating code or history, rebuild the index: `index <repo> --limit 100`.
- Check `freshness` in the response: `stale` means the index is behind `HEAD` or focus
  files are dirty.

## Tests

```bash
python -m unittest discover -s tests
# or in parallel (faster on multi-core machines)
python scripts/test_fast.py
```

Offline MCP benchmark:

```bash
python benchmarks/mcp_benchmark.py
python benchmarks/perf_gate.py
```

## `git_advisor` is not found as a command

Until the package is installed on PATH, run it as a module:

```bash
python -m git_advisor --help
```

Or install the project into the current environment (`uv pip install -e ".[embeddings,web]"`).
