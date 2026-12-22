# Languages and SCIP

## What works out of the box

- **Python** — the primary language: AST parsing (functions, classes, calls, imports,
  decorators, FastAPI routes, ORM models), `INHERITS` and `REFERENCES`, dead code, clones,
  and import cycles.
- **TypeScript / JavaScript** — via `typescript_graph.cjs` (when Node.js is installed):
  symbols, `IMPORTS`, `CALLS`, and HTTP links.
- **C / C++** — when `tree_sitter` is installed (`.[native]`): include paths, calls, and classes.
- **Other languages (Go, Java, Rust, C#, ...)** — basic file nodes plus the **SCIP overlay**
  if you build a SCIP artifact in CI.

## Connecting SCIP

SCIP is a symbol index produced by a compiler or type checker (`scip-python`, `scip-java`,
`scip-typescript`, etc.). `git_advisor` reads the binary `.scip` file without `protobuf`
(a pure wire reader) and overlays it only onto the tip snapshot:

```bash
# Python example
scip-python index . --output index.scip

# overlay SCIP onto the latest commit
python -m git_advisor --db repo.sqlite index /path/to/your-repo --scip index.scip --limit 100
```

After the overlay, cross-file references get `method="scip"` and appear in the `SCIP`
bucket in the `report` output.

### Protection against silent overwrite (`scip-guard`)

If the index already contains SCIP coverage, running `index` again **without** `--scip`
fails so compiler-verified edges are not lost. To intentionally downgrade:

```bash
python -m git_advisor --db repo.sqlite index /path/to/your-repo --allow-scip-downgrade
```

## Extending support

If you want to add a language without SCIP or `tree-sitter`, see
[adding-an-extractor.md](../contributing/adding-an-extractor.md).

While a language has no parser, `gate` and `advise` do not pretend the risk is zero:
`risk_axes.unused_axes` includes `unsupported_language`, and `incomplete_walk = true`.
