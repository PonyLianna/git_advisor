# Languages and SCIP

## What works out of the box

- **Python** — the primary language: AST parsing (functions, classes, calls, imports,
  decorators, FastAPI routes, ORM models), `INHERITS` and `REFERENCES`, dead code, clones,
  and import cycles.
- **TypeScript / JavaScript** — via `typescript_graph.cjs` (when Node.js is installed):
  symbols, `IMPORTS`, `CALLS`, and HTTP links.
- **C / C++** — when `tree_sitter` is installed (`.[native]`): include paths, calls, and classes.
- **Universal polyglot extractor (optional)** — install `pip install "git-advisor[polyglot]"`
  (or `uv pip install -e ".[polyglot]"`) to enable Tree-sitter extraction for 21 languages:
  Go, Rust, Java, Kotlin, C#, JavaScript, TypeScript/TSX, Ruby, PHP, Swift, Scala, Dart,
  Elixir, Lua, Zig, Bash, C, C++, HCL and SQL. It extracts functions, classes, imports,
  calls, and inheritance, linking them with `method="treesitter-<lang>"`. The package is
  optional: when `tree-sitter` or `tree-sitter-language-pack` is missing, extraction is
  skipped gracefully and the universal extractor reports the language as unavailable.
- **Other languages** — file nodes are always indexed; upgrade to the polyglot extra or a
  **SCIP overlay** for cross-file semantic edges.

Extractor priority is deterministic: Python AST → TypeScript semantic graph → native
C/C++ → universal Tree-sitter polyglot → SCIP overlay. If Node.js or native C/C++ parsers
are unavailable, the universal extractor is used as the fallback for supported extensions.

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
