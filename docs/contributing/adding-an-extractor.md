# Adding Support for a Language / Framework

1. **Choose the level.**
   - A compiler-grade SCIP generator exists (`scip-go`, `scip-java`, ...) — do not write a
     parser: build `.scip` in CI and pass `--scip`.
   - `tree-sitter` support exists — add an extractor modeled on `extractors/native_cpp.py`.
   - Otherwise — write a pure Python parser modeled on `extractors/python_ast.py`.

2. **Extractor contract.** The extractor receives a `Graph`, file paths, and (when
   available) lineage IDs, and populates the graph with nodes (`node.kind`, name, path,
   line) and edges via `graph.add_edge(source, relation, target, path, line, method)`.
   Always set an honest `method`: `scip`, `*-ast`, or `heuristic-*`; this drives the
   `SCIP / AST / HEURISTIC` breakdown in reports.

3. **Wiring.** In `extractors/base.py`, select the parser by file extension; when adding a
   new method, bump `EXTRACTOR_VERSION` so reindexing invalidates the cache.

4. **Census.** If the language has generated files (`.pb.go`, `_pb2.py`, `.min.js`), add
   the suffix to `core/census.py` → `classify_file` so they do not pollute results.

5. **Verification.** Add a unit test on a small source example: expected nodes, edges, no
   duplicate `CALLS`/`REFERENCES`, then run:

```bash
python -m unittest tests.test_python_graph tests.test_census
python benchmarks/perf_gate.py
```

6. **Honesty on incomplete coverage.** If the parser does not support a language,
   `risk_model.structural_risk_axes` must return `unused_axes: [{"reason": "unsupported_language", ...}]`
   and `incomplete_walk: true` instead of a silent `low`.
