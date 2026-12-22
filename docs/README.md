# Documentation Navigator

`git_advisor` is a local Git repository analyzer: a SQLite index, a dependency graph,
impact forecasting, minimal test selection, sandboxed refactor verification, and an
MCP server for coding agents.

## 🟢 For users

- [01-quickstart.md](guides/01-quickstart.md) — installation and the first 3 minutes: census → index → advise
- [02-mcp-setup.md](guides/02-mcp-setup.md) — connecting to Antigravity, Codex, Cursor, and Hermes
- [03-daily-workflows.md](guides/03-daily-workflows.md) — four scenarios: before a feature, refactor, commit, and test selection
- [04-reading-reports.md](guides/04-reading-reports.md) — what `gate`, `blast radius`, `confidence_tier`, `freshness`, and `GRAPH_REPORT` mean
- [05-scip-and-languages.md](guides/05-scip-and-languages.md) — supported languages and how to connect SCIP
- [06-troubleshooting.md](guides/06-troubleshooting.md) — Windows, `uv`, caches, and common errors
- [07-publishing.md](guides/07-publishing.md) — building and publishing a release to PyPI / TestPyPI via Trusted Publishing
- [08-issues.md](guides/08-issues.md) — indexing GitHub issues and pull requests for causal advice context

## 🔵 For contributors

- [contributing/architecture.md](contributing/architecture.md) — module map and boundaries
- [contributing/adding-an-extractor.md](contributing/adding-an-extractor.md) — how to add a new language or framework
- [contributing/testing-and-benchmarks.md](contributing/testing-and-benchmarks.md) — tests, `perf_gate`, and benchmarks

## 🟣 Research archive

Historical experiment notes (JEPA, bubble forecast, project space, placement, and
review) remain at their original paths to avoid breaking links. New developers do not
need to start there.

- [01-pilot/README.md](01-pilot/README.md) — pilot run on a real repository
- [02-git-revisions/README.md](02-git-revisions/README.md) — revision collection
- [03-architecture-graph/README.md](03-architecture-graph/README.md) — typed graph
- [04-structural-history/README.md](04-structural-history/README.md) — structural history
- [05-embeddings/README.md](05-embeddings/README.md) — embeddings and trajectories
- [06-placement-baseline/README.md](06-placement-baseline/README.md) — placement baseline
- [08-review-report/README.md](08-review-report/README.md) — review process and release report
- [project-space/README.md](project-space/README.md) — 3D space of documents and modules
- [software-world-model.md](software-world-model.md) — software world model overview
