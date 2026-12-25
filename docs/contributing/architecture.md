# `git_advisor` Architecture (v1.1)

One page: layers, dependency directions, and product boundaries after the final cleanup.

```mermaid
flowchart LR
    Git["Git repo"] --> Infra["infrastructure/ (SQLAlchemy/SQLite UoW)"]
    Infra --> App["application/ (Indexing, Advise, Audit, Gate, TestSelector, Verifier)"]
    Core["core/ (index, graph, snapshots, direction, hurdle, structure, local_model)"] --> Infra
    Core --> App
    Domain["domain/ (entities, contracts, normalization, envelope)"] --> App
    Domain --> Infra
    App --> API["interfaces/api (FastAPI, auto-OpenAPI)"]
    App --> MCP["interfaces/mcp (typed stdio JSON-RPC)"]
    App --> CLI["interfaces/cli (Typer + query + installer)"]
    API --> Web["viewer/web (built from frontend/ Vue 3 + TypeScript via pnpm)"]
```

Dependencies point strictly inward: `interfaces -> application -> domain`; `infrastructure`
implements the `UnitOfWork` port from `domain.contracts` and does not import `interfaces`.
`extractors/` holds language parsers selected by the indexing layer. `domain/` is pure
Python + Pydantic, with no disk, network, or SQL access.

## Packages

- **`git_advisor/domain/`** — entities (`Workspace`, `CommitRecord`, `GraphNode`,
  `FreshnessReport`), contracts, path/text/secret normalization, and the response envelope
  (`high/medium/low/speculative`).
- **`git_advisor/application/`** — the use-case facades `IndexingService`, `AdviseService`,
  `AuditService` (an `AuditRule` registry), `GateService`, `TestSelectorService`, and
  `VerifyService`, plus the consolidated advisory engine that used to live in a separate
  `advisor/` package: grounding, ranking, calibration, outcomes, risk model, budget,
  context pack, freshness, breaking API detection, plan comparison, agent loop, verifier,
  test selector, gate, and audit rules (`application/audit/`). Service facades receive a
  `UnitOfWork` factory; core advisory logic is dependency-injected and stays local-first.
  `application/explore.py` provides the composite one-call navigation use case, and
  `application/federation.py` resolves zero-checkout cross-repo impact across sibling
  SQLite indexes. `domain/notebook.py` holds pure `.ipynb` parsing (magic/await sanitization,
  virtual-line-to-cell mapping, markdown extraction, snippet rendering); the extractor
  feeds notebook code into the same Python AST graph as `.py` files.
- **`git_advisor/infrastructure/`** — the SQLAlchemy UoW (SQLite WAL, `PRAGMA query_only`).
- **`git_advisor/interfaces/`** — the Typer CLI (`main.py` + `query.py` + `install.py`),
  the MCP server (`BaseTool`/`ToolRegistry`, JSON Schema generated from Pydantic), and
  FastAPI (`create_app`, CSP/Origin middleware, OpenAPI `/docs`). The old `argparse` layer
  is not part of the distribution.
- **`git_advisor/viewer/` & `frontend/`** — the Uvicorn wrapper `Viewer`/`serve` bound to
  `127.0.0.1` serving the compiled Vue 3 + TypeScript + Pinia bundle in `viewer/web/`
  (`index.html`, `favicon.svg`, `assets/*`). Frontend sources live in `frontend/` and are
  managed with `pnpm` (`pnpm --dir frontend dev` for HMR, `pnpm --dir frontend build` to
  typecheck and emit the self-contained bundle). Python users install only the built
  static assets and need no Node.js at runtime.
- **`git_advisor/core/`, `git_advisor/extractors/`** — shared primitives and parsers:
  `core/direction.py` (action tags/roles/similarity), `core/hurdle.py` (`TextHistory`),
  `core/structure_embedding.py`, `core/graph_actions.py` (`observed_call_cycles`),
  `core/local_model.py` (local Ollama for `agent-loop` and `advise --ollama-model`),
  `core/issues.py` (GitHub issue/PR ingestion and causal linking), and the optional
  universal Tree-sitter polyglot extractor. Plan comparison lives in
  `application/plan_compare.py`. `core/index.py` also persists tip import facts in the
  additive `git_advisor_cross_imports` table plus `packages` metadata for federation.

## Removed research layer

`git_advisor/research/` (26 modules), the old `git_advisor/cli/` (argparse), legacy viewer
pages, and their tests/fixtures were removed from `main`. A full pre-cleanup snapshot is
preserved locally in the `archive/full-v1.0` branch and the annotated tag
`archive/v1.0-pre-prune`. JEPA code and JEPA documentation are absent from the working tree.

## Compatibility

Live product import paths (`git_advisor.git`, `git_advisor.index`, `git_advisor.advise`,
etc.) are supported by a lazy meta-path alias in `git_advisor/__init__.py`
(`LEGACY_ALIASES`). The former advisory namespace is no longer a directory on disk:
imports from that historical prefix are resolved to `git_advisor.application.*` by a
deprecated meta-path finder that emits `DeprecationWarning`. Aliases for `research/`,
`cli/`, and removed facade modules (`viewer.app`, old envelope/MCP facade paths) are gone;
the typed envelope and MCP server are imported from `domain.envelope` and `interfaces.mcp`.

## Tests

- `tests/unit/` — domain and services on `InMemoryUoW` (< 1 s, no SQLAlchemy).
- `tests/integration/` — SQLAlchemy UoW (commit/rollback/read-only).
- `tests/contract/` — FastAPI OpenAPI and MCP JSON Schema generated from Pydantic.
- `tests/test_*.py` — product end-to-end and regression checks (advise, audit,
  select-tests, gate, verifier, agent-loop, MCP hot-reload, viewer, indexing, `benchmarks/space_bridge.py`).

## Principles

- Fast, local, zero-GPU, one SQLite database.
- `analyze/read` commands do not mutate the source repository; `verify-refactor` runs in
  a temporary `git archive` checkout.
- Response schema changes must be additive (`envelope`, `truncation`, etc.) so MCP clients
  and existing benchmarks do not break.
- `viewer/web` is served as a self-contained static bundle built from `frontend/` via `pnpm`, so runtime installs require no Node.js or external CDN requests (strict `default-src 'self'` CSP).
