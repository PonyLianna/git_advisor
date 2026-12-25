# Changelog

All notable changes to `git-advisor` are documented in this file.

## [2.0.0] - 2026-12-26

### Added
- **Vue 3 + TypeScript Web Viewer (`frontend/` → `git_advisor/viewer/web/`):**
  - Migrated the interactive local viewer to Vue 3 (`<script setup lang="ts">`), Pinia, `@vueuse/core`, `vue-chartjs`, `cytoscape` + `cytoscape-dagre`, and `@lucide/vue`, managed with `pnpm` and bundled into a self-contained static output (zero runtime Node.js or external CDN requests; strict `default-src 'self'` CSP).
  - **Interactive Method → 2D & 3D Graph:** run `Advise`, `Gate`, `Audit`, and `Select tests` directly from the Graph panel (or click `Show on 2D Graph` / `Show on 3D Graph` from any tab) to highlight primary/related/cycle nodes and dim unrelated subgraphs in both 2D and 3D.
  - **Smooth 2D cursor-anchored wheel zoom**, non-blocking offscreen Web Worker 3D force layout, lazy 2D/3D renderer sync, smart 240-node render cap on huge symbol views, and backend + client LRU commit graph caching with neighbor prefetch.
  - **Architecture Health Overview** tab with 3×3 KPIs, OOD geometry panel, interactive embedding drift & edge-coverage charts, and Inspector Explore snippets with single-gutter line numbers.
- **Sandbox Anti-Tamper, L1 Trace Memory & OOD Geometry:**
  - SHA-256 test-file integrity lock, secret environment scrubbing, and guarded patch application in isolated `verify-refactor` sandboxes.
  - Structured L1 verification memory with CRC-gated retrieval and provenance quarantine (`verified_pass`, `witness:cluster_disambiguation`, `external_fix`, `repair_converged`).
  - `OnlineRidge` OOD geometry & conformal abstention (`distance / threshold`, `EIG`, `alpha`) plus paired replay gate (`benchmarks/replay_gate.py`).
- **1-Bit Behavioural Witness, Cross-Repo MemoryHub & Offline Consolidation:**
  - Literal-only 1-bit witness disambiguation, atomic JSON cross-repo `MemoryHub`, and `git-advisor consolidate` for schema-guarded quarantine archiving, deduplication, and holdout-validated ranker recalibration.
  - Multi-stage benchmark passport with inert filler calibration.
- **Vue SFC Parsing & Generated-Asset Breaking-API Guard:**
  - Added `.vue` Single-File Component `<script>` / `<script setup lang="ts">` extraction (with 1:1 line-number preservation and `.vue` import resolution) in `UniversalTreeSitterExtractor`.
  - Classified `vendor/`, `third_party/`, `**/web/assets/**`, and `*.min.js`/`*.bundle.js` as `generated` in `census.py` and excluded generated/fixture files from `breaking_api` false positives.
- **Warm MCP Sub-50ms Caching:**
  - Cached `Index.settings`, `file_corpus`/BM25, and mtime/ref-keyed `freshness` (including symbolic ref SHA tracking for `amend` / `reset --soft`).
- **README Animated Demo:**
  - Added an interactive product walkthrough GIF (`docs/assets/git-advisor-demo.gif`) showcasing Overview, Advise, 2D/3D Graph, Inspector, Audit, and Gate.

### Changed
- Removed 876 KB of committed `viewer/web/vendor/*.js` UMD bundles; Python wheel shrinks from 127 to 105 files with 8 compiled web assets.
- Added backend LRU cache (32 snapshots) to `GET /api/graph` in FastAPI for instant commit switching.
- Added `networkx`, `httpx`, and `orjson` to core dependencies, pruning duplicate graph/HTTP helpers and dead code (`dead_code_candidates = 0`, `dependency_cycles = 0` in `git_advisor/`).

## [1.1.0] - 2026-12-22

### Added
- Composite single-call `explore` tool (CLI + MCP + API), cross-repo federation, incremental `sync`, Jupyter `.ipynb` native parsing, optional 21-language Tree-sitter (`polyglot`), and causal GitHub Issues/PR indexing (`issues-import` / `issues-fetch`).
- Sealed A/B benchmarks and 34-language mega-polyglot PASS@1/PASS@5 evaluation.
