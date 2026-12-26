# git_advisor

### Know what a change will break — before you edit a line.

[![Version](https://img.shields.io/badge/version-2.0.0-52dbc8?style=flat-square)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3b82f6?style=flat-square)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-211%20passing-45c98a?style=flat-square)](benchmarks/README.md)
[![MCP](https://img.shields.io/badge/MCP-8%20typed%20tools-a78bfa?style=flat-square)](docs/guides/02-mcp-setup.md)
[![GPU](https://img.shields.io/badge/GPU-not%20required-64748b?style=flat-square)](#60-second-quickstart)
[![License](https://img.shields.io/badge/license-MITNC--1.0-94a3b8?style=flat-square)](LICENSE)

**Fast, local, zero-GPU code intelligence (CLI + MCP server + optional Web UI) that cuts AI agent time by nearly 2× and token usage by ~59% using Git history, static analysis, and isolated sandbox verification.**

New here? Start with the [quickstart](docs/guides/01-quickstart.md), [MCP setup guide](docs/guides/02-mcp-setup.md), or the full [docs map](docs/README.md).

![git_advisor v2.0.0 live walkthrough — Overview, Advise with OOD & 90% CI, 3D Architecture Graph orbit, 1-hop Explore code snippet, Pre-Commit Gate, and Smart Test Selector](docs/assets/git-advisor-demo.gif)

*Live `git-advisor view` walkthrough on this repository (`v2.0.0`): **(1) Architecture Health Overview** (3×3 KPI grid, AST/SCIP coverage, embedding drift) → **(2) Advise** (conformal `90% CI` blast radius, OOD geometry, ranked files at ~48 ms warm) → **(3) 3D Architecture Graph** (live Web Worker orbit over 253 files / 409 edges) → **(4) 1-Hop Explore** (callers/callees, blast radius, verbatim numbered code snippet) → **(5) Pre-Commit Gate** (`PASS`/`WARN`/`BLOCK` + risk axes) → **(6) Smart Test Selector** (`5 / 37` tests, **−86.5%** suite reduction).*

---

## 60-Second Quickstart

Requires **Python 3.10+** and **Git** (`numpy` is required for `advise` / `optimize-structure`).

```bash
# Install from PyPI (add "polyglot" for 21-language Tree-sitter support, or "cli" for rich output)
pip install "git-advisor[embeddings,web]"
# Or with uv / from a local clone:
# uv pip install "git-advisor[embeddings,web,polyglot]"
# pip install -e ".[embeddings,web,polyglot]"

# 1. Index the last 100 commits of any local or remote Git repository
git-advisor --db repo.sqlite index /path/to/your-repo --limit 100

# 2. (Optional) Index GitHub issues/PRs for richer causal context on terse commit titles
git-advisor --db repo.sqlite issues-fetch owner/repo --state all --max-pages 10

# 3. Forecast affected files & regression risk before editing (~330-token LLM context)
git-advisor --db repo.sqlite advise "fix token refresh expiry on login" --llm-context

# 3b. Single-call code navigation: numbered definition, callers/callees, blast radius, test hints
git-advisor --db repo.sqlite explore _scip_guard

# 4. Audit structural clones, dead code, misplaced files, and import cycles
git-advisor --db repo.sqlite optimize-structure --llm-context

# 5. Select minimal regression tests, run the fast pre-commit gate, or open the Web UI
git-advisor --db repo.sqlite select-tests --file src/auth/session.py
git-advisor --db repo.sqlite gate --staged
git-advisor --db repo.sqlite view

# 6. Incrementally sync an index with new commits (idempotent fast path)
git-advisor --db repo.sqlite sync .
```

---

## How It Works

```mermaid
flowchart LR
    Git["Git Repository\n(history, diffs, staging)"] --> Census["Census & Extractors\n(Python AST · TS · C/C++ · 21-lang Tree-sitter · SCIP)"]
    Issues["GitHub Issues / PRs\n(optional, causal cutoff)"] --> DB
    Census --> DB["Local SQLite Index\n(no working-tree changes)"]
    DB --> Explore["explore\n(1-call code-nav + cross-repo)"]
    DB --> Advise["advise\n(impact + blast radius)"]
    DB --> Tests["select-tests\n(~89% fewer tests)"]
    DB --> Audit["optimize-structure\n(clones · dead code · cycles)"]
    DB --> Gate["gate\n(PASS / WARN / BLOCK)"]
    DB --> Verify["verify-refactor\n(isolated git archive)"]
    Verify --> Loop["agent-loop\n(Propose → Verify → Refine)"]
    Advise & Explore & Tests & Audit & Gate & Verify & Loop --> Out["AI Agents (MCP + hot-reload)\nDevelopers (CLI · 3D/2D Web UI)"]
```

### Core Capabilities

1. **Impact & Risk Forecasting (`advise`)** — Given a natural-language task, predicts which files will change, estimates a calibrated conformal blast-radius interval, surfaces hub-guarded historical risk precedents, and links causally eligible issue/PR context in ~330 tokens.
2. **Structure Optimization (`optimize-structure`)** — Supports multi-scope (`scopes`), `exclude`, and SHA-256-pinned `frozen_paths` archiving; detects cross-file and within-file AST-body code clones with compact `contract_diff` drift summaries (`CloneDriftRule`), decorator-aware dead functions, directional TF-IDF misplaced modules, hard vs. lazy import cycles, and static Python/PyTorch performance hotspots (`PerfRule`: in-function `ProcessPoolExecutor`, in-loop `torch.cat`, hot-path GPU→CPU syncs, uncached `torch.compile`).
3. **Targeted Test Selection (`select-tests`)** — Combines reverse static imports, historical test↔source co-change, path stems, symbol tokens, and AST clone-lineage transfer (`lineage_parity_tests` from donor modules) to pick minimal regression test files (~89% suite reduction), filtering out non-test product modules.
4. **Isolated Sandbox Verification (`verify-refactor`)** — Exports the base commit via `git archive` into a clean temporary directory, applies proposed edits, runs targeted tests + live dependency graph extraction, and certifies `CERTIFIED_SAFE` or rejects (`REJECTED_TESTS_FAILED`, `REJECTED_NEW_CYCLE`, `REJECTED_BREAKING_API`, `REJECTED_SYNTAX_ERROR`, `REJECTED_EDIT_ERROR`).
5. **Bounded Agent Loop (`agent-loop`)** — Runs a `Propose → Verify → Refine` loop (deterministic or backed by local Ollama / pluggable LLM) that feeds test failure output back on rejection and emits edits **only** when `CERTIFIED_SAFE`.
6. **Fast Pre-Commit Gate (`gate`)** — In well under a second (no tests), reviews staged/listed files and returns `PASS | WARN | BLOCK` with explicit reasons: new import cycles, public API breakage, blast radius, and incomplete structural walks (`unused_axes`).
7. **Single-Call Code Navigation (`explore`)** — One read-only call returns ranked definitions with verbatim numbered snippets, direct + 2-hop `callers`/`callees` labeled by edge source (AST / Tree-sitter / SCIP), local + cross-repo blast radius (with conformal CI when available), and top-3 minimal test hints. It is available in every MCP preset and the CLI.
8. **Notebook-Native Analysis (`*.ipynb`)** — Jupyter code cells are parsed through Python AST with line-preserving sanitization of `%`/`!`/`%%bash` magics and top-level `await`; notebooks participate in `IMPORTS`/`CALLS`/`blast_radius`/cross-repo federation, `explore`/`advise` render clean (`# cell N`) snippets instead of raw JSON/base64, markdown cells feed document grounding, and `.ipynb_checkpoints/` is classified as generated.
9. **Local Stdio MCP Server (`mcp-serve`)** — Exposes 9 typed tools over stdio JSON-RPC 2.0 (including `git_advisor_sync` in every writable preset for zero-shell indexing/syncing, `git_advisor_list_indexes` scanning `~/.git-advisor/indexes` + `repo_path` matching, dynamic per-call `database` switching, cross-repo `databases`/`workspace`, `minimal | review | refactor | full` presets, and automatic **module hot-reload**) to Antigravity, Codex, Cursor, or Hermes. See [docs/guides/02-mcp-setup.md](docs/guides/02-mcp-setup.md).
10. **Behavioural Witness & Provenance Quarantine (`v2.0.0`)** — literal-only 1-bit witness disambiguation, `provenance` tags (`verified_pass`, `witness:cluster_disambiguation`, `external_fix`, `repair_converged`), and CRC-gated retrieval that excludes quarantined repair records from L1 memory.
11. **Cross-Repo MemoryHub & Offline Consolidation (`v2.0.0`)** — atomic JSON hub for verified strategies and anti-precedents, plus `git-advisor consolidate` for schema-guarded quarantine archiving, duplicate cleanup, OOD anchor recalibration, and retention-gated ranker updates.

**Layered architecture (v2.0.0):** `domain/` (pure entities, Pydantic contracts, normalization, envelopes) ← `core/` (Git, graph, SQLite index, census, causal issues, 2D PCA embedding map) ← `extractors/` (Python AST, Jupyter notebooks, TypeScript, native C/C++, optional 22-language Tree-sitter including Vue SFC, SCIP overlay) ← `application/` (consolidated business logic & services with injected `UnitOfWork`) ← `infrastructure/` (SQLAlchemy/SQLite UoW) ← `interfaces/` (Typer CLI, typed MCP with hot-reload, auto-OpenAPI FastAPI with LRU graph cache) ← `viewer/` + `frontend/` (Vue 3 + TypeScript + Pinia + Vite UI managed via `pnpm`, compiled into a self-contained static bundle in `viewer/web/` with zero external CDN requests and zero Node.js runtime requirement).

---

## Connect as an MCP Server

Add this once to your MCP client config (for example `~/.gemini/config/mcp_config.json` in Antigravity). No hardcoded `--db` is needed — agents can discover indexes with `git_advisor_list_indexes` and pass `"database"` on any call:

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

Use `--read-only` to expose only the 6 read-only analysis tools (`git_advisor_list_indexes`, `git_advisor_advise`, `git_advisor_explore`, `git_advisor_optimize_structure`, `git_advisor_select_tests`, `git_advisor_gate`) and disable sandboxed test execution and index mutation (`git_advisor_verify_refactor`, `git_advisor_agent_loop`, `git_advisor_sync`). Use `--preset minimal|review|refactor|full` to trade off prompt tokens against available tools.

### Client Setup by Platform

Use the viewer tab **Corpus & Setup → MCP setup** or `git-advisor install --target <platform> --preset <preset>`; `--dry-run` previews changes without writing files.

| Platform | Config location | Automatic install command |
|---|---|---|
| **Antigravity** | `~/.gemini/config/mcp_config.json` | `git-advisor install --target antigravity --preset review` |
| **Codex** | `~/.codex/config.toml` | `git-advisor install --target codex --preset review` |
| **Cursor** | `~/.cursor/mcp.json` | `git-advisor install --target cursor --preset review` |
| **Hermes** | `~/.hermes/config.yaml` | `git-advisor install --target hermes --preset review` |

`review` (7 tools, default for `git-advisor install`) is the recommended preset for everyday use; it includes `git_advisor_sync` so a fresh agent can create/sync an index without shell access. Every client accepts `--preset minimal|review|refactor|full` and `--read-only`. The viewer's **MCP setup** panel generates and copies the exact config snippet without modifying local files.

### Composite Navigation, Cross-Repo Federation, and Index Sync

`git_advisor_explore` (CLI: `git-advisor explore`) closes the code-nav gap in one call. It accepts a natural-language `query`, an exact `symbol`, or `file:symbol`, stays strictly within `max_tokens` (default compact `2400`), and returns `targets`, numbered `snippets`, `callers`, `callees`, `blast_radius` (files/subsystems/conformal CI), `minimal_tests`, and a freshness report. Example:

```json
{"name": "git_advisor_explore", "arguments": {"symbol": "git_advisor/core/index.py:_scip_guard", "max_tokens": 2400}}
```

**Zero-checkout cross-repo graph (SQLite federation):** pass `databases: ["../repo_app.sqlite"]` or `workspace: "git-advisor-workspace.json"` to `explore` or `advise` to resolve imports in sibling indexes against the changed package exports without checking out the other repository. `git_advisor_list_indexes` reports each index's `packages` and top-level `exports`. Workspace config formats:

```json
{"databases": ["repo_lib.sqlite", "repo_app.sqlite"]}
```

A directory containing `*.sqlite` is also accepted as a workspace.

**Incremental sync:** `git-advisor sync --db repo.sqlite .` indexes only new commits from the indexed tip, is a sub-100 ms no-op with an unchanged `db_sha256` when already current, and optionally accepts `--scip` and `--cache-outcomes`. The ready-to-use GitHub Actions template is `.github/workflows/git-advisor-sync.yml` (caches the previous index, runs `sync`, uploads the fresh `.sqlite` + `.sha256`).

**Sealed A/B benchmarks:** `python benchmarks/sealed_runner.py` runs `benchmarks/configs/explore_code_nav_base.json` + `explore_code_nav_delta.json` and writes an immutable record to `benchmarks/sealed/<timestamp>_<slug>_<short_sha>.json` with git SHA/status, config/input SHA-256, paired latency/token/Hit@5 deltas, and gate verdict. See [benchmarks/configs/README.md](benchmarks/configs/README.md).

### `git_advisor` vs Cloud Code Graphs (SpannerCG and similar)

Positioning comparison, not a measured head-to-head benchmark:

| Dimension | `git_advisor` | Cloud Code Graphs (SpannerCG & cloud code-graph services) |
|---|---|---|
| Runtime and storage | Zero-cloud local SQLite index; no Docker/Spanner/GPU | Managed cloud graph backend (Spanner-style) and cloud auth |
| Language coverage | Python AST, TypeScript semantic graph, native C/C++, optional 21-language Tree-sitter, SCIP overlay | Cloud-ingested code graph; language coverage depends on managed pipeline |
| History and risk | Causal Git history, co-change, `LogCQRHurdle + ACI` conformal blast radius | Static graph / navigation; typically no calibrated change-risk layer |
| Agent navigation | One-call `explore`: snippets, 1–2 hop callers/callees, blast radius, test hints | Graph query API / IDE navigation |
| Multi-repo | SQLite federation: zero-checkout cross-repo blast radius via `databases`/`workspace` | Graph backed by cloud storage; checkout optional but backend is cloud-hosted |
| Verification | Isolated `git archive` `verify-refactor`, bounded `agent-loop`, fast deterministic `gate` | Static analysis / query results; verification is external |
| CI freshness | `git-advisor sync` + GitHub Actions cache/artifact workflow | Managed sync pipeline / cloud indexing service |

---

## MCP ON vs OFF Agent Benchmark

```mermaid
xychart-beta
    title "MCP ON vs OFF — Agent Wall Time per Task (seconds, lower is better)"
    x-axis ["optimize-structure", "select-tests", "gate", "code-nav (0 MCP)"]
    y-axis "Seconds" 0 --> 75
    bar "With MCP (ON)" [26.2, 20.4, 28.7, 25.4]
    bar "CLI via Shell (OFF)" [60.9, 67.8, 40.8, 24.2]
```

> Total across all 4 tasks in our controlled **Hermes CLI** A/B test (`ocg/deepseek-v4.1-flash`, fresh sessions, 12-turn budget): **100.7 s vs. 193.7 s (1.92× faster)** · **377,693 vs. 926,709 input tokens (−59.2%)** · **2,394 vs. 5,469 output tokens (−56.2%)** · **14 vs. 35 tool calls** · **4/4 accuracy in both arms**.

*Fair-comparison note:* the **OFF** arm had no MCP server, but still had terminal access and invoked the `git_advisor` CLI directly through the shell. So this measures **MCP tool calls vs. discovering and invoking the CLI via shell**, not MCP vs. no tooling at all.

<details>
<summary>Per-task A/B breakdown</summary>

| Task | ON (with MCP), s | OFF (CLI via shell), s | MCP calls in ON | Result |
|---|---:|---:|---:|---|
| `optimize-structure` top-3 candidates | 26.2 | 60.9 | 1 | both 3/3 |
| `select-tests` for `freshness.py` | 20.4 | 67.8 | 2 | both 5/5 |
| `gate` for `breaking.py` | 28.7 | 40.8 | 2 | both correct: `WARN`, 3 reason codes, 29 files |
| Navigate to `_scip_guard` implementation | 25.4 | 24.2 | 0 | both correct |

The benchmark also surfaced a real product bug: `git_advisor_list_indexes` with no `root_dir` scanned the gateway `cwd` instead of the configured `--db` directory. It now defaults to `database.parent`, covered by `tests/test_agent_loop_and_mcp.py`.

*Historical note:* this A/B predates `git_advisor_explore`; the sealed A/B above supersedes the `code-nav` row with a single-call MCP navigation result.

</details>

---

## Real-World Examples & Benchmarks

All evaluations below are **strictly causal** (only commits `< t` and files existing before `t`, zero future leakage). Reproduce every script via [benchmarks/README.md](benchmarks/README.md).

### Concrete findings on `pytest` (40,331 LOC, 81 `src/` files, 97 test files)
- **Found a real upstream dead function:** `optimize-structure` flagged `src/_pytest/fixtures.py::is_visibility_more_specific` (23 lines, orphaned in commit `a84e5039c`) with **0 false positives** across 277 zero-static-caller functions (sparing `@fixture(name="LineMatcher")` via decorator-alias parsing). `verify-refactor --candidate dead-1` selected 2 of 97 test files (`97.9%` suite reduction), ran **309 passing tests**, and issued **`CERTIFIED_SAFE`** (`-25 LOC`, `0` new cycles).
- **Verified real clone consolidations:** Caught `Dir.collect` ↔ `Package.collect` (`-13 LOC`, **198 passed**) and `_load_pytest_ini` ↔ `_load_ini_file` (`-6 LOC`, **25 passed**), with **0% false positives** across all 8 emitted clone clusters.
- **Caught a static-invisible behavioral trap:** `pytest`'s #1 cross-file AST clone (`collect_thread_exception` ↔ `collect_unraisable`, 35 identical lines) passed static analysis, yet `verify-refactor` rejected naive extraction (`REJECTED_TESTS_FAILED`) because tests assert the exact `warnings.warn(...)` source line and `-Werror` traceback depth. `optimize-structure` now flags stack-sensitive APIs automatically.

### Cross-Repository Zero-Shot Transfer (`v1.1.0`; 7 Unseen Non-Python Repos, `n = 1,387`)

Trained strictly on 6 Python repos (`pytest`, `flask`, `httpx`, `click`, `packaging`, `fastapi-template` — 1,246 causal commits / 43,294 rows), evaluated zero-shot across 7 unseen non-Python repos. **PASS@k** equals causal Hit@k (at least one ground-truth touched file in top-$k$).

| Method | Training Data | Macro PASS@1 | Macro PASS@5 | Macro Hit@10 | Mean Recall@5 | MRR |
|---|---|---:|---:|---:|---:|---:|
| `cochange_only` | Target history only | 10.0% | 24.6% | 34.8% | 11.2% | 0.160 |
| `history_knn` | Target commit subjects only | 28.1% | 42.5% | 49.3% | 25.2% | 0.340 |
| `bm25_only` | Full causal file tree | 25.8% | 42.8% | 50.3% | 26.1% | 0.330 |
| **`zero_shot_py_transfer`** | **6 Python repos ONLY (frozen)** | **32.1%** | **50.4%** | **57.7%** | **30.7%** | **0.400** |
| **`online_in_repo`** | Target repo online causal refit | **32.0%** | **52.2%** | **59.1%** | **31.6%** | **0.400** |

- **Zero-shot transfer beat `BM25` on 7 of 7 unseen repos** (`+7.6 pp` macro PASS@5) and captured **96.6% of full online in-repo retraining** (`50.4%` vs. `52.2%`) with zero target-repo tuning.
- **Conformal calibration (`LogCQRHurdle` + ACI)** maintained **93.0%–95.0%** coverage across all 7 repos (90% target), at **1.3–2.2 ms** query latency even on 72k-file `openjdk/jdk`.
- **34-language scale check (`v1.1.0`; `n = 1,700`):** Across 34 flagship repos (including `torvalds/linux`, `JetBrains/kotlin`, `rust-lang/rust`, `oven-sh/bun`, `dotnet/runtime`), `git_advisor` beat or tied `BM25` on **33 / 34 languages** (PASS@1 **19.4% → 30.7%**, PASS@5 **37.1% → 50.2%**, MRR `0.27 → 0.39`, `1.2–6.3 ms` CPU latency, **94.6%** mean coverage).
- **Fresh verification snapshot (v2.0.0):** **220 tests OK**; `perf_gate.py --repo .` **passed=true (9/9)** (`repo advise` p50 `47.45 ms`, compact `314` tokens; `freshness` `5.55 ms`; `gate` internal p50 `169.33 ms`); live stdio MCP benchmark **15/15 passed** (`p50 202.5 ms`); warm stdio MCP `advise` p50 `49.82 ms` (`185.27 ms` uncached).
- **Sealed A/B `explore` code-nav (PASS):** on this repository at index tip `c30caba1` with `_scip_guard`, shell `git grep` + per-file Read baseline was `200.4 ms / 11,559 tokens`; one `git_advisor_explore` call was `122.46 ms / 1,569 tokens` (`−38.89%` latency, `−86.43%` tokens, Hit@5 `1.0`, gates `max_p50_regression_pct=50` passed). Immutable record: `benchmarks/sealed/20261222T120950Z_explore-code-nav_c30caba1.json`, `sha256 caca7ab223e044c8f40da3021c346420e6a7b85dd0421f9ceda616b6fa430579`.

<details>
<summary>Per-repository results (7 unseen non-Python repos)</summary>

| Unseen Target Repo | Language(s) | Tracked Files | Eval (`n`) | `BM25` PASS@5 | **`ZeroShot-PY` PASS@1** | **`ZeroShot-PY` PASS@5** | `Online` PASS@5 | `LogCQR + ACI` 90% Cov. | `p50` Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DrKLO/Telegram` | Android Java / C++ | 9,059 | 187 | 51.9% | 53.5% | **70.1%** *(+18.2)* | 68.4% | **94.6%** | `1.3 ms` |
| `mrdoob/three.js` | JavaScript | 6,060 | 200 | 61.5% | 48.0% | **67.0%** *(+5.5)* | 68.5% | **95.0%** | `1.7 ms` |
| `dw-0/kiauh` | Bash / Shell | 295 | 200 | 55.5% | 39.5% | **63.5%** *(+8.0)* | 66.5% | **93.5%** | `1.5 ms` |
| `reactos/reactos` | C / C++ | 29,460 | 200 | 48.0% | 33.5% | **50.0%** *(+2.0)* | 53.5% | **93.0%** | `1.7 ms` |
| `eclipse-theia/theia` | TypeScript | 4,675 | 200 | 39.5% | 22.5% | **45.5%** *(+6.0)* | 50.0% | **95.0%** | `2.0 ms` |
| `microsoft/vscode` | TypeScript | 21,743 | 200 | 20.5% | 13.0% | **29.0%** *(+8.5)* | 29.0% | **94.5%** | `1.9 ms` |
| `openjdk/jdk` | Java / C++ | 72,398 | 200 | 23.0% | 15.0% | **28.0%** *(+5.0)* | 29.5% | **93.5%** | `2.2 ms` |

</details>

<details>
<summary>200-example live stdio MCP benchmark summary (11 repos)</summary>

| MCP Tool | Cases (`n`) | Pass Rate | p50 Latency | Measured Quality |
|---|---:|---:|---:|---|
| `git_advisor_list_indexes` | 10 | 100.0% | `32 ms` | Multi-directory discovery & error guards |
| `git_advisor_advise` | 65 *(8 repos)* | 100.0% | `1.14 s` | **80.0% Hit@5**, **66.4% Mean Recall@5**, **84.9% token reduction** (`330` vs `2,151` tokens) |
| `git_advisor_select_tests` | 60 *(6 repos)* | 100.0% | `366 ms` | **91.7% Hit@5**, **76.6% Mean Recall@5**, **89.1% suite reduction** |
| `git_advisor_optimize_structure` | 25 *(11 repos)* | 100.0% | `1.55 s` | Mean **525 tokens/plan**, `0` false hard import cycles across all 11 repos |
| `git_advisor_verify_refactor` | 20 *(4 repos)* | 95.0%* | `2.38 s` | All 5 verdicts certified (`CERTIFIED_SAFE`, `REJECTED_*`) |
| `git_advisor_agent_loop` | 10 *(6 repos)* | 100.0% | `1.13 s` | **0 uncertified patches leaked** across all runs |
| Protocol / `--read-only` | 10 | 100.0% | `0.8 ms` | JSONL + `Content-Length` framing, `-32601`, read-only isolation |

*\*The single miss in the 200-case run (`ver-05`) was a mutation test (`estimate_tokens -> 0`) that exposed a missing assertion in `tests/test_advise.py`, now fixed.*

</details>

---

## Interactive Web Viewer & Advanced CLI

Run `git-advisor --db repo.sqlite view` to open the local localhost UI (zero external requests, `127.0.0.1` only):

- **6 focused tabs (home Overview):** *Overview*, *Advise*, *Graph*, *Audit & Refactor*, *Gate & Tests*, and *Corpus & MCP* (with auto-generated setup snippets for Antigravity, Codex, Cursor, and Hermes).
- **Architecture Health Overview:** KPI cards for files/symbols, SCIP/AST/Heuristic edge shares, cycles, god nodes, freshness, and OOD geometry, plus clickable embedding-drift chart and one-click `Run Gate`, `Explore Symbol`, and `Run Audit`.
- **Modular Vue 3 + TypeScript 3D & 2D Graph:** shared graph model with smart 240-node render cap, offscreen force-layout Web Worker (non-blocking 3D relaxation), smooth cursor-anchored 2D wheel zoom, lazy 2D/3D renderer sync, inline method runner (`Advise`, `Gate`, `Audit`, `Select tests`) highlighting results directly on both 2D and 3D graphs, Hierarchy (Dagre) / Subsystems / Radial Focus layouts, live search, notebook markers, and overlays (`God nodes`, `Bridges`, `Cycles`, `Blast`).
- **Instant Commit Switching & Layer Navigation:** backend + client LRU graph cache with neighbor prefetch and stale-request cancellation, `◀ Prev / Next ▶`, `Compare from`, green/amber/red diff markers (`added` / `changed` / `removed`), `← Back`, `↑ Up a layer`, clickable breadcrumbs, and `Backspace` / `Alt+←` shortcuts.
- **Embedding Map & Drift:** 2D PCA commit trajectory scatter/line plot and structural drift `‖Δz‖` bar chart with click-to-jump navigation to any indexed commit.
- **Inspector Actions:** one-click `Focus 1-hop / 2-hop`, `Explore symbol`, `Select tests`, `Run Gate`, `Copy path`, cross-repo check, and clickable outgoing/incoming edges.

```bash
# Open the interactive graph viewer (or --read-only for the read-only analysis API)
git-advisor --db repo.sqlite view

# Import GitHub issues/PRs offline from JSONL for causal grounding
git-advisor --db repo.sqlite issues-import issues.jsonl

# Pre-cache causal SZZ outcomes and run a chronological risk benchmark
git-advisor --db repo.sqlite mine-outcomes --cache
git-advisor --db repo.sqlite benchmark-outcomes

# Consolidate memory/archive quarantine and recalibrate anchors offline
git-advisor --db repo.sqlite consolidate

# Generate a Markdown architecture report
git-advisor --db repo.sqlite report --output GRAPH_REPORT.md

# Run a bounded Propose -> Verify -> Refine loop with a local Ollama model
git-advisor --db repo.sqlite agent-loop --candidate dedup-1 --ollama-model qwen2.5-coder:7b --record

# Run the full test suite (220 tests, zero external services required)
python -m unittest discover -s tests -v
```

---

## Honest Status & Limitations

- **What works best today:** Python repositories with $\ge 20$ commits and an automated `pytest` or `unittest` suite (for full AST refactoring & live verification), plus any Git repository in any language for causal impact ranking, co-change, and calibrated blast-radius intervals.
- **Ultra-large monorepos with terse issue-ID titles:** In title-only mode on 22k–72k file monorepos (`microsoft/vscode` at `29.0%` PASS@5, `openjdk/jdk` at `28.0%` PASS@5), commit subjects like `"Fix #241912"` hit a lexical ceiling. `v1.1.0` adds **causal GitHub issue/PR body indexing** (`issues-import` / `issues-fetch`, see [docs/guides/08-issues.md](docs/guides/08-issues.md)) to supply pre-commit problem context.
- **Multi-language AST depth:** Python has full AST-body cloning, decorator-aware dead-code detection, and dependency extraction. TypeScript (`npm ci`), C/C++ (`pip install "git-advisor[native]"`), and **21 additional languages** via `pip install "git-advisor[polyglot]"` support semantic graph extraction (plus optional `--scip` overlays), while `optimize-structure` falls back to `graph_only` mode on non-Python repos.
- **Cold-start latency:** Running `git-advisor --db repo.sqlite mine-outcomes --cache` once pre-caches SZZ history and speeds up repeated `advise` calls on large repos.

For deeper docs, see [docs/contributing/architecture.md](docs/contributing/architecture.md), [docs/guides/05-scip-and-languages.md](docs/guides/05-scip-and-languages.md), and [docs/README.md](docs/README.md).

---

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)
