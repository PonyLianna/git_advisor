# git_advisor

### Know what a change will break — before you edit a line.

**Fast, local, zero-GPU code intelligence (CLI + MCP server + optional Web UI) that cuts AI agent time by nearly 2× and token usage by ~59% using Git history, static analysis, and isolated sandbox verification.** *(v1.1.0)*

New here? Start with the [quickstart](docs/guides/01-quickstart.md) and [MCP setup guide](docs/guides/02-mcp-setup.md). The full documentation map is in [docs/README.md](docs/README.md).

## 3D Architecture Evolution

![3D evolution of git_advisor dependencies and structure](https://raw.githubusercontent.com/PonyLianna/git_advisor/main/docs/assets/structure-evolution-3d.gif)

*Animated 3D view of the indexed file-dependency graph across 7 architectural milestones — from the v0.1 monolith through v0.2 and layered SOLID refactoring to the v1.0 release (**323 → 208 files**, **551 → 342 file dependencies**). Explore it interactively in 3D or 2D with history diff, breadcrumbs, and the 2D PCA embedding map via `git-advisor --db repo.sqlite view`.*

## How It Works

```mermaid
flowchart LR
    Git["Git Repository\n(history, diffs, staging)"] --> Census["Census & Extractors\n(Python AST · TS · C/C++ · Polyglot · optional SCIP)"]
    Census --> DB["Local SQLite Index\n(no working-tree changes)"]
    DB --> Advise["advise\n(impact + blast radius)"]
    DB --> Tests["select-tests\n(~89% fewer tests)"]
    DB --> Audit["optimize-structure\n(clones · dead code · cycles)"]
    DB --> Gate["gate\n(PASS / WARN / BLOCK)"]
    DB --> Verify["verify-refactor\n(isolated git archive)"]
    Advise & Tests & Audit & Gate & Verify --> Out["AI Agents (MCP)\nDevelopers (CLI · Web UI)"]
```

```mermaid
xychart-beta
    title "MCP ON vs OFF — Agent Wall Time per Task (seconds, lower is better)"
    x-axis ["optimize-structure", "select-tests", "gate", "code-nav (0 MCP)"]
    y-axis "Seconds" 0 --> 75
    bar "With MCP (ON)" [26.2, 20.4, 28.7, 25.4]
    bar "CLI via Shell (OFF)" [60.9, 67.8, 40.8, 24.2]
```

> Total across all 4 tasks in our [Hermes CLI A/B benchmark](#mcp-on-vs-off-agent-benchmark): **100.7 s vs. 193.7 s (1.92× faster)** · **378k vs. 927k input tokens (−59.2%)** · **4/4 accuracy in both arms**.

`git_advisor` indexes Git history into a single local SQLite database without touching your working tree, builds a file/symbol dependency graph, and gives both developers and AI coding agents seven concrete capabilities:

1. **Impact & Risk Forecasting (`advise`)** — Given a natural-language task, predicts which files will change, estimates a calibrated conformal blast-radius interval, and surfaces hub-guarded historical risk precedents in ~330 tokens.
2. **Structure Optimization (`optimize-structure`)** — Detects cross-file and within-file AST-body code clones (clustered to prevent clique noise, flagging stack-sensitive APIs like `warnings.warn`), decorator-aware dead functions, directional TF-IDF misplaced modules, and hard import cycles vs. lazy runtime back-edges.
3. **Targeted Test Selection (`select-tests`)** — Combines reverse static imports, historical test↔source co-change, path stems, and symbol tokens to pick minimal regression test files (~89% suite reduction).
4. **Isolated Sandbox Verification (`verify-refactor`)** — Exports the base commit via `git archive` into a clean temporary directory, applies proposed edits, runs targeted tests + live dependency graph extraction, and certifies `CERTIFIED_SAFE` or rejects (`REJECTED_TESTS_FAILED`, `REJECTED_NEW_CYCLE`, `REJECTED_SYNTAX_ERROR`, `REJECTED_EDIT_ERROR`).
5. **Bounded Agent Loop (`agent-loop`)** — Runs a `Propose → Verify → Refine` loop (deterministic or backed by local Ollama / pluggable LLM) that feeds test failure output back on rejection and emits edits **only** when `CERTIFIED_SAFE`.
6. **Fast Pre-Commit Gate (`gate`)** — In well under a second (no tests), reviews staged/listed files and returns `PASS | WARN | BLOCK` with explicit reasons: new import cycles, public API breakage, blast radius, and incomplete structural walks (`unused_axes`).
7. **Local Stdio MCP Server (`mcp-serve`)** — Exposes 7 typed tools over stdio JSON-RPC 2.0 (with dynamic per-call `database` switching and `minimal | review | refactor | full` presets) to Antigravity, Codex, Cursor, or Hermes. See [docs/guides/02-mcp-setup.md](docs/guides/02-mcp-setup.md).

**Layered architecture (v1.1):** `domain/` (pure entities, Pydantic contracts, normalization, envelopes) ← `application/` (frameworks-agnostic services with injected `UnitOfWork`) ← `infrastructure/` (SQLAlchemy/SQLite storage, git/subprocess, extractors, optional local model) ← `interfaces/` (Typer CLI, typed MCP, auto-OpenAPI FastAPI). The browser UI is a zero-build ES-module app served by FastAPI/Uvicorn (`pip install -e ".[web]"`) with vendored Chart.js/Cytoscape and strict same-origin CSP.

---

## 60-Second Quickstart

Requires **Python 3.10+** and **Git** (`numpy` is required for `advise` / `optimize-structure`).

```bash
pip install -e ".[embeddings,web]"   # add "polyglot" for 21-language Tree-sitter support
# or, if pip is unavailable (common on Windows):
# uv pip install -e ".[embeddings,web]"

# 1. Index the last 100 commits of any local or remote Git repository
git-advisor --db repo.sqlite index /path/to/your-repo --limit 100

# 2. Forecast affected files & regression risk before editing (~330-token LLM context)
git-advisor --db repo.sqlite advise "fix token refresh expiry on login" --llm-context

# 3. Audit structural clones, dead code, misplaced files, and import cycles
git-advisor --db repo.sqlite optimize-structure --llm-context

# 4. Select minimal regression tests for a planned edit
git-advisor --db repo.sqlite select-tests --file src/auth/session.py

# 5. Verify a candidate refactoring in a clean isolated checkout (never mutates your repo)
git-advisor --db repo.sqlite verify-refactor --candidate dead-1 --record

# 6. Fast pre-commit gate (PASS | WARN | BLOCK) and Markdown architecture report
git-advisor --db repo.sqlite gate --staged
git-advisor --db repo.sqlite report --output GRAPH_REPORT.md
```

---

## Connect as an MCP Server

Add this once to your MCP client config (for example `~/.gemini/config/mcp_config.json` in Antigravity). No hardcoded `--db` is needed—agents can discover indexes with `git_advisor_list_indexes` and pass `"database"` on any call:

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

Use `--read-only` to expose only the 5 read-only analysis tools (`git_advisor_list_indexes`, `git_advisor_advise`, `git_advisor_optimize_structure`, `git_advisor_select_tests`, `git_advisor_gate`) and disable sandboxed test execution (`git_advisor_verify_refactor`, `git_advisor_agent_loop`). Use `--preset minimal|review|refactor|full` to trade off prompt tokens against available tools. Install into an agent config automatically with `git-advisor install --target cursor --preset review`.

---

## Client Setup by Platform

The same stdio server works with every supported client. Use the viewer tab **Corpus & Setup → MCP setup** or `git-advisor install --target <platform> --preset <preset>`; `--dry-run` previews changes without writing files.

| Platform | Config location | Manual snippet / command |
|---|---|---|
| **Antigravity** | `~/.gemini/config/mcp_config.json` | `{"mcpServers": {"git_advisor": {"command": "python", "args": ["-m", "git_advisor", "mcp-serve"]}}}` · `git-advisor install --target antigravity --preset review` |
| **Codex** | `~/.codex/config.toml` | `[mcp_servers.git_advisor]` / `command = "python"` / `args = ["-m", "git_advisor", "mcp-serve"]` · `git-advisor install --target codex --preset review` |
| **Cursor** | `~/.cursor/mcp.json` | `{"mcpServers": {"git_advisor": {"command": "python", "args": ["-m", "git_advisor", "mcp-serve"]}}}` · `git-advisor install --target cursor --preset review` |
| **Hermes** | `~/.hermes/config.yaml` | `mcp_servers:` → `git_advisor:` with `command: "python"` and `args: ["-m", "git_advisor", "mcp-serve"]` · `git-advisor install --target hermes --preset review` |

`review` (5 tools, default for `git-advisor install`) is the recommended preset for everyday use to avoid paying the token cost of all 7 schemas; all clients accept `--preset minimal|review|refactor|full` to limit exposed tools; run `python -m git_advisor mcp-serve --read-only` (or pass `"mcp-serve", "--read-only"` in the args array) to expose only the five read-only analysis tools. Agents discover local indexes through `git_advisor_list_indexes` or use the server's default `--db`. The viewer's **MCP setup** panel generates the exact snippet and command for the selected client and preset, and copies it to the clipboard — it never writes configuration files.

---

## MCP ON vs OFF Agent Benchmark

What does the MCP server actually save an AI coding agent? We ran a controlled A/B test through the **Hermes CLI** with identical profile settings, model `ocg/deepseek-v4.1-flash`, fresh sessions, a 12-turn budget, and a snapshot of this repository. The **ON** arm connected `git_advisor` MCP (7 tools); the **OFF** arm had no MCP but could still run terminal commands — and did use the `git_advisor` CLI there. So this compares **MCP tool calls vs. discovering and invoking the CLI through the shell**, not MCP vs. no tooling at all.

### Tasks and results

| Task | ON (with MCP), s | OFF (CLI via shell), s | MCP calls in ON | Result |
|---|---:|---:|---:|---|
| `optimize-structure` top-3 candidates | 26.2 | 60.9 | 1 | both 3/3 |
| `select-tests` for `freshness.py` | 20.4 | 67.8 | 2 | both 5/5 |
| `gate` for `breaking.py` | 28.7 | 40.8 | 2 | both correct: `WARN`, 3 reason codes, 29 files |
| Navigate to `_scip_guard` implementation | 25.4 | 24.2 | 0 | both correct |

### Bottom line

- **Accuracy:** **4/4 with MCP and 4/4 without it.** In this small sample, MCP did not change correctness; the baseline agent could discover the CLI and finish the code-navigation task too.
- **Speed:** mean **25.2 s ON vs. 48.4 s OFF**; total **100.7 s vs. 193.7 s** — **1.92× faster with MCP**.
- **Token efficiency:** input tokens **377,693 vs. 926,709 (−59.2%)**; output tokens **2,394 vs. 5,469 (−56.2%)**.
- **Tool overhead:** **14 tool calls vs. 35**; **5 of the 14 ON calls were MCP calls**.
- **Product fix found by the benchmark:** `git_advisor_list_indexes` with no `root_dir` scanned the gateway process's `cwd` instead of the directory of the configured `--db`, causing a long/hung lookup under the Hermes gateway. It now defaults to `database.parent`, with a regression check in `tests/test_agent_loop_and_mcp.py`.

The takeaway: agents that already have shell access still finish the same tasks correctly without MCP, but exposing `git_advisor` as first-class MCP tools removes CLI discovery and shell round-trips, cutting wall time nearly in half and token use by more than half in this benchmark.

---

## Real-World Examples & Benchmarks

All benchmarks below were evaluated **strictly causally** (at `parent_sha`, zero future leakage) across **200 live stdio MCP calls spanning 11 real repositories** (`pytest`, `flask`, `httpx`, `click`, `packaging`, `fastapi-template`, `pythonQEPest`, `fonline`, `linux-kunit`, `linux-leds`, and `git_advisor`).

### Concrete findings on `pytest` (40,331 LOC, 81 `src/` files, 97 test files)
- **Found a real upstream dead function:** `optimize-structure` flagged `src/_pytest/fixtures.py::is_visibility_more_specific` (23 lines, orphaned in commit `a84e5039c`) with **0 false positives** across 277 zero-static-caller functions (correctly sparing `@fixture(name="LineMatcher")` via decorator-alias parsing). Zero-config `verify-refactor --candidate dead-1` auto-selected 2 of 97 test files (`97.9%` suite reduction), ran **309 passing tests**, and issued **`CERTIFIED_SAFE`** (`-25 LOC`, `0` new cycles).
- **Verified real clone consolidations:** Caught `Dir.collect` ↔ `Package.collect` (`-13 LOC`, **198 passed**) and `_load_pytest_ini` ↔ `_load_ini_file` (`-6 LOC`, **25 passed**), with **0% false positives** across all 8 emitted clone clusters.
- **Caught a static-invisible behavioral trap:** `pytest`'s #1 cross-file AST clone (`collect_thread_exception` ↔ `collect_unraisable`, 35 identical lines) passed static analysis, yet `verify-refactor` rejected naive extraction (`REJECTED_TESTS_FAILED`) because `pytest` tests assert the exact `warnings.warn(...)` source line and `-Werror` traceback depth. `optimize-structure` now flags stack-sensitive APIs automatically.

### 200-Example Live MCP Benchmark Summary

| MCP Tool | Cases (`n`) | Pass Rate | p50 Latency | Measured Quality |
|---|---:|---:|---:|---|
| `git_advisor_list_indexes` | 10 | 100.0% | `32 ms` | Multi-directory discovery & error guards |
| `git_advisor_advise` | 65 *(8 repos)* | 100.0% | `1.14 s` | **80.0% Hit@5**, **66.4% Mean Recall@5**, **84.9% token reduction** (`330` vs `2,151` tokens) |
| `git_advisor_select_tests` | 60 *(6 repos)* | 100.0% | `366 ms` | **91.7% Hit@5**, **76.6% Mean Recall@5**, **89.1% suite reduction** |
| `git_advisor_optimize_structure` | 25 *(11 repos)* | 100.0% | `1.55 s` | Mean **525 tokens/plan**, `0` false hard import cycles across all 11 repos |
| `git_advisor_verify_refactor` | 20 *(4 repos)* | 95.0%* | `2.38 s` | All 5 verdicts certified (`CERTIFIED_SAFE`, `REJECTED_TESTS_FAILED`, `REJECTED_NEW_CYCLE`, `REJECTED_SYNTAX_ERROR`, `REJECTED_EDIT_ERROR`) |
| `git_advisor_agent_loop` | 10 *(6 repos)* | 100.0% | `1.13 s` | **0 uncertified patches leaked** across all runs |
| Protocol / `--read-only` | 10 | 100.0% | `0.8 ms` | JSONL + `Content-Length` framing, `-32601`, read-only isolation |

*\*The single miss in the 200-case run (`ver-05`) was a mutation test (`estimate_tokens -> 0`) that exposed a missing assertion in `tests/test_advise.py`, now fixed.*

### Cross-Repository Zero-Shot Transfer Benchmark (v1.1.0; 7 Unseen Non-Python Repos, `n = 1,387`)

To verify generalization beyond Python, a single `HybridImpactRanker` was trained **strictly on 6 Python repos** (`pytest`, `flask`, `httpx`, `click`, `packaging`, `fastapi-template` — 1,246 causal training commits / 43,294 candidate rows) and evaluated **zero-shot and strictly causally** (only commits $< t$ and files existing before $t$) across **1,387 commits on 7 completely unseen non-Python repositories** (Java, Android Java/C++, JavaScript, TypeScript, C/C++, and Bash). Here **PASS@k** is the causal hit rate: at least one ground-truth touched file appears in the top-$k$ ranked files (the same definition as Hit@k in the benchmark scripts).

| Method | Training Data | Macro PASS@1 | Macro PASS@5 | Macro Hit@10 | Mean Recall@5 | MRR |
|---|---|---:|---:|---:|---:|---:|
| `cochange_only` | Target history only | 10.0% | 24.6% | 34.8% | 11.2% | 0.160 |
| `history_knn` | Target commit subjects only | 28.1% | 42.5% | 49.3% | 25.2% | 0.340 |
| `bm25_only` | Full causal file tree | 25.8% | 42.8% | 50.3% | 26.1% | 0.330 |
| **`zero_shot_py_transfer`** | **6 Python repos ONLY (frozen)** | **32.1%** | **50.4%** | **57.7%** | **30.7%** | **0.400** |
| **`online_in_repo`** | Target repo online causal refit | **32.0%** | **52.2%** | **59.1%** | **31.6%** | **0.400** |

| Unseen Target Repo | Language(s) | Tracked Files | Eval (`n`) | `BM25` PASS@5 | **`ZeroShot-PY` PASS@1** | **`ZeroShot-PY` PASS@5** | `Online` PASS@5 | `LogCQR + ACI` 90% Cov. | `p50` Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DrKLO/Telegram` | Android Java / C++ | 9,059 | 187 | 51.9% | 53.5% | **70.1%** *(+18.2)* | 68.4% | **94.6%** | `1.3 ms` |
| `mrdoob/three.js` | JavaScript | 6,060 | 200 | 61.5% | 48.0% | **67.0%** *(+5.5)* | 68.5% | **95.0%** | `1.7 ms` |
| `dw-0/kiauh` | Bash / Shell | 295 | 200 | 55.5% | 39.5% | **63.5%** *(+8.0)* | 66.5% | **93.5%** | `1.5 ms` |
| `reactos/reactos` | C / C++ | 29,460 | 200 | 48.0% | 33.5% | **50.0%** *(+2.0)* | 53.5% | **93.0%** | `1.7 ms` |
| `eclipse-theia/theia` | TypeScript | 4,675 | 200 | 39.5% | 22.5% | **45.5%** *(+6.0)* | 50.0% | **95.0%** | `2.0 ms` |
| `microsoft/vscode` | TypeScript | 21,743 | 200 | 20.5% | 13.0% | **29.0%** *(+8.5)* | 29.0% | **94.5%** | `1.9 ms` |
| `openjdk/jdk` | Java / C++ | 72,398 | 200 | 23.0% | 15.0% | **28.0%** *(+5.0)* | 29.5% | **93.5%** | `2.2 ms` |

- **Zero-shot transfer beat `BM25` on 7 of 7 unseen repos** (`+7.6 pp` macro PASS@5) and captured **96.6% of full online in-repo retraining** (`50.4%` vs. `52.2%`) with zero target-repo tuning.
- **Conformal calibration (`LogCQRHurdle` + ACI)** maintained **93.0%–95.0%** empirical coverage across all 7 languages (90% target), and inverted-index BM25 kept query latency at **1.3–2.2 ms** even on 72k-file `openjdk/jdk`.
- **No pre-training required:** In normal use, `git-advisor advise` automatically fits the ranker and conformal calibrator on-the-fly from your repository's own Git history (zero weights or GPU needed).
- **34-language scale check (v1.1.0; `n = 1,700` commits across 34 distinct languages):** Extending zero-shot transfer to 34 flagship repositories (from `torvalds/linux` 97k files and `JetBrains/kotlin` 121k files to `rust-lang/rust`, `oven-sh/bun`, `dotnet/runtime`, `jgm/pandoc`, `ocaml/ocaml`, `leanprover/lean4`, `JuliaLang/julia`, `cp2k/cp2k`, and `OpenZeppelin/openzeppelin-contracts`), `git_advisor` beat or tied `BM25` on **33 / 34 languages** (macro **PASS@1 19.4% → 30.7%**, **PASS@5 37.1% → 50.2%**, `0.27 → 0.39` MRR, `1.2–6.3 ms` CPU latency) and maintained **86.0%–100.0% (`94.6%` mean) `LogCQRHurdle + ACI` coverage across all 34 languages**.
- **v1.1.0 verification snapshot:** full suite **159 tests OK** (`93.53 s`), `perf_gate.py` **passed=true** (advise p50 `205 ms`, gate internal p50 `135 ms`), live stdio MCP benchmark **13/13 passed** (`p50 141.8 ms`).
- **Reproduce these benchmarks:** See [benchmarks/README.md](benchmarks/README.md) for self-contained scripts (`python benchmarks/mcp_benchmark.py`, `python benchmarks/cross_repo_transfer.py --eval-per-repo 200`, and `python benchmarks/polyglot_34_benchmark.py --eval-per-repo 50`).

---

## Honest Status & Limitations

- **What works best today:** Python repositories with $\ge 20$ commits and an automated `pytest` or `unittest` suite (for full AST refactoring & live verification), plus any Git repository in any language for causal impact ranking, co-change, and calibrated blast-radius intervals.
- **Ultra-large monorepos with terse issue-ID titles:** On 22k–72k file monorepos (`microsoft/vscode` at `31.5%` Hit@5, `openjdk/jdk` at `24.5%` Hit@5) where commit titles often say only `"Fix #241912"` or `"8341234: Fix C2 crash"`, title-only grounding hits a ceiling without issue bodies or learned symbol-level embeddings.
- **Multi-language AST depth:** Python has full AST-body cloning, decorator-aware dead-code detection, and dependency extraction. TypeScript (`npm ci`), C/C++ (`pip install -e ".[native]"`), and 21 additional languages via the optional `polyglot` extra (`pip install -e ".[polyglot]"`) support semantic graph extraction, while `optimize-structure` falls back to `graph_only` mode on non-Python repos.
- **Cold-start latency:** Running `git-advisor --db repo.sqlite mine-outcomes --cache` once pre-caches SZZ history and speeds up repeated `advise` calls on large repos.

---

## Interactive Graph Viewer, Operational Benchmarks & Advanced CLI

`git_advisor` also ships a local localhost web viewer (`git-advisor --db repo.sqlite view`) with five product tabs (Advise & Impact, Graph & Topology, Audit & Refactor, Pre-Commit Gate & Tests, Corpus & Setup), index freshness and SCIP badges, dark/light themes, and interactive graph overlays. Everything is local HTML/CSS/vanilla JS served from `127.0.0.1` with `Content-Security-Policy: default-src 'self'` and zero external requests:

```bash
# Open the interactive graph viewer (or --read-only for the read-only analysis API)
git-advisor --db repo.sqlite view

# Pre-cache causal SZZ outcomes (reverts, Fixes: trailers, symbol-overlap follow-ups)
git-advisor --db repo.sqlite mine-outcomes --cache

# Run a chronological risk benchmark on mature commits
git-advisor --db repo.sqlite benchmark-outcomes

# Run a bounded Propose -> Verify -> Refine loop with a local Ollama model
git-advisor --db repo.sqlite agent-loop --candidate dedup-1 --ollama-model qwen2.5-coder:7b --record

# Run the full unit test suite (159 tests, zero external services required)
python -m unittest discover -s tests -v
```

For deeper documentation on the architecture graph, embeddings, and operational workflows, see [docs/contributing/architecture.md](docs/contributing/architecture.md) and [docs/README.md](docs/README.md).

---

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)
