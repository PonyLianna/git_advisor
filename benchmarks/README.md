# Reproducible Benchmarks

**Metric note:** in the benchmark tables, **PASS@k** (also called Hit@k) is the fraction of strictly causal queries where at least one ground-truth touched file appears in the top-k ranked files; `hit1_pct`/`hit5_pct` in JSON output correspond to PASS@1/PASS@5.

This folder contains self-contained scripts to reproduce the headline benchmarks reported in [README.md](../README.md) with zero hardcoded paths or pre-trained model downloads.

## 1. Unit & Integration Test Suite (Offline, 159 tests)

Verifies every core subsystem (`advise`, `LogCQRHurdle + ACI`, `HybridImpactRanker`, `optimize-structure`, `select-tests`, `verify-refactor`, `agent-loop`, `mcp-serve`, and the local viewer):

```bash
python -m unittest discover -s tests -v
```

> On Windows, setting `OPENBLAS_NUM_THREADS=1` avoids OpenBLAS thread-pool exhaustion when running subprocess-heavy tests.

## 2. Performance Gate (Offline, real repo)

```bash
python benchmarks/perf_gate.py --repo .
```

Verifies incremental index reuse, token budgets, advise latency (synthetic + real repository), freshness, and gate latency (9 checks; expects `passed: true`).

## 3. Live Stdio MCP Benchmark (Offline + Optional OSS)

Spawns the real `python -m git_advisor mcp-serve` stdio JSON-RPC 2.0 server and tests all 7 MCP tools, JSONL + `Content-Length` framing, and `--read-only` isolation:

```bash
# Completely offline (~5 seconds)
python benchmarks/mcp_benchmark.py

# Include live clone & indexing of pallets/click
python benchmarks/mcp_benchmark.py --oss --output mcp_results.json
```

## 4. Cross-Repository Zero-Shot Transfer Benchmark (Python → 7 Unseen Languages)

Trains a single `HybridImpactRanker` strictly on 6 Python repositories (`pytest`, `flask`, `httpx`, `click`, `packaging`, `fastapi-template`), then evaluates strictly causal zero-shot transfer (`commits < t`, files existing before `t`) and online `LogCQRHurdle + ACI` coverage across 7 unseen non-Python repos (`openjdk/jdk`, `DrKLO/Telegram`, `microsoft/vscode`, `reactos/reactos`, `mrdoob/three.js`, `eclipse-theia/theia`, `dw-0/kiauh`):

```bash
# Quick smoke check (~20 seconds: 2 Python train repos -> 2 unseen targets, 25 commits each)
python benchmarks/cross_repo_transfer.py --quick

# Full 6-Python -> 7-unseen-repo benchmark (~1,387 strictly causal examples)
python benchmarks/cross_repo_transfer.py --eval-per-repo 200 --output cross_repo_results.json
```

Notes:
- Clones use `git clone --bare --filter=blob:none --single-branch` (metadata-only, lightweight) into a temporary directory that is cleaned up automatically unless `--workdir <dir> --keep-clones` is passed.
- Because repositories advance on GitHub over time, exact percentages may shift slightly if run against newer `HEAD` commits, while the relative ranking (`ZeroShot-PY > BM25` and `LogCQR + ACI ~90%+` coverage) remains reproducible.

## 5. Monorepo Causal Issue-Anchored Benchmark (Stage 1–2 / Gate 1)

Tests whether replacing terse monorepo commit titles (`"Fix #241912"`, `"8341234: Fix C2 crash"`) with strictly pre-commit issue descriptions (`created_at < first_fix_commit_at`, OpenJDK JBS changelog rollback, excluding GitHub PRs) raises Hit@5 on `microsoft/vscode` and `openjdk/jdk`, and freezes the remaining lexical-gap misses for Stage 3:

```bash
# 1. Collect strictly causal issue payloads (checkpointed JSONL; uses GITHUB_TOKEN or `gh auth token` if set)
python benchmarks/collect_monorepo_issues.py --target-per-repo 200 --output .benchmark_cache/monorepo_issues.jsonl

# 2. Run Gate 1 evaluation (Commit Title vs Issue Title+Meta vs Full Causal Issue) + error bucketing
python benchmarks/eval_monorepo_issues.py \
    --issues .benchmark_cache/monorepo_issues.jsonl \
    --workdir .benchmark_cache/monorepo_clones \
    --output .benchmark_cache/gate1_results.json \
    --lexical-gap-out .benchmark_cache/gate1_lexical_gap_misses.jsonl
```

## 6. Cross-Modal Space Alignment Probe (Stage 3–4 / Gate 2 — Monorepo & 12-Language Polyglot)

Fits pure-NumPy PCA, Orthogonal Procrustes + scale (*Plato's Key*), Ridge-Regularized CCA, and 3 mandatory controls (`raw_unaligned`, `random_orthogonal`, `ridge_projection`) strictly on training-only repository anchors, runs an orthogonal residual check, exports a frozen `.npz` artifact, and evaluates strictly held-out Gate 2 performance across **either** `openjdk/jdk` + `microsoft/vscode` causal issues **or** all **12 unseen languages** (`Python`, `Rust`, `C++`, `C`, `C#`, `Java`, `Kotlin`, `TypeScript`, `JavaScript`, `Go`, `Ruby`, `PHP`):

```bash
# 1. Dump leak-free training anchor texts & held-out 12-language eval texts
python benchmarks/space_bridge_probe.py --polyglot --eval-per-repo 100 \
    --dump-texts .benchmark_cache/polyglot_texts

# 2. Extract matched teacher_train.npz & heldout_eval.npz (supports hf / ollama / hashed)
#    Example with a small fast student (X) + large GPU teacher (Y):
python benchmarks/extract_teacher_npz.py \
    --texts-dir .benchmark_cache/polyglot_texts \
    --backend hf --x-model BAAI/bge-small-en-v1.5 --y-model Qwen/Qwen2.5-Coder-7B \
    --out-train .benchmark_cache/teacher_train.npz \
    --out-eval .benchmark_cache/heldout_eval.npz

#    (Or zero-GPU local check using --backend hashed)
python benchmarks/extract_teacher_npz.py \
    --texts-dir .benchmark_cache/polyglot_texts --backend hashed \
    --out-train .benchmark_cache/polyglot_train.npz \
    --out-eval .benchmark_cache/polyglot_eval.npz

# 3. Score Gate 2 on CPU across all 12 languages + all 5 alignment methods & controls
python benchmarks/space_bridge_probe.py --polyglot --eval-per-repo 100 \
    --teacher-npz .benchmark_cache/teacher_train.npz \
    --eval-npz .benchmark_cache/heldout_eval.npz \
    --output .benchmark_cache/gate2_polyglot_results.json
```

## 7. 34-Language Mega-Polyglot Benchmark (1,700 Strictly Causal Commits)

Disk-safe, resumable causal benchmark spanning **34 distinct programming languages** across 5 paradigms (Web/Backend, Systems/Compilers, Enterprise/Mobile, Functional/Formal, Scientific/Infra — including `torvalds/linux`, `JetBrains/kotlin`, `oven-sh/bun`, `rust-lang/rust`, `openjdk/jdk`, `dotnet/runtime`, `facebook/react`, `jgm/pandoc`, `ocaml/ocaml`, `leanprover/lean4`, `JuliaLang/julia`, `cp2k/cp2k`, and `OpenZeppelin/openzeppelin-contracts`):

```bash
python benchmarks/polyglot_34_benchmark.py --eval-per-repo 50 \
    --clone-timeout 420 \
    --output .benchmark_cache/polyglot_34_results.jsonl \
    --summary-out .benchmark_cache/polyglot_34_summary.json
```

## v1.1.0 Measurement Snapshot (Current Version)

Strictly causal results re-measured on `git-advisor 1.1.0` (metric `PASS@k` = `hit1_pct`/`hit5_pct`):

- **Cross-repository zero-shot transfer (7 unseen non-Python repos, n = 1,387):**
  `zero_shot_py_transfer` **PASS@1 32.1%**, **PASS@5 50.4%** (BM25: 25.8% / 42.8%);
  `online_in_repo` PASS@1 32.0%, PASS@5 52.2%; conformal 90% coverage 93.0%–95.0%;
  p50 latency 1.3–2.2 ms. ZeroShot-PY >= BM25 on 7/7 repos.
- **34-language mega-polyglot (34/34 languages, n = 1,700):**
  `zero_shot_py` **PASS@1 30.7%**, **PASS@5 50.2%** (BM25: 19.4% / 37.1%);
  `online_in_repo` PASS@1 31.1%, PASS@5 50.1%; ZeroShot-PY >= BM25 on 33/34 languages;
  `LogCQRHurdle + ACI` 90% coverage 86.0%–100.0% (mean 94.6%); p50 latency 1.2–6.3 ms.
- **v1.1.0 gates:** 159 tests OK; `perf_gate.py` passed; live stdio MCP benchmark 13/13 passed (p50 141.8 ms).
