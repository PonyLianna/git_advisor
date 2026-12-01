# Reproducible Benchmarks

This folder contains self-contained scripts to reproduce the headline benchmarks reported in [README.md](../README.md) with zero hardcoded paths or pre-trained model downloads.

## 1. Unit & Integration Test Suite (Offline, 98 tests)

Verifies every core subsystem (`advise`, `LogCQRHurdle + ACI`, `HybridImpactRanker`, `optimize-structure`, `select-tests`, `verify-refactor`, `agent-loop`, `mcp-serve`, and the local viewer):

```bash
python -m unittest discover -s tests -v
```

> On Windows, setting `OPENBLAS_NUM_THREADS=1` avoids OpenBLAS thread-pool exhaustion when running subprocess-heavy tests.

## 2. Live Stdio MCP Benchmark (Offline + Optional OSS)

Spawns the real `python -m git_advisor mcp-serve` stdio JSON-RPC 2.0 server and tests all 6 MCP tools, JSONL + `Content-Length` framing, and `--read-only` isolation:

```bash
# Completely offline (~5 seconds)
python benchmarks/mcp_benchmark.py

# Include live clone & indexing of pallets/click
python benchmarks/mcp_benchmark.py --oss --output mcp_results.json
```

## 3. Cross-Repository Zero-Shot Transfer Benchmark (Python → 7 Unseen Languages)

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
