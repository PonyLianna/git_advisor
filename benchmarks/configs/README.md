# Sealed benchmark configs

`benchmarks/sealed_runner.py` reads a base config plus a compact **delta** config and writes
an immutable comparison record to `benchmarks/sealed/<timestamp>_<slug>_<short_sha>.json`.
Records include git SHA, working-tree dirtiness, config/input SHA-256 digests, paired metrics,
deltas, and gate verdicts. Existing sealed files are never overwritten.

Schema:

- base config: `schema: sealed-base-v1`, `question`, `scenario`, `repo`, `database`,
  `symbol`, `runs`, `max_tokens`, `baseline_strategy`, `candidate_strategy`, optional `expected_path`.
- delta config: `schema: sealed-delta-v1`, `question`, optional `slug`,
  `baseline` (string or `{strategy}`), `override` (string or `{strategy, ...params}`),
  `gates` (`max_p50_regression_pct`, `min_token_reduction_pct`, `min_hit_at_5`).

Supported scenario: `explore_code_nav`. Baseline strategies: `shell_grep_read` (default) and
`legacy_advise_select`; candidate strategy: `git_advisor_explore`. The default shell baseline
models agent tool calls: one `git grep` plus one separate subprocess Read per matched Python
file (so latency includes per-call process startup; the token count includes grep output and
full matched file contents).

Run:

```bash
python benchmarks/sealed_runner.py
```

`benchmarks/perf_gate.py` and `benchmarks/mcp_benchmark.py` also accept `--seal` to write a
single-run sealed record through `seal_single_run`.
