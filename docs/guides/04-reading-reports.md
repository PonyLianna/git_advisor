# How to Read git_advisor Responses

## `advise`

- **`files[]`** — files that most often change alongside similar edits in history.
  This is a hint, not a verdict.
- **`blast radius`** — how many files such an edit usually touches (a historical interval).
- **`confidence_gate`** — whether to trust the prediction: `confident`, `caution`, `abstain`.
- **`envelope.confidence_tier`** — the human-readable summary: `high | medium | low | speculative`.
  `confidence_factors` explains why this tier was chosen (limited history, parser gaps,
  stale index, etc.).
- **`freshness`** appears only when the index is stale: there are new commits after
  indexing, focus files were modified, or you are in a different `git worktree` than the
  one indexed. If the field is absent, everything is fresh and no extra tokens were spent.
- **`llm_context`** — a compact version for passing to a model. The budget is usually
  ≤ 350 tokens; with `include_snippets`, code snippets are added within the `max_tokens`
  budget (default 18000; viewer slider 500–4000), numbered as `<line>\t<text>` and without
  cutting a function in half.

## `gate`

- **`verdict`** — `PASS | WARN | BLOCK`.
- **`reasons[]`** — each reason has `code`, `severity`, and `message`:
  `new_cycle`, `breaking_api`, `high_risk`, `blast_radius_exceeded`, `incomplete_walk`,
  `syntax_error`.
- **`risk_axes`** — separate `upstream` (who calls the affected code) and `downstream`
  (what it calls). If traversal stopped at `max_hops`, `node_limit`, or an unsupported
  language, this is visible in `unused_axes`, and `incomplete_walk` is `true`: the risk
  does not pretend to be low.
- **`elapsed_ms`** — internal check duration.

## `report` (GRAPH_REPORT.md)

```bash
python -m git_advisor --db $DB report --output GRAPH_REPORT.md
```

The Markdown report contains:

- edge shares by source: `SCIP` (compiler graph), `AST` (source parsing), and `HEURISTIC`
  (heuristics/text links);
- **god nodes** — architectural hubs (highly connected nodes, excluding file nodes and
  single-edge stubs);
- **surprising connections** — unexpected cross-module bridges: the only edge between two
  modules (`sole_bridge`) or low-confidence links;
- detected import cycles.

## `optimize-structure` and `verify-refactor`

- `predicted_outcome` — expected utility, risk, and the number of affected caller files.
- Verifier verdicts: `CERTIFIED_SAFE`, `REJECTED_TESTS_FAILED`, `REJECTED_NEW_CYCLE`,
  `REJECTED_SYNTAX_ERROR`, `REJECTED_EDIT_ERROR`, `REJECTED_BREAKING_API`,
  `INCONCLUSIVE_BASELINE_FAILED`.
- `breaking_api` lists public API breakages: removed or renamed public functions and
  classes, changed signatures, removed or changed FastAPI routes, and removed ORM models.

## What the tool honestly does not promise

- It is not a full type checker: for languages without a local AST parser, the graph is
  built from SCIP or heuristics.
- Forecasts are probabilistic; with limited history, `confidence_tier` will be low.
- `gate` is intentionally fast and does not run tests; that remains the job of
  `select-tests` and `verify-refactor`.

## How this appears in the web viewer

- The **Advise & Impact** tab shows `envelope.confidence_tier`, confidence factors,
  `blast_radius`, and `problem_risk`; clicking a file highlights `witness_path` on the graph.
- The **Graph & Topology** tab includes God nodes / Bridges / Cycles / Blast radius
  overlays and exports `GRAPH_REPORT.md` via **Export report**.
- The **Audit & Refactor** tab shows `optimize-structure` candidates and runs
  `verify-refactor` asynchronously (**Verify in Sandbox**), including `strict_api`.
- The **Pre-Commit Gate & Tests** tab shows `verdict`, reason cards, `risk_axes` (with
  explicit `incomplete_walk`), and Smart Test Selector with `suite_reduction_pct`.
- The **Corpus & Setup** tab shows `census` and prepares `.git-advisor.json` and the MCP config.
- The **Freshness** badge in the header reflects `GET /api/freshness` (`commits_behind`,
  `stale_focus_files`, `diverged`, `worktree_mismatch`); **Re-index** reindexes the local clone.
