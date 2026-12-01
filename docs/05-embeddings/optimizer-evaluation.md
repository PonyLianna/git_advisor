# Embedding optimizer evaluation

## Affected-file ranking on held-out history

Each method ranked the same pool of up to 24 candidates for each of 320 historical queries in five Python repositories. The reported recall gives equal weight to repositories across the 84 queries with observed affected files. The checkpoint and ranking inputs use earlier history. The new attention ranking was frozen before grading. [Benchmark script](../../fixtures/benchmark_candidate_attention.py) · [Rankings, budgets, and confidence intervals](../../.pilot/optimizer-audit/attention/report.json)

| Ranker | Recall at 5 |
| --- | ---: |
| Historical retrieval | 51.1% |
| CRAFT-inspired target-conditioned attention | 48.4% |
| Graph reachability | 47.9% |
| Expanded typed paths | 46.1% |
| Supervised role and message features | 43.1% |
| Graph JEPA | 42.9% |

The attention reranker uses portable typed neighborhoods available at the query commit. The published CRAFT implementation uses learned node IDs and recent temporal interactions. The result applies to the adaptation evaluated here. Its paired recall difference versus Graph JEPA was +5.5 percentage points with a 95% interval of +2.9 to +8.3. Its difference versus historical retrieval was −2.7 points with a 95% interval of −8.1 to +3.0. [CRAFT paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/036912a83bdbb1fd792baf6532f102d8-Paper-Conference.pdf) · [Official implementation](https://github.com/luyi256/CRAFT)

Historical retrieval missed every affected file in 21.4% of affected queries on a repository-macro basis. It found every affected file in 33.2%. Reducing the shortlist to three cut the review budget from 1,600 to 960 slots across the 320 queries and reduced recall from 51.1% to 35.2%. The all-missed rate rose to 35.3%. These slots measure review volume. Time to a validated human or LLM decision remains unmeasured for this workflow.

## Decisions on implemented alternatives

This replay checks 20 archived pairs with 40 committed implementations, comprising the 16 repository tasks from the graph-evidence evaluation and four pairs from Stage 05. It rebuilds the base graph, applies each registered plan's declarations, and compares the default objective with the same objective on the actual graphs of viable implementations. The replay uses one base snapshot per task to isolate direct structural projection. It keeps the previously recorded acceptance outcomes and checks for newly created indexed call cycles on actual patches. Methods in the table share the same projected eligibility checks and leave a tie unresolved. [Reproducible replay](../../fixtures/benchmark_optimizer_workflow.py) · [Individual plans and outcomes](../../.pilot/optimizer-audit/workflow/workflow-report.json)

| Method | Unique decisions | Viable decisions | Lowest observed cost among tested viable variants |
| --- | ---: | ---: | ---: |
| Default embedding objective | 13 / 20 | 13 / 13 | 12 / 13 |
| Fewest declared graph facts | 11 / 20 | 11 / 11 | 11 / 11 |
| Fewest planned files | 5 / 20 | 5 / 5 | 5 / 5 |

The optimizer resolved two more pairs than counting declared facts. One of its choices on the overall sample was suboptimal. The HTTPX query-parameter pair had a lower observed objective for reuse than for the new helper. This outcome measures the current weighted structural cost within the candidate set and the 20 observed tasks. It also leaves seven ties visible. All three observed call cycles were flagged in advance, while the 37 other plans had no cycle alert. The three positives limit the confidence one can place in that result.

The 37 eligible scenarios projected 66 indexed graph facts. All 66 were observed in the prepared implementations. There were 118 observed facts, leaving **52 undeclared facts**, or **1.41 per implementation** on average. Agreement on explicit, intentionally fulfilled operations measures the simulator's contract. Coverage of the actual changes was **55.9%**. On the separate four-pair Stage 05 experiment, the additional-facts JEPA forecast led to **2.07** total-fact MAE, while the declared-only baseline gave **1.25**. [Stage 05 forecast results](../07-jepa-predictor/stage02-stage05-results.md#05--action-conditioned-forecasts-on-paired-implementations)

## Run time and setup

The backend scope of the already local FastAPI repository indexed 64 commits in **7.47 seconds** including CLI startup. The new index occupied **13.84 MB**. This measurement uses cached Git objects and excludes network cloning. [Index measurement](../../.pilot/optimizer-audit/index-timing.json)

The viewer timings used 20 warm sequential local HTTP runs with four alternatives, including JSON parsing and serialization and saving the comparison packet to SQLite. The optimization endpoint reuses the saved packet. The timed path ends at the structural recommendation. [Isolated timing samples](../../.pilot/optimizer-audit/isolated-timing/report.json)

| Local operation | Median | P95 |
| --- | ---: | ---: |
| Compare and save planning evidence | 481 ms | 510 ms |
| Optimize alternatives from the existing packet | 290 ms | 308 ms |
| Compare and then optimize | 767 ms | 805 ms |

The existing planning UI accepts declarations as JSON, an optional goal commit, and four weights. In the FastAPI demonstration, preserving the base with default weights favors the route helper. A goal vector set to the service scenario and an objective using only embedding distance selects the new service. Scope and direction also change the evidence. On the demonstration base, `backend/app` had 245 nodes and 540 edges, and the combined frontend/backend index had 443 nodes and 968 edges. The latter included 21 indexed `REQUESTS` edges across that boundary. Keep both layers in scope when evaluating a frontend-to-backend change. Use the isolated backend scope for narrower questions. [Objective and configuration](embedding-optimization.md)

## Reproduce the audit

Run these from the project root with the existing pilot snapshots and the PyTorch research environment. Use new output directories. The attention script checks the existing Stage 02 and module-impact receipts before scoring.

```powershell
python -m fixtures.benchmark_candidate_attention freeze --output .pilot/optimizer-audit-replay/attention
python -m fixtures.benchmark_candidate_attention grade --output .pilot/optimizer-audit-replay/attention
python -m fixtures.benchmark_optimizer_workflow --output .pilot/optimizer-audit-replay/workflow
python -m unittest discover -s tests
```

## Follow-up on recommendation reliability

The optimizer now emits the numerical ranking and a separate recommendation. It leaves a recommendation open if it cannot compare at least two plans, the lowest score is tied or changes within the ±25% weight ranges, or the indexed scope has an identified coverage gap for a scored plan. On the 20 archived pairs it issued a preferred projection for 10, nine of which had the smallest observed cost. The three additional deferrals were all single-plan comparisons and would have been correct choices. The HTTPX query-parameter case still passed the guard. The predicted leader touched two files and picked up one undeclared graph fact in its implementation, giving it a cost of 6.73 versus 4.45 for reuse. The current guard demonstrates weight and scope sensitivity. This replay provides no evidence of a reduction in the observed choice error. [Guarded replay](../../.pilot/optimizer-guardrail-final/workflow-report.json)

The FastAPI example compares the same declarations in the backend-only scope and across the full frontend/backend index. In the backend scope, the report requests review and exposes a `REQUESTS` dependency from `frontend/src/client/services.ts` to the edited users route. With both layers in scope the same plan is still first and the projection passes the recommendation check. The exposed link was already in the indexed graph. The new check makes omissions from the comparison visible. On the follow-up local run of 20 warm requests, the median for comparison and optimization was 0.95 seconds. The optimizer on its own took 0.34 seconds median from a saved comparison. This run measures elapsed time on the local viewer. [Backend result](../../.pilot/optimizer-guardrail/fastapi-backend.json) · [Full scope result](../../.pilot/optimizer-guardrail/fastapi-all.json) · [Samples](../../.pilot/optimizer-guardrail-final/workflow-report.json)

The archived 320-query replay also evaluated a fixed reciprocal-rank fusion of the historical and attention top-five lists. The two source rankings receive equal weight, with rank offset 10. The fusion was frozen from the existing rankings before its separate grading run. It scored **51.19%** macro recall at five, versus **51.14%** for history. The paired difference was +0.05 points with a 95% interval of −2.64 to +2.14 points. Historical retrieval remains the default baseline. Among actual affected files, 5.9% were absent from the base candidate inventory, 9.2% were available but outside the shared candidate pool, and 33.7% were in the pool but below or absent from history's top five. These are per-query fractions averaged equally across repositories. The largest measured improvement opportunity is ranking the available pool. [Reproducible benchmark](../../fixtures/benchmark_hybrid_impact.py) · [Detailed results](../../.pilot/hybrid-impact-replay/report.json)

The next comparison should register fresh tasks before any implementation. Compare a history-only shortlist with a reranker over a wider pool, especially where the rankers disagree. For the paired planning test, freeze LLM decisions on the same task, alternatives and acceptance checks. Validate both alternatives and record the time from receiving the task to the chosen implementation passing the checks. Report the count of passed implementations, the coverage of recommendations, errors among those recommendations and paired time. This can reveal whether the reduced review effort pays for collecting the additional evidence.
