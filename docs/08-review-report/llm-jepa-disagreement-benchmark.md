# Paired JEPA benchmark on forecast disagreements

Six fresh tasks from Flask, HTTPX, and pytest each had two implementations. Candidate designs were screened for contrasting forecast patterns before implementation. The frozen registration contained four strict ranking reversals between history and JEPA, and two tied controls. All six pairs were retained. The same local Qwen model reviewed each task with graph evidence alone, graph plus history, and graph plus JEPA. All 18 reviews were saved before the first implementation commit. [Plans](../../fixtures/paired-llm-disagreement-plans.json) · [Shared acceptance checks](../../fixtures/paired_llm_disagreement_acceptance.py) · [Benchmark runner](../../fixtures/benchmark_llm_pairs.py)

Each arm received the same candidates, source excerpts, graph checks, and acceptance criteria. The shared architecture checks looked for added indexed cross-file import edges and new directed call cycles. Both predictors were the frozen models from the previous paired benchmark. The forecast target was additional graph edits beyond the fulfilled declarations. The comparison used predicted total edits to place each pair into its forecast stratum. Labels and patch outcomes were held back until all reviews were saved. [Matched predictor setup](llm-jepa-paired-benchmark.md)

## Source-verified decisions

All 12 implementations passed the functional checks. The source audit confirmed that all 12 also met the two architecture constraints. Graph size breaks ties between viable implementations. Both implementations count as smallest when actual sizes tie.

| LLM evidence | Smallest viable choice on strict disagreements | Mean extra facts on disagreements | Smallest viable choice on tied forecasts | Smallest viable choice overall |
| --- | ---: | ---: | ---: | ---: |
| Graph only | 2/4 | 1.00 | 1/2 | 3/6 |
| Graph + history | 1/4 | 1.75 | 1/2 | 2/6 |
| Graph + JEPA | **2/4** | **1.00** | 1/2 | **3/6** |

| Strict disagreement task | Observed changes after source audit | Graph-only choice | History-assisted choice | JEPA-assisted choice |
| --- | --- | --- | --- | --- |
| Flask `json.load` with raw text or bytes | Reuse **1**, extract helper **4** | Reuse | Extract helper | Reuse |
| Flask `json.dump` without a file | Reuse **1**, extract helper **4** | Extract helper | Extract helper | Extract helper |
| Flask streaming a compiled template | Reuse **1**, resolver helper **3** | Reuse | Reuse | Reuse |
| HTTPX retaining later query values | Reuse **2**, shared helper **3** | Shared helper | Shared helper | Shared helper |

JEPA improved one LLM decision over history. For raw JSON loading, history led Qwen to the extraction with three additional facts. Qwen with JEPA chose the smaller reuse plan, as it also did with graph evidence alone. Across all six tasks, the JEPA and graph-only arms made identical choices. The four strict reversals were intentionally enriched for differences, and three belong to Flask. These results show how the frozen model behaved on this challenge cohort.

## Forecast accuracy

| Forecaster | Strict disagreements, MAE across 8 alternatives | All 12 alternatives, MAE |
| --- | ---: | ---: |
| Declared changes only | **0.75** | **0.92** |
| Same-repository history | 3.75 | 3.08 |
| Matched supervised model | 1.27 | 1.15 |
| Temporal JEPA | 1.26 | 1.10 |

The forecast-only JEPA ranking favored the smaller implementation on all four opposing pairs. History favored the larger one on all four. The LLM with JEPA selected the smaller one only twice. The matched supervised and JEPA size errors were close. This separates the ranking signal in the forecasts from the LLM's use of that signal.

## Why the source audit changed the architecture scores

The original indexed score marked two Flask alternatives as cyclic. The extractor had resolved `_json.loads` and `_json.dumps` to the Flask facade in the same file. The committed source binds `_json` to the standard-library `json` module, so those proposed cycles lacked a real return call. The audit verified the aliases and call sites in Git and removed only those misresolved standard-library JSON edges from the baseline and scored outcomes. It left every forecast, response, candidate, and functional check intact. On the raw index, graph, history, and JEPA had 3/4, 2/4, and 3/4 accepted choices in the disagreement stratum. The source audit raised each to 4/4. [Source-audit runner](../../fixtures/audit_llm_disagreement.py)

The registration, model responses, raw report, and source-audited report are under `.pilot/llm-jepa-disagreement`. The validated patches and test logs are under `.pilot/llm-jepa-disagreement-outcomes`. The frozen registration SHA-256 is `6e03e4d49dcb167c8e44215f4208eb7ff43862ca498dc5d28888bdf50dbc169a`.
