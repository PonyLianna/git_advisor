# Paired LLM benchmark with a matched JEPA forecast

The benchmark tested whether a temporal JEPA forecast helps the same local Qwen model choose between alternative implementations. Four new tasks across Flask, HTTPX, and pytest had two plans each. We froze the forecasts and all 12 LLM responses before implementing the eight alternatives. All eight passed their shared acceptance checks and fulfilled their declared graph edits. [Fresh plans](../../fixtures/paired-llm-jepa-plans.json) · [Acceptance checks](../../fixtures/paired_llm_jepa_acceptance.py) · [Benchmark runner](../../fixtures/benchmark_llm_pairs.py)

## Matched target

Every forecast estimated the number of actual changed graph facts beyond the fulfilled declarations. A fact is an added or removed indexed node or typed edge. The history baseline took a same-repository median from compatible signed graph edits within the candidate's file budget. The JEPA model saw the pinned graph around the proposed edit files, the signed declaration counts, and the planned file count. Both methods used the same 540 sealed source transitions before 1 January 2024 UTC. [Original history benchmark](residual-transfer-benchmark.md) · [Model trainer](../../fixtures/residual_jepa.py)

The neural training cases use the historically changed files as a proxy for planned files and use partial declarations drawn from compatible signed edit patterns. This yielded 448 training examples from 129 distinct transitions. Three seeds fit per repository. The matched supervised control uses the same input, readout, masking, and count loss. The temporal variant also predicts the movement of an EMA teacher's graph embedding from the parent state to the successor state. Both models report the median of the three seed predictions. Effective latent rank was about two across families.

## Forecast accuracy

| Forecaster | Fresh forecasts available | Fresh MAE, graph facts | Archived MAE, graph facts |
| --- | ---: | ---: | ---: |
| Declared changes only | 8/8 | **1.125** | 2.542 |
| Same-repository history | 7/8 | 2.250 | **1.917** |
| Matched supervised model | 8/8 | 1.339 | 2.131 |
| Temporal JEPA | 8/8 | 1.311 | 2.108 |

The table applies a zero-residual fallback to unavailable forecasts. The retrospective check reused the frozen models on 24 earlier, validated implementations. Both neural models answered 23 of those 24. On the seven fresh implementations all models answered, history, supervised, and JEPA MAE were 2.429, 1.394, and 1.360. JEPA's fresh gain over the supervised control was 0.028 facts on all eight cases. Declared changes alone were closest overall on the small fresh batch. Same-repository history led the retrospective batch.

## Did the forecast improve the LLM's choice?

The graph-only arm and both forecast arms received identical source, candidate plans, reuse evidence, and projected call checks. History and JEPA used the same forecast field names. Each arm used independent Qwen calls with the same rubric, model digest, and response budget. The output schema limited citations to the IDs present in the assigned packet.

| Evidence shown | Accepted choices | Smallest passing graph edit | Mean extra graph facts |
| --- | ---: | ---: | ---: |
| Graph and cycle checks | 4/4 | 3/4 | 0.75 |
| Graph, cycle checks, and history | 4/4 | 3/4 | 0.75 |
| Graph, cycle checks, and JEPA | 4/4 | 3/4 | 0.75 |

Two pairs tied on observed size. JEPA changed the model's selection only on the tied pytest pair. For Flask template compilation, JEPA predicted a smaller local helper while history tied the plans. The implementations both changed four facts, and every arm chose the local helper. For Flask blueprint ancestry, history lacked a supported forecast for the generator. JEPA forecast the in-place loop as smaller. All arms still picked the generator, which added three graph facts relative to the equally functional loop. The JEPA-assisted response treated the larger projected graph change as evidence of robustness. The tests confirmed both implementations handled the deeper input.

The fresh results show a lower numerical error than history for this JEPA variant and the same plan quality from the LLM. The matched supervised result suggests the specific gain from temporal training was small on this sample. The retrospective replay checks forecast accuracy separately from the fresh plan experiment.

## Inspect the run

The model metadata and checkpoint are under `.pilot/llm-jepa-model`. The frozen cases, raw model responses, scores, and retrospective records are under `.pilot/llm-jepa-fresh`. The fresh acceptance logs and patches are under `.pilot/llm-jepa-fresh-outcomes`. The LLM registration SHA-256 is `73b803f9b4d1d0e51d62dd47039bb58de463af1e07e2dda8a022764ed0bac64a`.

The prospective sequence is model training, candidate registration, LLM input freeze, independent model calls, worktree implementation, functional scoring, and paired scoring. Use the same cutoff, artifact hashes, and checks when replaying a cohort. Fresh evidence requires new tasks and pre-implementation model choices.

The latency replay measured online graph and forecast preparation, streamed first content, and full response validation. [End-to-end latency results](llm-latency-benchmark.md)

A six-task prospective follow-up included four cases with strict ranking reversals between the predictors and scored those separately. [Forecast-disagreement results](llm-jepa-disagreement-benchmark.md)
