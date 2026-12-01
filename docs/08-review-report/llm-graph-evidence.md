# Paired replay of graph evidence in LLM reviews

This replay isolates the effect of adding graph evidence to a source-grounded review. It uses 16 distinct tasks across Flask, HTTPX, and pytest from four earlier prospective cohorts. Those cohorts froze the tasks and alternatives before implementation. The two arms in this replay ran after the implementations existed. [Original paired benchmark](llm-paired-benchmark.md) · [Cycle checks](llm-call-cycle-paired-test.md) · [Forecast comparison](llm-jepa-paired-benchmark.md) · [Forecast disagreements](llm-jepa-disagreement-benchmark.md)

## Comparison

- Both arms receive the same frozen task, source excerpts, acceptance criteria, and two candidate plans in the original order. The graph arm also receives declared graph projections, dependency paths, reuse candidates, and deterministic projected call-cycle checks from the v1 extractor.
- Both arms use the same local Qwen checkpoint, runtime profile, rubric, seed, output limit, and response format. The citation vocabulary is restricted to evidence present in each prompt. Each call starts a separate conversation. Arm execution order alternates across tasks. The scored run used the 4,096-token GPU profile with a smaller batch size. Early runs under different hardware settings were excluded.
- The freeze and review stages use the registered briefs and pinned base graphs. The grader reads the recorded functional outcomes and recomputes graph size and the original architecture constraints on the pinned implementation commits. The replay preserves the original outcome reports.
- The primary metric counts choices whose citations validate and whose selected implementation passes both the registered functional checks and architecture constraints. The secondary metric counts choices with the fewest changed graph facts among those that pass. Each eligible candidate tied for smallest counts. Invalid replies and deferrals remain in the denominator.

## Results

All 32 answers cited valid evidence and selected a plan. The selected implementation passed on all 16 tasks in both arms, including the three tasks with only one viable alternative. Four tasks had tied graph sizes among viable alternatives.

| Metric | Source excerpts | Source excerpts and graph evidence |
| --- | ---: | ---: |
| Chose an implementation that met the registered checks | 16 / 16 | 16 / 16 |
| Chose a smallest viable graph change | 10 / 16 | 12 / 16 |
| Mean extra graph facts versus a smallest viable alternative | 0.81 | 0.50 |
| Mean input tokens | 729 | 1,550 |

All four changes in choice occurred on Flask tasks. Graph evidence moved the model toward the smaller change in three cases and toward the larger change in one. Both arms chose the same plan on every HTTPX and pytest task. The two arms always selected a viable plan, so the measured difference concerns the secondary graph-size criterion.

The replay estimates the effect of this graph bundle with one Qwen model and fixed source excerpts. Fresh tasks and other models would test whether the result transfers. The frozen registration, all 32 raw responses, and the per-task scores are under `.pilot/llm-graph-evidence-v1-gpu`. [Frozen replay runner](../../fixtures/verify_llm_graph_evidence.py)

## Reproduce

```powershell
python -B -u -m fixtures.verify_llm_graph_evidence freeze --gpu --output .pilot/llm-graph-evidence-replay
python -B -u -m fixtures.verify_llm_graph_evidence run --output .pilot/llm-graph-evidence-replay
python -B -u -m fixtures.verify_llm_graph_evidence grade --output .pilot/llm-graph-evidence-replay
```
