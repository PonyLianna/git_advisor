# Paired test of projected call-cycle warnings

The planner now checks whether an accepted call addition closes a cycle in the projected graph. It follows the shortest indexed return path, applies declared removals, and can follow other calls declared in the same plan. Each warning includes the proposed edges and the file and line of existing calls. The planning viewer displays the chain, and LLM packets let the reviewer cite it. A finding describes a static dependency and leaves the task's architecture policy to the reviewer. [Planner integration](plan-comparison.md) · [LLM review CLI](llm-review.md)

## Benchmark

We replayed the previous pytest failure and tested three fresh tasks on the same local Qwen model. Both arms received identical source excerpts, candidates, graph evidence, and acceptance criteria. The second arm also received the deterministic call-cycle results. Each response came from an independent model call. All six fresh responses were saved before any candidate implementation commit. [Previous paired benchmark](llm-paired-benchmark.md) · [Fresh plans](../../fixtures/paired-llm-cycle-plans.json) · [Shared acceptance checks](../../fixtures/paired_llm_cycle_acceptance.py)

| Cohort | Graph alone | Graph + cycle check |
| --- | ---: | ---: |
| Previous pytest failure replay | 0 / 1 accepted | **1 / 1 accepted** |
| Three fresh tasks | **3 / 3 accepted** | **3 / 3 accepted** |

All six fresh implementations passed the functional suite. The architecture requirement disallowed bidirectional calls for the two tasks with an existing one-way dependency. The check flagged both alternatives that violated it and left the other four unflagged. The pytest location-formatting pair served as an acyclic control.

| Fresh task | Alternatives and observed graph fact counts | Choice in both arms |
| --- | --- | --- |
| Flask environment config mode | Delegate to `from_envvar` **1**, shared environment resolver **4** | Shared environment resolver |
| HTTPX URL copy with query removal | Delegate to `copy_remove_param` **1**, query construction helper **4** | Query construction helper |
| pytest basename-only location | Basename formatter **3**, shared path formatter **3** | Shared path formatter |

In the earlier pytest replay, the graph-only arm chose the prohibited reverse call. The cycle witness showed the existing call at `src/_pytest/mark/structures.py:490` and the proposed call closing the loop. The model switched to the private helper when it received that witness. On the fresh tasks, the two arms made identical choices.

## Inspect and reproduce

The frozen registrations, responses and reports are in `.pilot/llm-cycle-replay` and `.pilot/llm-cycle-fresh`. The fresh acceptance logs and patches are in `.pilot/llm-cycle-fresh-outcomes`. The replay directory also contains `planner-context.json`, exported through the standard CLI to verify that the production planner and LLM context include the evidence ID `reuse-unpacker:call-cycle-1`.

```powershell
python -B -m fixtures.benchmark_llm_pairs freeze --cohort cycle-replay --output .pilot/llm-cycle-reproduction
python -B -m fixtures.benchmark_llm_pairs run --cohort cycle-replay --output .pilot/llm-cycle-reproduction
python -B -m fixtures.benchmark_llm_pairs grade --cohort cycle-replay --output .pilot/llm-cycle-reproduction
```
