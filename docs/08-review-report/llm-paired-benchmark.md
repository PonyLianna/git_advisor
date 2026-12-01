# Paired LLM benchmark on code-change plans

The first paired run used the locally installed `qwen3-4b-custom:latest` model on nine tasks across Flask, HTTPX, and pytest. Six tasks replayed previously implemented pairs. Three tasks were prospective, with all nine model responses saved before either alternative was implemented. The fresh tasks covered a Flask config API, HTTPX query parameter removal, and pytest mark lookup. [Benchmark runner](../../fixtures/benchmark_llm_pairs.py) · [Fresh plans](../../fixtures/paired-llm-fresh-plans.json) · [Acceptance checks](../../fixtures/paired_llm_fresh_acceptance.py)

## Comparison

Each task used the same two alternatives, base revision, source excerpts, acceptance criteria, and output budget across the three arms. Candidate order alternated across tasks and was fixed within each pair. Each review used an independent local model call with no conversation history. The graph arm added declared projections, nearby cross-file paths, and reuse hints from the pinned graph. The history arm added same-repository residual estimates with support counts and an explicit unavailable status. The model digest, runtime version, options, rubric, prompts, and response format were frozen before each cohort. The JEPA arm requires a forecast for the same target on these pinned cases. [Evaluation design](llm-finalization-plan.md#12-measure-whether-the-system-improves-llm-decisions)

An accepted choice has a valid response with resolvable evidence IDs, passes the common functional checks, and meets the registered architectural constraint where applicable. Among accepted alternatives, the size score counts changed indexed nodes and typed edges. Tied sizes both count as smallest. Response and architecture failures remain in the denominator.

| Arm | Archived accepted | Archived smallest | Fresh accepted | Fresh smallest |
| --- | ---: | ---: | ---: | ---: |
| Source excerpts | 6 / 6 | 5 / 6 | **3 / 3** | **2 / 3** |
| Source + graph | 6 / 6 | 5 / 6 | 2 / 3 | 1 / 3 |
| Source + graph + history | 5 / 6 | 5 / 6 | 1 / 3 | 1 / 3 |

## Fresh outcomes

All six implementations passed their functional checks. The outcomes below list changed graph facts for each alternative.

| Task | Alternatives and observed sizes | Source | Graph | History |
| --- | --- | --- | --- | --- |
| Flask namespace keys | Existing-method wrapper **3**, separate key iterator **6** | Key iterator | Key iterator | Invalid citation, proposed key iterator |
| HTTPX bulk query removal | Bulk-only method **3**, shared single-key delegation **5** | Bulk only | Bulk only | Bulk only |
| pytest mark lookup | Reuse unpacker **3**, private helper **8** | Private helper | Reuse unpacker, failed cycle constraint | Reuse unpacker, failed cycle constraint |

For pytest, the base already had `get_unpacked_marks → get_mro_mark_groups`. The smaller implementation introduced the reverse call. Its direct-only flag prevented runtime recursion in the acceptance suite, yet the result violated the stated requirement to avoid a bidirectional call dependency. The graph-augmented reviews cited the proposed call and claimed it avoided a cycle. The compact graph packet exposed that declaration and nearby cross-file paths. A deterministic comparison of the projected call with the existing reverse edge would have identified the conflict before the review.

In two history-arm responses, the model cited the name of the forecast section instead of a specific evidence ID. The validator rejected both responses. One proposed the smaller archived HTTPX implementation. The other proposed the larger fresh Flask implementation. This affected the number of accepted reviews independently of the plan rankings. Across these cohorts, the evidence additions yielded no measured selection lift for this model and prompt. Results cover one small local model, fixed source excerpts, nine tasks and one call per arm and task.

The follow-up tested a deterministic cycle warning on the pytest failure and on three new pairs. [Paired cycle-check results](llm-call-cycle-paired-test.md)

A matched forecast benchmark tested graph evidence alone, graph with history, and graph with a temporal JEPA estimate across four fresh tasks. [Paired JEPA results](llm-jepa-paired-benchmark.md)

## Artifacts and reproduction

The saved registration, raw responses, and reports are under `.pilot/llm-paired-archive` and `.pilot/llm-paired-fresh`. The fresh validation logs and patches are under `.pilot/llm-paired-fresh-outcomes`. The local model digest was `ae507af6c2b94d19fb81ae68ed5ed2f7afd1a280cd44b07d1418272431762851` with Ollama `0.40.16`. The worst observed prompt plus response within either cohort was 2,602 tokens against a configured 8,192-token context.

Freeze and run a cohort in a new output directory. The archived run uses the two original residual test captures and their scored outcomes. For a prospective run, register new plans and acceptance checks with the residual fixture, collect all model responses, then commit and grade the alternatives. The paired LLM grader verifies that every fresh response predates the implementation commit.

```powershell
python -B -m fixtures.benchmark_llm_pairs freeze --cohort archive --output .pilot/llm-paired-archive-replay
python -B -m fixtures.benchmark_llm_pairs run --cohort archive --output .pilot/llm-paired-archive-replay
python -B -m fixtures.benchmark_llm_pairs grade --cohort archive --output .pilot/llm-paired-archive-replay
```
