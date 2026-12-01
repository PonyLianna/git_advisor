# Timed benchmark of 100 paired reviews

The benchmark runs the same Qwen model twice per task with the same task, source excerpts, alternatives, response contract, and output limit. One call receives source excerpts. The other also receives the v1 graph projections, dependency paths, reuse evidence, and cycle checks. The order of the two calls alternates. Each arm starts a separate conversation.

## Cases and outcomes

The first group reuses the 16 previously prospective Flask, HTTPX, and pytest tasks. Those results are a retrospective replay. The second group has 84 newly generated Python fixtures, with 12 variations in each of seven families. The families cover direct and transitive call cycles, a forbidden import, keyword-only binding, preservation of string data, structural size, and viable ties. The fixtures have distinct pinned scopes. Cases within each family share their design.

The run freezes inputs and saves all 200 responses before creating the controlled implementation commits. Both implementations are executed on the same task checks. The grader checks the original architecture constraints against the observed graph and counts changed facts among options that pass. Repository tasks keep their independently recorded functional outcomes. [Earlier repository replay](llm-graph-evidence.md) · [Runner](../../fixtures/benchmark_review_100.py)

## Timing and answer quality

Review time starts with the task's frozen source excerpts and the resident base graph and catalog available. It covers building the assigned prompt, submitting it to local Ollama, reading the stream, and validating the answer. The graph arm rebuilds its per-task evidence from the resident base before sending each prompt. Preloading the bases and catalogs is timed separately. First content refers to the first non-whitespace part of the streamed answer, which can be a JSON delimiter. Drafting alternatives, applying patches, and executing validation suites are separate workflow stages.

Each model response chooses one alternative and predicts the actual acceptance outcome of both alternatives. The grader judges all 400 explicit outcome predictions against execution and the architectural checks, with separate counts for correct, incorrect, uncertain, and invalid predictions. It also checks citation IDs. A separate reading of 40 short explanations uses a fixed stratified sample of 20 pairs and judges whether the explanations are accurate and grounded in their cited evidence. Arm labels are masked in the review sheet. The cited evidence itself can reveal the arm.

## Results

The run used Qwen3 4B through local Ollama on an RTX 4070 Laptop GPU. Every response selected a plan and used valid citation IDs. The 200 reviews took 391.5 seconds in total inside the timed review window.

| Decision measure | Source excerpts | Source excerpts and graph evidence |
| --- | ---: | ---: |
| Selected a viable plan across all 100 tasks | 76 / 100 | 85 / 100 |
| Selected a smallest viable graph change | 65 / 100 | 74 / 100 |
| Selected a viable plan on the archived repositories | 15 / 16 | 16 / 16 |
| Selected a viable plan on the controlled fixtures | 61 / 84 | 69 / 84 |

Nine paired choices improved on the viability criterion. The graph arm recovered three direct-cycle cases, three transitive-cycle cases, two forbidden-import cases, and one archived Flask case with a bidirectional call constraint. The same 15 tasks failed in both arms. Twelve were keyword-only binding cases. The remaining three involved preserving hyphens during normalization. The sample contains 63 tasks where only one plan passed. The controlled cases repeat seven design patterns, so their aggregate is descriptive of this benchmark.

| Timing measure | Source excerpts | Source excerpts and graph evidence |
| --- | ---: | ---: |
| Median to validated answer | 1.37 s | 2.32 s |
| 95th percentile to validated answer | 2.87 s | 3.29 s |
| Median to first visible content | 0.16 s | 0.54 s |
| Median to validated answer on archived repository tasks | 2.26 s | 3.06 s |
| Mean input tokens | 386 | 993 |

The median paired increase in full response time was 0.84 seconds. Median per-review graph assembly took 0.47 ms overall and 10.7 ms on the archived repository tasks. Preloading the three archived base graphs and their reuse catalogs took 0.26 s for Flask, 0.29 s for HTTPX, and 0.73 s for pytest from existing Git objects. Preparing the shared base for all 84 controlled cases took 0.23 s.

| Answer-quality measure | Source excerpts | Source excerpts and graph evidence |
| --- | ---: | ---: |
| Correct predictions across 200 explicit plan-outcome claims | 131 | 162 |
| Incorrect predictions | 63 | 38 |
| Uncertain predictions | 6 | 0 |
| Predicted a pass on one of the 63 failing alternatives | 24 | 21 |
| Supported explanations in the 20-answer audit sample per arm | 12 | 13 |
| Unsupported explanations in that audit sample | 0 | 4 |
| Incorrect explanations in that audit sample | 8 | 3 |

A cited signature can still be misread. On the keyword-only fixture `case_04_12`, both arms recommended a positional call to `compute(*, value)` and cited the signature itself. A graph-based call-cycle warning supplied the missing distinction in several other fixtures. The explanation exceeded the requested 22 words in 23 source responses and 49 graph responses.

The report, frozen inputs, 200 raw responses, masked explanations, and judgments are under `.pilot/llm-review-100-v1`. The 16 repository tasks replay earlier changes with a response format that also asks for both acceptance predictions. Their results are a separate measurement from the earlier choice-only replay. [Earlier results](llm-graph-evidence.md)

## Reproduce

```powershell
python -B -u -m fixtures.benchmark_review_100 freeze --output .pilot/llm-review-100-replay
python -B -u -m fixtures.benchmark_review_100 run --output .pilot/llm-review-100-replay
python -B -u -m fixtures.benchmark_review_100 grade --output .pilot/llm-review-100-replay
```
