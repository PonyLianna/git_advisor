# Paired code-generation benchmark

This benchmark measures whether the repository graph helps the same local model write better code. Each of 100 tasks receives two independent responses from `qwen3-4b-custom:latest`. Both calls receive the same task, acceptance criteria, source blocks, response format, and generation limits. The graph arm receives additional static calls and imports extracted from the pinned base commit. Neither call receives candidate implementations, reference patches, hidden test code, historical forecasts, or JEPA output. The order of the two calls alternates. Each arm gets one attempt without tools, execution feedback, or retries.

## Cases

The benchmark includes 16 archived feature and refactoring tasks against real Flask, HTTPX, and pytest source. It also includes 84 controlled tasks, with 12 variants in each of seven families. These cover call cycles, import direction, keyword-only arguments, ordered collections, shared implementation, Unicode normalization, and fallback precedence. The variants within a family share the same shape. The repository tasks replay previously designed requirements, while all scored model patches in this study were generated for this run.

The output contract allows replacements of visible source blocks and additions of sibling functions or methods in those blocks. Task scope, editable locations, hidden checks, and prompts are stored with the registration. A development run initially selected only file anchors for whole-module blocks. The final registration corrects that selection to include symbols for controlled tasks. The 32 archived responses were carried forward after verifying byte-equivalent prompt data, model settings, and call order. Controlled development responses are excluded.

## Validation

The grader applies and compiles the patch in a detached checkout, runs hidden checks, and inspects the graph delta. Controlled checks cover actual input and output values, preservation of input objects, and execution of original shared helpers on the new code path where required. The API checks verify explicitly required keyword-only parameters and preservation of existing parameter kinds, defaults, and decorators on the archived editable definitions. The architecture checks cover the specific rules of each task. They include new indexed call cycles, forbidden imports, and shared-helper reuse. Runtime probes distinguish a helper that actually ran from a proposed call in a model response.

The archive also reruns the feature-specific checks from the previous benchmark. The Flask patches and references run 116 upstream tests from the config, JSON, helpers, and templating modules. The async-view test is deselected because the environment lacks Flask's async extra. HTTPX patches and references run 104 upstream query-parameter and URL tests, with the unrelated integration conftest disabled because its dependencies are unavailable. These regression subsets pass on the untouched base. The pytest archive uses feature-specific checks from the pinned source. Its upstream test runner requires a generated version module that is absent in the Git trees.

Acceptance requires an applicable patch, passing functional checks, passing architecture checks, and passing the upstream subset where available. The previously implemented reference for each archive case is the smallest accepted graph change from the prior study. References are rerun with this study's checks. Code churn and graph changes are measured among paired patches that both pass. The latency measurement covers the local model call and response validation with the evidence already assembled. Patching, test execution, repository indexing, and upstream checkout creation are outside that measurement.

## Results

| Measure | Source alone | Source and graph |
| --- | ---: | ---: |
| Applied and compiled | 91 / 100 | 95 / 100 |
| Passed feature and API checks | 25 / 100 | 26 / 100 |
| Passed all checks | **20 / 100** | **15 / 100** |
| Passed all checks on archived repository tasks | 4 / 16 | 1 / 16 |
| Passed all checks on controlled tasks | 16 / 84 | 14 / 84 |
| Median generation time | 2.46 s | 2.34 s |
| 95th-percentile generation time | 7.80 s | 8.82 s |

Both arms passed 12 tasks. Source alone passed eight additional tasks, and graph context passed three additional tasks. Both failed on 77 tasks. The median within-pair increase in generation time with graph context was 0.007 seconds. Median times on the archived tasks were 7.28 and 7.63 seconds. The 200 timed generations took 688.1 seconds in total. The 12 pairs where both patches passed had the same median size in both arms, at three changed lines, three changed graph facts, and one changed file.

The three gains from graph context came from valid calls to keyword-only helpers. That family went from 9 to 12 successes. The shared-implementation family went from 7 to 2 successes, and both arms failed all 12 variants in each of the other five controlled families. The shared-implementation base modules had zero indexed call or import facts, so their graph payload only described its scope. These repeated variants measure specific behaviors of this prompt and model setup. The 16 previously implemented reference patches all passed the same archive checks.

The original review benchmark and this code-generation benchmark measure different tasks. The earlier model selected a prepared implementation. Here it had to write an applicable patch and preserve behavior and interfaces. Static graph context produced five fewer all-check successes in this run. [Earlier review results](llm-review-100.md)

## Checks on model explanations

| Example | What the checks showed |
| --- | --- |
| Flask environment configuration, graph arm | The feature and upstream tests passed. The base graph already showed `from_envvar` calling `from_pyfile`. The generated patch added the reverse call. The note described the supported input mode and omitted the new bidirectional dependency. |
| HTTPX query keys, graph arm | The note described adding `keys_with_prefix`. The patch replaced `keys`, and ordinary iteration recursed. The source-only patch passed. |
| HTTPX query values, both arms | Both notes claimed a keyword-only `keep_tail` option. The source patch added a positional-or-keyword argument and mutated an aliased values list. The graph patch added a positional-or-keyword argument and made existing arguments positional-only. |
| Flask blueprint ancestors, source arm | The note claimed to preserve leaf-first order. The code returned individual components in root-first order. The 116 selected upstream tests passed, and the feature-specific test caught the error. |

One preliminary grading pass applied the last controlled case's keyword rule across the controlled cases. The rule lookup was corrected, all patches were regraded, and the case-level API checks and paired totals were independently revalidated against the final records.

## Reproduce

Run with the existing local Ollama model and the original archived fixture data under `.pilot`.

```powershell
python -B -u -m fixtures.benchmark_code_generation freeze --output .pilot/code-generation-replay
python -B -u -m fixtures.benchmark_code_generation run --output .pilot/code-generation-replay
python -B -u -m fixtures.benchmark_code_generation grade --output .pilot/code-generation-replay
```

The completed run is stored under `.pilot/code-generation-100`. It includes the frozen inputs, responses, generated Git patches, validation logs, and `report.json`.
