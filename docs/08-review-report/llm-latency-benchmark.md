# End-to-end latency of paired LLM reviews

This benchmark replays the four pinned tasks from the paired JEPA experiment. It uses the same Qwen checkpoint, source excerpts, rubric, response limits, and candidate plans. Each request rebuilds the graph evidence and runs its assigned forecast online. The runner checks the rebuilt prompt byte for byte against the corresponding frozen prompt. [Original paired run](llm-jepa-paired-benchmark.md) · [Latency runner](../../fixtures/benchmark_llm_latency.py)

The resident workload keeps the indexed graph, reuse catalog, historical counts, JEPA checkpoint weights, and warmed Ollama model available. Each request reads the pinned source excerpts, projects the declared edits, derives reuse and dependency evidence, checks for call cycles, computes the assigned forecast, sends the model request, and validates the resulting response. Startup work is recorded separately. The JEPA arm uses the temporal checkpoint ensemble. The supervised control is outside the request path.

The timing starts before evidence assembly. First content is the first non-whitespace portion of the streamed JSON, which can be an opening brace. Completion is the time from the same start until the full response has been assembled and its evidence references checked. Training, repository acquisition, and report-file writing are outside the measured request. The three repetitions put each arm first, second, and third once per task. The model remains resident between calls, so the timings retain the local runtime's normal prompt-cache behavior.

## Measured results

All 36 responses passed citation and format validation. Each arm has 12 observations across the same four tasks.

| Evidence path | First content, median | Full review, median | Full review, mean |
| --- | ---: | ---: | ---: |
| Graph only | 266 ms | 3.274 s | 3.205 s |
| Graph and historical forecast | 235 ms | 3.109 s | 3.078 s |
| Graph and JEPA forecast | 258 ms | 3.203 s | 3.240 s |

JEPA averaged 162 ms longer than history and 35 ms longer than graph alone through full response validation. The paired JEPA-versus-history difference ranged from 750 ms faster to 1,220 ms slower. The median paired first-content difference was 24 ms slower with JEPA. These are observations from one model and machine over four repeated tasks.

An isolated forecast timing pass used `perf_counter` for 40 repetitions on each task. With the graph and weights resident, the history lookup averaged **0.3 ms** and JEPA inference averaged **5.1 ms** for both alternatives together. The streamed run used the coarser Windows monotonic clock. The high-resolution pass isolates forecast computation from response generation, which accounts for most of the total.

Loading PyTorch and the JEPA checkpoint took 2.78 s during measured setup and is outside the resident timings. Preparing each repository's indexed graph and callable catalog from pinned Git objects took 0.30–0.81 s. The model endpoint was already resident at warm-up, so the run does not estimate a cold Ollama load.

The raw streamed trials and the isolated forecast timings are in `latency-streaming.json` and `forecast-latency-high-resolution.json` under `.pilot/llm-jepa-fresh`. The runner now uses the high-resolution timer for streamed trials as well.

```powershell
python -B -u -m fixtures.benchmark_llm_latency --output .pilot/llm-jepa-fresh/latency-replay.json --repeats 3
```
