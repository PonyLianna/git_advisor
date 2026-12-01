# Run a cited LLM review

The `llm-review` command turns a saved planning packet into a compact JSON context. It includes the pinned base SHA, the alternatives, indexed dependency paths and callers, reuse candidates, and declared graph projections. The default context also includes historical forecast estimates. The `graph` profile omits forecasts for comparison. The context contains the instructions and response contract for the model. [Planning request fields](plan-comparison.md)

## Export and review a packet

Use an existing packet ID from **Compare plans**, or supply a planning request with `--request plans.json` in place of `--packet-id`. A new request saves its evidence in the same sibling planning log used by the viewer.

```powershell
python -m jepa_git --db example.sqlite llm-review export --packet-id <packet-id> --output context.json
python -m jepa_git --db example.sqlite llm-review validate context.json response.json --output review.json
```

Give `context.json` to the model and save its JSON response as `response.json`. Validation reloads the trusted planning packet and checks that the context matches it, the response names the same revision and IDs, and citations belong to the correct alternative and evidence type. `review.json` includes the cited records for inspection. A developer can record a decision separately in the viewer. The validation result covers reference integrity. Reviewers assess whether the prose accurately interprets those references and whether the proposed checks pass.

## Set the dependency-path budget

Export up to five dependency paths per alternative by default. Use `--impact-budget` with an integer from 0 to 5 to control the size of that part of the context. A budget of zero omits all dependency paths. The context also carries the declarations, reuse evidence, projected cycles, and forecasts supplied by the selected profile. Use the corresponding export when validating a response, since the context ID binds the budget and the available citations.

```powershell
python -m jepa_git --db example.sqlite llm-review export --packet-id <packet-id> --impact-budget 2 --output context-two-paths.json
```

On the archived FastAPI comparison, a two-path budget reduced the compact context from 11,281 to 8,672 bytes. It omitted the route-helper alternative's fourth path, to `backend/app/crud.py`, which the archived review cited. The module impact study quantifies the coverage tradeoff across repositories. [Review budget benchmark](../07-jepa-predictor/undeclared-module-impact.md#review-budget)

## Use a local model adapter

An adapter is a command that accepts the context JSON on standard input and writes a single response JSON object on standard output. Configure the model and any provider settings in the adapter, then pass the command after `--`. The runner verifies the saved packet before calling the adapter, checks its response, and records elapsed time.

```powershell
python -m jepa_git --db example.sqlite llm-review run --output review.json context.json -- python model_adapter.py
```

## Interactive smoke runs

Codex reviewed two frozen evidence packets using the export and validation path. The PythonQEPest example proposes sharing float parsing within the TXT provider. Both historical forecasts returned the same estimate, while the direct graph projections were two facts for the local helper and five for the new module. The reuse scan flagged `get_values_from_line` for inspection. Its pinned implementation skips the first token, so using it directly would change the intended parsing behavior. The FastAPI example replayed the existing route-versus-CRUD comparison and pointed to the shared `get_user_by_email` lookup and existing login dependency. Both reviews resolved seven evidence IDs. The generated contexts, responses and reports are under `.pilot/llm-review-smoke`.

The handoff checks were followed by a paired comparison using independent calls to the same local LLM, fixed alternatives, and common acceptance criteria. [Paired benchmark results](llm-paired-benchmark.md)
