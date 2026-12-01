# Run the v1 review workflow

JEPA Git indexes a repository at a pinned revision, shows typed dependencies and reuse evidence, and records a cited model review alongside a human choice and the validated change. The local walkthrough uses graph evidence. Historical forecasts can be included with the `graph-and-forecast` profile. JEPA model evaluation remains available through the research commands. [Evaluation results](../07-jepa-predictor/signed-module-impact.md)

## Install from a clean source copy

Use Python 3.10 or later and Git. Run these commands from the project folder. The core CLI and Python analysis work with the standard library. The embeddings extra enables the 3D spaces and forecasting. The native extra enables the C and C++ adapters. For TypeScript, install the locked Node dependency with `npm ci` and run the CLI from that folder. A locally installed Ollama model enables the model steps.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install .
# Install features needed for the selected examples.
& $python -m pip install '.[embeddings,native]'
npm ci --ignore-scripts
ollama list
```

On macOS or Linux, use `.venv/bin/python` and your shell's variable syntax. A built wheel installs the same `jepa-git` command and the web assets. [Graph coverage by language](../03-architecture-graph/README.md)

## Review one Python change

Generate the pinned example and substitute an installed model name. Drafting produces an editable planner request. The supplied `plans.json` has two fixed alternatives for the walkthrough. To review the model's draft, pass `draft.json` to the export command and choose an ID from that draft.

```powershell
$model = 'qwen3-4b-custom:latest'
& $python -m fixtures.release_demo demo
$base = git -C demo/repository rev-parse HEAD
& $python -m jepa_git --db demo/graph.sqlite index demo/repository --start $base --ref $base
& $python -m jepa_git --db demo/graph.sqlite llm-review draft demo/task.json --ollama-model $model --output demo/draft.json
& $python -m jepa_git --db demo/graph.sqlite llm-review export --request demo/plans.json --profile graph --output demo/context.json
& $python -m jepa_git --db demo/graph.sqlite llm-review run --ollama-model $model --output demo/review.json demo/context.json
```

The model receives pinned graph evidence and, during drafting for a local source, bounded excerpts from the selected files. `review.json` records the model, token counts when supplied by the runtime, the recommendation or deferral, and the verified evidence references. Inspect the cited paths and choose an alternative. The developer-authored `checks.json` names the acceptance checks from the task and supplies the argument lists to run for the committed outcome.

```powershell
& $python -m jepa_git --db demo/graph.sqlite llm-review record demo/context.json demo/review.json --checks demo/checks.json --choice local --rationale 'Keep the new entry point in the API and reuse the storage helper.' --output demo/choice.json
```

Use `--defer` in place of `--choice` to record a deferral. If you use an external assistant, export the same context and import its response with `llm-review validate`. [Review response format](llm-review.md)

## Validate and score the implementation

Implement the selected plan in a worktree at the pinned base. In the fixed demo, append the following function to `demo/repository/api.py` using a text editor. The base already imports `load`.

```python
def reload():
    return load()
```

Commit the edit after recording the choice. The outcome must be a direct first-parent successor, and the commit timestamp must be later than the choice timestamp. Run the checks in a clean checkout at that commit. The CLI runs the commands from your frozen acceptance suite in that checkout and records their exit statuses and bounded logs. A configured cycle constraint also contributes to the acceptance result. Inspect `accepted` in the report for the result of the checks.

```powershell
git -C demo/repository add api.py
git -C demo/repository commit -m 'Expose reload through the API'
$outcome = git -C demo/repository rev-parse HEAD
& $python -m jepa_git --db demo/graph.sqlite index demo/repository --start $base --ref $outcome
& $python -m jepa_git --db demo/graph.sqlite llm-review outcome demo/choice.json --revision $outcome --checkout demo/repository --output demo/outcome.json
& $python -m jepa_git llm-review replay demo/outcome.json
& $python -m jepa_git --db demo/graph.sqlite llm-review replay demo/outcome.json --check-index
```

`choice.json` and `outcome.json` carry the hashed planning packet, context, citations, and human decision. Share the receipt checksum separately when the recipient needs to verify the original artifact's identity. Offline replay verifies the contents and the citation references from the embedded packet. Replay with `--check-index` also recomputes the graph score using the pinned indexed snapshots. Outcome reports include declaration fulfillment, observed and unexpected edit paths, new call cycles, and any saved size forecast. Functional results come from the recorded check commands. [Planning packet and graph evidence](plan-comparison.md)

## Inspect the FastAPI and native examples

The FastAPI fixture connects a TypeScript client through a route and service to a Python persistence layer. The native fixture contains a C function that calls an inline helper from an indexed header and a C++ method calling another method. Both examples generate their own pinned local Git histories.

```powershell
& $python -m fixtures.release_demo demo-fastapi --example fastapi
& $python -m jepa_git --db demo-fastapi/graph.sqlite index demo-fastapi/repository
& $python -m jepa_git --db demo-fastapi/graph.sqlite view

& $python -m fixtures.release_demo demo-native --example native
& $python -m jepa_git --db demo-native/graph.sqlite index demo-native/repository
& $python -m jepa_git --db demo-native/graph.sqlite inventory
& $python -m jepa_git --db demo-native/graph.sqlite graph HEAD --scope src/driver.c --hops 1
```

The full Git file tree and history are available for all repositories. Semantic coverage depends on the adapters and indexed scopes. Statically unresolved calls and runtime dispatch can affect the graph, so cite the pinned source when an architectural concern determines the choice. [Cross-language coverage](../03-architecture-graph/README.md)

Reindex before opening a new review with the updated Python extractor. Keep the original index for graph verification of artifacts frozen with an earlier extractor.
