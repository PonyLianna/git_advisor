# Read-only forecasts and paired candidate evaluation

## Forecast API

Start the service with an existing SQLite index. Use the base SHA returned by `GET /api/forecast/context` in every request. A stale base is rejected so plans are evaluated against the intended graph.

```powershell
python -m jepa_git --db example.sqlite view --forecast-only --port 8816
```

The server binds to loopback. In forecast-only mode it serves `GET /api/forecast/context` and `POST /api/forecast`. It reads the index in a read-only transaction and exposes no repository jobs. The forecast response is the same capture record used by `prospective-capture`, including movement probability, group shares, size intervals, and references to earlier commits. Save the response bytes and their lowercase SHA-256 checksum before implementation. The POST requires JSON and the local `Origin` shown in the example.

```json
{
  "request": {
    "case_id": "candidate-a",
    "base_sha": "<full SHA from the context endpoint>",
    "kind": "plan",
    "source": "plans/task-17-a.md",
    "available_at": "2026-11-28T12:00:00Z",
    "intent": "Add a delimiter argument to the existing column counter.",
    "planned_paths": ["pythonQEPest/helpers/get_num_of_cols.py"]
  },
  "scope": ".",
  "depth": 3,
  "clusters": 5
}
```

```powershell
$forecastUrl = 'http://127.0.0.1:8816'
curl.exe --fail --silent --show-error "$forecastUrl/api/forecast/context"
curl.exe --fail --silent --show-error -H "Origin: $forecastUrl" -H 'Content-Type: application/json' --data-binary '@forecast-request.json' "$forecastUrl/api/forecast" -o candidate-a.json
```

## Register and score a paired experiment

1. Write independent candidate plans for the same task and get a forecast for each from the same base and map. Pin one validation suite by checksum. Register the forecasts and freeze the choices before implementing either candidate.
2. Start each implementation in its own worktree or sandbox at the base. Keep each outcome as a direct first-parent child of that base. Use the same checks and time budget for every alternative. Record failures as outcomes alongside successful candidates.
3. Create or extend a separate branch index for each outcome using the same start revision, path filters, and extractor. Run `prospective-score` individually for each successor. Compare the resulting score records with the frozen decision and validation records.

The registration manifest uses paths relative to the manifest file. An optional `agent_choices` object accepts `agent_without_forecast` and `agent_with_forecast` IDs. Collect those two choices in separate contexts with the same instructions, acceptance criteria, and budget, and give the forecast only to its assigned arm. Both choices must come from the preregistered alternatives.

```json
{
  "task_id": "task-17",
  "validation_suite_sha256": "<SHA-256 of the pinned validation suite>",
  "forecasts": [
    {"file": "candidate-a.json", "sha256": "<SHA-256 of the first forecast>"},
    {"file": "candidate-b.json", "sha256": "<SHA-256 of the second forecast>"}
  ]
}
```

```powershell
python -m jepa_git prospective-decide register.json --output decisions.json
python -m jepa_git --db candidate-a.sqlite prospective-score candidate-a-outcomes.json --output candidate-a-report.json
python -m jepa_git --db candidate-b.sqlite prospective-score candidate-b-outcomes.json --output candidate-b-report.json
python -m jepa_git prospective-compare paired-outcomes.json --output comparison.json
```

`paired-outcomes.json` contains `decision` as a `{ "file", "sha256" }` reference and `outcomes` as an array. Each outcome contains a `report` reference of the same shape and a `validation` object with `revision`, `suite_sha256`, `passed`, `elapsed_seconds`, and `completed_at` in ISO 8601 format with a timezone. The comparison checks the registered checksum, the reported commit and base, the common validation suite, and the order of decision, commit, and validation. It consumes validation results from the local experiment runner. Patch application and test execution stay in the isolated environment selected for the experiment.

The path-count control chooses the alternative with the fewest declared paths. Plans with undeclared paths come after plans that declare paths. The other policies choose the lowest predicted absolute edit size from text retrieval, structural ridge, or the calibrated hurdle when the model supplied estimates for every alternative. Ties use the path-count ordering and then the candidate ID. A candidate must pass validation to count as accepted. For an accepted choice, regret is its observed changed-fact count minus the lowest count among accepted alternatives. This tests edit scope under common functional checks. Broader implementation quality requires additional objectives and validation.

## Controlled pythonQEPest pilot

The pilot pinned base `f4a887dcd522889e2e146202285b8983254267c7`. It used three tasks with two alternatives each, six HTTP forecasts, and six separate worktrees. Task briefs and the acceptance suite were saved before the forecasts. All six alternatives passed their task-specific checks. For each pair, the smaller implementation changed zero indexed graph facts and the larger one changed three. The shared checks verified behavior in both implementations. The graph count primarily distinguished the additional helper declaration and links.

| Policy | Accepted choices | Chose the smaller graph edit | Mean regret, facts |
| --- | ---: | ---: | ---: |
| Declared path count | 3 / 3 | 1 / 3 | 2.0 |
| Text retrieval | 3 / 3 | 2 / 3 | 1.0 |
| Structural ridge | 3 / 3 | 1 / 3 | 2.0 |
| Calibrated hurdle | 3 / 3 | 1 / 3 | 2.0 |

Text retrieval changed one choice relative to path count and avoided three graph edits. The other policies made the same choices as path count. The common validation commands took roughly 0.05 seconds per alternative on this run. These are controlled decision-rule results on three related tasks. An agent effectiveness estimate requires independent tasks and paired selections by the same agent in both arms.
