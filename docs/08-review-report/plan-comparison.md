# Compare alternatives before editing

**Compare plans** combines the reuse planner, file dependency paths, and the existing prospective forecast on a single indexed base. Supply the task and shared acceptance checks, then enter each alternative's intent, anchor file, and declared edit paths. An optional reuse contract describes the helper behavior and the proposed call. The graph inspection prioritizes caller-side paths, dependency-side paths, or the shortest paths in both directions.

The evidence packet keeps each plan's declarations, the resolved source paths, and the model output. Related files are ranked by graph reachability from the anchor, with witnesses up to three hops. They identify places to review. The history forecast estimates edit size and distribution from the plan description and the history available through the selected commit. Both alternatives use the same group map and fitted history. An index with no earlier graph movement can still show graph and reuse evidence. Behavior checks are attached only where a configured reuse report verifies the exact base and invocation. [Dependency path evidence](../../jepa_git/dependency_paths.py) · [Forecast calculation](../../jepa_git/prospective.py)

## Use the viewer or local API

The **Copy evidence** button exports what the viewer showed, including any recorded choice. Use **Save JSON** to save a portable copy or bookmark `/planning?packet=…` to reopen it from the viewer's local log. The log is a sibling SQLite file named `<index-name>.planning.sqlite`. Each saved decision records the alternative or a deferral, the author's label, the rationale, the checks to run, and the base SHA. The viewer saves one decision per packet. Compare again to keep a revised decision and its new evidence alongside the earlier record.

The same workflow is available over the viewer's loopback API. JSON POSTs take the viewer URL as `Origin`. The evaluation uses the indexed Git snapshots. The API writes its packet and decision log independently of the repository and its graph index.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/index` | Find the indexed base SHA. |
| `POST /api/planning/compare` | Compare two to four alternatives and save the packet. |
| `GET /api/planning/packet?id=<packet_id>` | Reload the preserved packet and decision. |
| `POST /api/planning/decision` | Record `packet_id`, `choice`, `rationale`, `next_checks`, and an optional `author`. Use JSON `null` as the choice to defer. |

Send `base_sha`, a `task` with `id`, `intent`, and `acceptance_checks`, and an `alternatives` array. Each alternative supplies `id`, `intent`, `anchor`, `planned_paths`, and `focus` (`dependent`, `dependency`, or `both`). Optional `reuse` takes `intent`, `positional`, `keywords`, and `return_shape`. Optional `declarations` records exact graph operations and asks the viewer to project direct changes and estimate any additional effects. Optional `scope` applies to all forecasts. With an available forecast, merge `packet.forecast.common` with an alternative's `forecast` object to recover its standalone prospective forecast for later scoring. [Declared structural changes](declared-forecast-replay.md) · [Paired evaluation](paired-forecasts.md)

If a projected `CALLS` addition closes a cycle, the alternative includes `projected_call_cycles`. Each witness lists the declared call and the return path through projected calls, with source locations for existing edges. [Call-cycle paired test](llm-call-cycle-paired-test.md)

The **Optimize in embedding space** panel projects declared alternatives into one shared 3D view, ranks them against a chosen embedding target and structural costs, and exports the simulated graph deltas and forecasts. [Embedding optimization](../05-embeddings/embedding-optimization.md)

```powershell
$viewerUrl = 'http://127.0.0.1:8838'
curl.exe --fail --silent --show-error -H "Origin: $viewerUrl" -H 'Content-Type: application/json' --data-binary '@request.json' "$viewerUrl/api/planning/compare"
```

## FastAPI example

The demo pins `af086764b3615706f278f79273e86df682338108` and compares where to share the duplicate email check. Both plans surface `get_user_by_email` in `backend/app/crud.py`, which has 13 indexed callers. The route-only plan keeps the CRUD contract stable and declares one edited file. Its review checks cover duplicate signup, profile email changes, and authentication behavior. The Stage 3 replay implemented and tested both alternatives from the saved comparison. [Paired implementation results](fastapi-planning-stage-3.md)
