# Simulate and optimize embedding scenarios

Open **Compare implementation plans**, add exact node or edge operations under **Declared graph changes**, and compare the alternatives. In **Optimize in embedding space**, select an optional earlier target commit and choose weights. **Simulate and rank changes** shows the projected positions, the cost of each eligible alternative, and the reasons a projection was excluded. **Save embedding JSON** exports the base and target vectors, all eligible scenario vectors, the shared projection, exact graph changes, and historical evidence.

Each scenario starts from the same pinned Git graph. The simulator applies accepted additions and removals to its own graph copy, including inferred containment where the projector can resolve it. The 256-dimensional typed-motif encoder embeds the resulting state. PCA for the display fits up to 64 snapshots through the selected base. The exact delta preserves named nodes and edges even when two candidate vectors coincide. Each report carries the base graph checksum and reference SHAs so the exported vectors and projections can be audited against their inputs.

## Objective

The optimizer chooses the lowest weighted cost among the supplied eligible scenarios. The default objective uses the current embedding as the target and adds the full-vector Euclidean distance, the number of changed graph facts, and twice the number of new cross-file dependencies. All weights are configurable. Set only the distance weight to prioritize an earlier reference state or a target vector supplied over the CLI. The three-dimensional projection displays positions. The objective scores the full embedding and the actual named graph changes.

Unresolved operations and newly introduced indexed call cycles make a scenario ineligible. The historical estimate describes additional indexed graph facts when at least three earlier single-parent changes match the signed footprint and file budget. The report also shows how prior changes in the same scope varied in size at that budget. That observed range is reference evidence. Set the additional-facts weight above zero to rank by the residual estimate. If any eligible plan lacks matching history, the optimizer defers the ranking under that objective.

## Review the score leader

The viewer and JSON expose the score order and a separate `recommendation`. A preferred projection requires at least two scored scenarios, a unique leader, and a positive score gap to every other scenario throughout the independent ±25% ranges around the active weights. The report gives the ordinary gap and the smallest gap over those ranges. The 25% range is a sensitivity setting used for this check. Functional validity and forecast risk are assessed separately.

Each projected plan lists planned or anchor paths without an indexed file node, available extractor diagnostics on those paths, and known direct dependencies that cross the configured scope. Boundary evidence carries the relation, direction and source location. The viewer shows up to twelve links and the total count. The comparison requests review when it finds any of these coverage issues. An expanded index or scope can bring the missing endpoint into the comparison. This check sees only what the index recorded, including its diagnostics.

## Run the FastAPI example

```powershell
python -m jepa_git --db .pilot/planning-stage-2/fastapi.sqlite optimize-embedding fixtures/embedding-optimization-request.json --output .pilot/fastapi-embedding-study.json
```

The example compares an added route helper, a CRUD helper, and a new service module, with a reverse call included to demonstrate cycle detection. With default weights, the route helper ranks first. The route and CRUD variants have the same motif vector and seven changed facts each. The route variant adds one cross-file dependency and the CRUD variant adds two. The new service introduces a module, file and function into its hypothetical graph, and moves to a different position. The reverse call closes an existing call path and is excluded.

The CLI also accepts an object with `request` set to the normal planning request and `objective` with optional `weights`, `target_sha`, or `target_vector`. A target vector uses the same typed-motif encoder and forecast scope as the candidate vectors. Weight keys are `embedding_distance`, `changed_facts`, `cross_file_additions`, and `residual_median`. The output path must be new.

The viewer serves the same optimizer at `POST /api/planning/optimize-embedding`. Supply a saved planning `packet_id` and optional `objective`. The result covers a projected implementation conditional on its graph declarations. Use the task's tests and a fresh graph extraction to validate a real patch and any additional observed changes.

[Optimizer evaluation, error rates, and runtime](optimizer-evaluation.md)
