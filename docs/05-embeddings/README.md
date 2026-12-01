# Step 5 · Embeddings and trajectories

The `typed-motifs-v1` encoder produces a deterministic 256-dimensional vector. It counts node types, directed edge types with their endpoint types, and typed two-hop dependency patterns. A fixed signed hash maps the counts into vector coordinates. This preserves information about typed topology within a fixed-size representation and allows collisions between patterns.

`embed SHA` emits the vector with its encoder version and scope. `trajectory` reports each vector, its displacement from the preceding indexed snapshot, the displacement norm, and structural change counts. The first entry has a null displacement because it establishes the boundary. `diff BEFORE AFTER` returns both the vector displacement and the underlying graph changes.

Pass `--structure` to retain [exact structural coordinates](structural-coordinates.md) alongside the motif values. The sparse history records which nodes or relationships moved and supports direction comparisons even when the motif delta is zero.

Keep the scope, dependency hop count, and encoder version fixed when comparing candidate changes. Full vectors summarize the project. Local vectors capture changes near a module, file, or stable node ID. A pure move can have a small or zero vector displacement when the typed relationships are preserved. Review the graph delta for the location change.

The formatting control tests invariance. The signup and pagination cases test sensitivity to two different structural edits. The next evaluation should measure similar-transition retrieval against path overlap and action labels on held-out history before using vector distance to rank feature plans.

## Commit timeline

Open **Embedding space** to see a repository's first-parent trajectory in **3D + time**. PC1, PC2, and PC3 share one basis fitted across the indexed states in the selected scope. Drag to rotate. The slider and playback follow Git ancestry. The charts use Git committer timestamps in UTC, so gaps reflect elapsed time. Commit clocks can disagree with ancestry. The 2D view uses the first two axes of the same basis.

**Commit step** is the Euclidean distance from the previous indexed commit in the full 256-dimensional space. The selected revision also reports its 3D step. A large difference between the two distances indicates movement along directions the plot omits. **Rolling variance** is the sum of the per-coordinate population variances over the latest eight commits, including the selected one. At the start it uses the available history and requires at least two states. It measures how spread out those recent embeddings are, so a large step can raise it for several commits until the older states leave the window. Each chart has its own vertical scale.

### Debug a spike

Select a spike in either chart and click **Open commit graph** to inspect its highlighted changes. Use the two SHAs from the selected step for the structural delta, keeping the viewer's scope:

```powershell
python -m jepa_git --db .pilot/viewer.sqlite diff BEFORE AFTER --scope .
git diff BEFORE AFTER -- path/to/module
```

The project's `diff` command compares the encoder's output and lists added, removed, and changed graph records. Git shows the corresponding source edits. To debug the display itself, inspect `/api/embedding-space` in the browser's Network tool. Compare `xyz`, `delta_norm`, `projected_delta_norm`, `rolling_variance`, and `timestamp` for the selected SHA. The CLI command `python -m jepa_git --db .pilot/viewer.sqlite embedding-space` emits the same observed metrics without the browser.

Use [`anomaly-replay`](anomaly-replay.md) to rank deviations and forecast errors, then measure a later fix or revert against the same pre-incident reference. The replay includes a verified FOnline rollback and the FastAPI SDK migration sensitivity test.

## Planned change forecasts

Open **Predict changes** in the graph toolbar. Choose a base commit and scope, select a change type, and describe the change. The amber arrow runs from the base to the predicted graph state in PC1–PC3. Drag to rotate, or use the camera buttons. A historical base can show its recorded first-parent successor in purple.

**Exact structural vectors** is the default. It forecasts signed changes to specific graph facts using in-scope Git history. The viewer measures full-vector error, 3D error, and how many observed changes involve facts that are new to the history. **Save LLM context** exports the planned change, earlier references, and expected graph facts. It excludes the successor to support pre-change review. [Algorithm, evaluation, and the pythonQEPest example](structure-forecast.md)

**Typed motifs** uses the trained 256-dimensional predictor and reports forecast and no-change RMSE in that representation. Use **Compare forecasts in 3D** from **Place a feature** to bring in a structured plan. Each candidate that resolves in the model scope and passes the rules gets its own forecast and inferred links. Train with the selected scope when an artifact is unavailable.

The PCA basis uses observed states through the selected base. **Save 3D data** exports the data needed to plot the result. Use `points[].xyz` and `points[].timestamp` for the observed trajectory, `prediction.base_xyz` as the arrow origin, and `prediction.candidates[].xyz` as forecast endpoints. Each candidate includes the signed full-dimensional `delta` and the projected `xyz_delta`. The optional `prediction.next_observed` contains the separately projected successor.

## Action-conditioned direction

Use `change-direction` to compare a planned Git footprint with earlier changes at a file, directory, or project scope. The footprint uses signed file additions and removals plus edit and move signals. It includes file roles, extensions, and the first subdirectory below the scope. Every historical event is normalized before weighting so a large import contributes one event. A transition's influence halves after 50 indexed commits. The signed cosine is reported alongside the support count and concrete precedents. Fewer than three usable examples yield an unavailable score.

```json
{
  "action": "feat",
  "changes": [
    {"status": "M", "path": "drivers/leds/led-triggers.c"},
    {"status": "M", "path": "include/linux/leds.h"}
  ]
}
```

```powershell
python -m jepa_git --db .pilot/linux-leds.sqlite change-direction plan.json --revision 43b83e7 --scope drivers/leds
python -m jepa_git --db .pilot/linux-leds.sqlite graph-direction 8e04e53 --scope drivers/leds
python -m jepa_git --db .pilot/linux-leds.sqlite benchmark-direction --scope drivers/leds --architecture
```

The first command works for any tracked language using path metadata. The second uses the observed before/after graph embedding. The third evaluates graph directions. Omit `--architecture` to evaluate Git footprints. **Place a feature** also shows the signed direction of each candidate's declared graph delta against earlier changes of the requested action in the shared candidate neighborhood. The historic placement ranking stays independent of this experimental signal.

The benchmark uses an initial half for history, the next quarter to calibrate thresholds by action, and the final quarter for evaluation. During replay each event uses only earlier observations for its direction. Conventional tags have priority over simple subject verbs. A kernel subject such as `leds: trigger: Add ...` provides a feature label inferred from the verb. This is weaker evidence than a pre-change plan. Revert evidence uses explicit Git revert references or a unique matching revert subject in older indexes. The lower-quartile threshold is available only with enough scored calibration events for the action, and its ability to flag real mistakes requires labeled outcomes.

### Verification on real repositories

| Repository and selected change | Observed graph evidence |
| --- | --- |
| Linux LED drivers, `8e04e53` | The C graph added `trigger_may_offload_to_hw_show` and its call to `led_trigger_is_hw_controlled`. The same index also contains the kernel's Python GDB scripts. [Kernel commit](https://github.com/torvalds/linux/commit/8e04e5382aa989ae9a36dc0cb3f3c90347d5607f) |
| FOnline `Source/Server`, `26245df` | The C++ graph added `Map::IsHexOffsetSettled` and its call to `Map::IsHexMovable`. [FOnline commit](https://github.com/cvet/fonline/commit/26245dffbb05c6b1477a9abcff804c546dce50fd) |
| FastAPI `backend/app`, `b81cec8` | The Python graph added `DELETE /api/v1/users/me`, its handler and model reference, and two test functions. [FastAPI commit](https://github.com/fastapi/full-stack-fastapi-template/commit/b81cec8ea54d3bd20af5e02cc4d5baa4fa43ac83) |

On the saved 200-commit FOnline history, the Git footprint replay for `Source` scored 11 of 44 held-out changes with both directions. The median cosine among those 11 was 0.875 with action conditioning and 0.857 with all-action history. On FastAPI `backend/app` the corresponding numbers were three of seven, 0.821 and 0.870. The 17-commit LED sample had four held-out Git footprint events and lacked enough same-action support to score any. These are measurements of agreement with earlier history.

A manual control used the public FOnline rollback `0bd0702`, whose body identifies four undone commits and attributes the rollback to the integration bypassing review. Three of those four actions were unclassified by the current tagger. The scored feature, `2a24c54`, aligned at 0.960 and stayed above its review threshold. The direction measurement did not predict that process-driven rollback. Record rollback reasons when evaluating architectural concerns. [Rollback commit](https://github.com/cvet/fonline/commit/0bd0702354f6d8197cf72d1e9235cc0b2bcddb07)

The separate LED graph forecasting smoke test used the existing subject-conditioned predictor across three chronological folds. It scored ten holdout transitions, four with changed vectors. Mean delta RMSE was 0.101 for the predictor, 0.108 for no change, and 0.100 for tag-only regression. The recorded action lost all four same-base alternate-action comparisons. Attachment recall@5 was zero. This sample supports checking the pipeline and motivates collecting more pre-change plans before interpreting action-conditioned forecasting quality.
