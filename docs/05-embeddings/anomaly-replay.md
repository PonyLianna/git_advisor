# Anomaly and recovery replay

`anomaly-replay` ranks observed embedding movement, off-axis movement, and forecast error above the no-change control. All three use the full scoped graph vector. The forecast ranking reads the held-out predictions from `benchmark-jepa` and verifies the timeline, parent SHAs, scope, and no-change errors against the current index.

For each incident, freeze the embedding of its first parent and the mean direction of earlier nonzero steps. Each step is normalized before applying a recency weight with a half-life of 50 commits. At least three earlier nonzero steps are required for an angle. Use the same reference for the incident and its follow-ups. The report gives distance from the starting point, angle to the earlier direction, and perpendicular distance from the line along that direction. If the state returns exactly to its starting point, its displacement has zero length and the angle is empty.

The automatic scan shows later commits whose step points more than 90° away from the incident and brings the state closer to its starting point. This gives candidates to inspect. The reviewed cases record source evidence for actual reverts and fixes. A comparison can also record a later checkpoint or related change with its evidence stated explicitly.

## Results

### FOnline large-map rollback

The four-commit integration started at `82ac7d5` and ended at `72c1be9`. The older project embedding showed zero movement across the range. A separate 25-commit C++ reindex of `Source/Client`, `Source/Common`, and `Source/Server` captured a displacement of **47.75**, at **25.49°** to the direction from six earlier nonzero steps. The rollback `0bd0702` moved **180°** relative to that displacement. Distance to the starting state and off-axis distance both returned to zero. The indexed graph recovered its original nodes and edges. The `Source` Git tree ID also returned exactly to its original value, restoring all **25** changed files in that subtree. [FOnline rollback](https://github.com/cvet/fonline/commit/0bd0702354f6d8197cf72d1e9235cc0b2bcddb07)

This is a recovery control with a verified inverse change. The rollback message says the integration bypassed review. A geometry-only search also proposed the rollback as a counter-move for an earlier refactor outside the documented reverted range. Use the commit evidence to attribute a recovery.

### FastAPI SDK migration and later forecast misses

`529a475` was the largest observed movement and off-axis movement in the FastAPI index. The distance from its parent was **709.48**, at **50.46°** to the earlier direction. The next SDK regeneration checked in the replay left that distance unchanged. A later services update moved it from **714.73** to **714.71**, with the angle moving from **50.48°** to **50.23°**. At the pinned release, the state remained **675.72** units from the original baseline. This remained a large departure across the indexed window. [SDK migration](https://github.com/fastapi/full-stack-fastapi-template/commit/529a475c8dee200710ad70fce263f84512031541)

The worst held-out forecast relative to no change was the formatting commit `a578dffc`. Its observed vector stayed fixed, and the predictor forecast movement with **4.573 RMSE**. A diagnostic replay kept the original holdouts and omitted the SDK migration only from training in the later folds. Error on that case fell to **0.112**. Across the **94** stationary test transitions in those folds, median error fell from **0.01093** to **0.00571**. These results measure the predictor's sensitivity to a training transition. [Formatting commit](https://github.com/fastapi/full-stack-fastapi-template/commit/a578dffcaee5407c7210b7d356822cbac7296d80)

### Kernel fix controls

The Linux ST1202 hardware blink feature moved the graph embedding. Two subsequent commits with `Fixes` trailers linking to that feature each had a zero-length embedding step. The KUnit nested-test status fix likewise had a zero-length step and was the largest forecast error above no change in its replay. These are useful checks for behavior changes that the current graph counts omit. [LED fix](https://github.com/torvalds/linux/commit/865d81a9) · [KUnit status fix](https://github.com/torvalds/linux/commit/85aff81b0dba7c42d226d9f7c11c4d30a7906878)

## Run the replay

```powershell
python -m jepa_git --db .pilot/fastapi-benchmark.sqlite anomaly-replay --benchmark .pilot/fastapi-benchmark.json --cases fixtures/anomaly-cases/fastapi.json --output .pilot/anomaly-fastapi.json
python -m jepa_git --db .pilot/fonline-recovery.sqlite anomaly-replay --benchmark .pilot/fonline-recovery-forecast.json --cases fixtures/anomaly-cases/fonline.json --output .pilot/anomaly-fonline-native.json
python -m jepa_git --db .pilot/linux-led-review.sqlite anomaly-replay --scope drivers/leds --benchmark .pilot/linux-led-expanded-forecast-one-step.json --cases fixtures/anomaly-cases/linux-leds.json --output .pilot/anomaly-linux-leds.json
git -C .pilot/fonline-recovery.git rev-parse 20998dd3:Source 72c1be91:Source 0bd07023:Source
```

The default follow-up scan covers 12 commits. Use `--horizon` to change the scan window. Reviewed follow-ups can fall later in the indexed history. Compare the symbolic changes using `diff BEFORE AFTER --scope PATH` and the source changes with Git. The [reviewed cases](../../fixtures/anomaly-cases/) pin the relevant revision ranges and source evidence.
