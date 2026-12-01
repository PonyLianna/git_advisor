# Exact structural coordinates

A commit embedding can carry the existing 256 typed-motif values and a sparse vector of exact graph facts. A coordinate identifies a node by its stable ID, kind, name, and path, or a relationship by its source, relation, and target. Coordinates present in a snapshot have value 1. All other coordinates have value 0. Source line numbers sit in the graph's evidence, so shifting a declaration down a line preserves its embedding coordinates.

Subtract the old state from the new state to get the movement. A coordinate added to the graph contributes `+1`. A coordinate removed from it contributes `−1`. Its Euclidean length is the square root of the number of changed coordinates. The signed cosine compares two movements and distinguishes adding a relationship from removing that same relationship. Compare angles within the same repository, index lineage, scope, and hop settings. The motif and exact channels each have their own scale.

```powershell
python -m jepa_git --db .pilot/linux-led-review.sqlite diff 52931e38 cfa0b7d9 --scope drivers/leds --structure --output .pilot/structure-lpg.json
python -m jepa_git --db .pilot/linux-led-review.sqlite graph-direction cfa0b7d9 --scope drivers/leds --structure
python -m jepa_git --db .pilot/fonline-recovery.sqlite diff 72c1be91 0bd07023 --structure --against 20998dd3 72c1be91
python -m jepa_git --db .pilot/fonline-recovery.sqlite trajectory --structure --output .pilot/structure-fonline-trajectory.json
```

`embed REVISION --structure` saves the active coordinates for one commit. With `--output`, `trajectory --structure` saves a starting structural vector and the signed changes for each later commit. Applying those changes reconstructs the exact vector of any indexed snapshot. `diff --against` compares the signed cosine and angle for two observed movements. `graph-direction --structure` compares one observed movement with the weighted direction of earlier changes, including the same-action estimate when available.

## Verification

The [expanded structural movement benchmark](structure-benchmark.md) measures coverage, repeated directions, and retrieval of documented rollback ranges.

| Scope | Transitions | Typed-motif movement | Exact structural movement | Additional visible moves |
| --- | ---: | ---: | ---: | ---: |
| Linux LED drivers | 43 | 14 | 20 | 6 |
| Linux KUnit tooling | 43 | 4 | 5 | 1 |
| FOnline native recovery slice | 24 | 11 | 12 | 1 |

- The Linux LPG refactor changed **12** exact coordinates, including four removed and four added edges. Its typed-motif distance was zero. Its exact movement was perpendicular to the weighted direction of eleven earlier structural changes in the LED scope. [Upstream patch](https://github.com/torvalds/linux/commit/cfa0b7d98f3f5b731470ea9b6a6d4825aea1687e)
- The KUnit `test_data_path` rename changed **58** coordinates and had zero motif movement. The nested status fix had zero movement in both channels because the extracted graph was the same. [Rename](https://github.com/torvalds/linux/commit/1cabad3a00ab2e3d6bf19c5ab8fc9212d0b81e18) · [Status fix](https://github.com/torvalds/linux/commit/85aff81b0dba7c42d226d9f7c11c4d30a7906878)
- The FOnline rollback reversed **106** coordinate changes from the integration. Its exact angle against the original movement was **180°** to the reported precision. Replaying the signed changes through all 25 snapshots reproduced the **10,141** active coordinates from the independently exported final snapshot. [Rollback](https://github.com/cvet/fonline/commit/0bd0702354f6d8197cf72d1e9235cc0b2bcddb07)

Exact coordinates provide local identity and make a movement traceable to the underlying graph. Typed motifs let relationships with the same types contribute comparable signals across files and repositories. A behavior change inside an existing function can require additional evidence, such as normalized syntax changes or tests. These replays measure representation coverage. A placement or forecasting benchmark can test how much the extra coordinates improve those tasks.
