# Exact structural forecasts

An indexed revision is a binary vector of named graph facts. Nodes and relationships present in the graph have value 1. The signed change vector contains additions and removals between first-parent snapshots. The predictor estimates the next signed change from earlier transitions in the selected scope. Its forecast endpoint is the base vector plus that expected movement.

The predictor ranks earlier commits by subject overlap, action match, and recency. It uses up to eight references and gives a fixed unit weight to a no-change reference. An observed addition contributes only if its coordinate is absent from the selected base. An observed removal contributes only if its coordinate is present. The fractional result records weighted evidence for movement. A change that needs a graph identity absent from earlier history has no corresponding reference.

The 3D view fits PCA on at most 120 observed states ending at the base. The forecast and recorded successor use those same axes. Coordinates first seen in the successor contribute to full-vector error and have no component in the earlier projection. The viewer reports both distances and the count of observed facts that are new to history.

## pythonQEPest results

The rolling evaluation reserves the first 40% of transitions for initial history and predicts each subsequent transition using only earlier transitions. It uses the recorded commit subject as a proxy for intent. The no-change forecast keeps the base vector fixed. RMS L2 is the square root of the mean squared vector distance across replayed commits. Branch results are reported separately because histories can overlap.

| Branch and scope | Replayed commits | With graph movement | Forecast RMS L2 | No-change RMS L2 |
| --- | ---: | ---: | ---: | ---: |
| `development` · package | 44 | 6 | 4.429 | 4.406 |
| `development` · whole repository | 44 | 8 | 5.970 | 5.935 |
| `experimental` · package | 89 | 15 | 2.475 | 2.468 |
| `experimental` · whole repository | 89 | 23 | 3.780 | 3.778 |

Both branches favored no change. In the package scope, **740 of 854** changed facts on `development` and **476 of 542** on `experimental` first appeared in the commit being predicted. This limits inference from exact identities in history. The same algorithm runs on other indexed graphs. On the 120-commit FOnline index, the rolling scores were **4.554** for the forecast and **4.563** for no change across 72 transitions.

The separate 256-dimensional typed-motif backtest on `development` scored **1.449** forecast RMSE against **1.274** for no change in the package. Those scores use a different vector space and error scale.

## Example review with an LLM

The viewer is set to `cf91746` with a retrospectively written description of the GUI refactor merged in PR 58. The pre-change packet contains zero matching references in the package scope. An LLM can use that evidence to avoid inferring which GUI components change, then ask for the affected files and relationships between the action handlers, data manager, and selection panel. A zero forecast here reflects the available precedent.

The recorded successor changed **81** graph facts, including **67** new to history. Available changes included GUI action methods for rebuilding from the data manager, synchronizing selection, and undoing an operation. The forecast and no-change control both had a full-vector error of **9.00**. The 3D error was **0.710**. The full error and the new-fact count give a reviewer evidence that the projected arrow shows only part of the change. [Recorded merge](https://github.com/PonyLianna/pythonQEPest/commit/7ae7e822d25cd0016b7aad87195163f8b1da5c4f)

**Save LLM context** creates a compact review packet with the plan, scope, reference SHAs, and up to 20 predicted facts. It uses only evidence available at the base. **Save 3D data** exports the full sparse forecast, PCA axes and their coordinate order, and the recorded successor when available. Use the first packet for a prospective review and the second for a retrospective review of what the forecast missed.

## Reproduce

The two branch tips used here are `f2717d58` for `development` and `f729abde` for `experimental`. The respective first-parent indexes contain 74 and 149 snapshots.

```powershell
python -m jepa_git --db .pilot/pythonqepest.sqlite benchmark-structure-forecast --scope pythonQEPest
python -m jepa_git --db .pilot/pythonqepest-experimental.sqlite benchmark-structure-forecast --scope pythonQEPest
```

Omit `--scope` for the whole repository. Open a viewer with either index and use **Predict changes** to reproduce the 3D comparison.
