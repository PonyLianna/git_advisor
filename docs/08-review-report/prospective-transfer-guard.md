# Prospective test of a transfer rule for plan selection

The first paired pilot exposed two ways for cross-repository history to distort a choice. A missing estimate became a zero residual, and a tied estimate let the plan identifier decide. This follow-up froze a rule before implementing eight alternatives across four new Python tasks. Transfer can select a plan when every alternative has at least three matching historical examples and one has a strictly smaller forecast. Otherwise, the transfer comparison abstains and the policy uses the declared-only choice. The estimate for each plan remains visible. [First prospective pilot](prospective-residual-pairs.md) · [New declarations](../../fixtures/prospective-transfer-guard-plans.json) · [Acceptance suite](../../fixtures/prospective_transfer_guard_acceptance.py)

## Results

Both variants of each task were implemented as detached successors of the same base. All eight passed the pinned task’s acceptance checks, and all projected facts appeared in the scored Python graph. The four tasks were designed as single-file refactors. Each number in the table is a count of added or removed nodes and typed edges. Values appear in the listed order of alternatives.

| Task and alternatives | Declared only | Same-repository estimate | Cross-repository estimate | Observed | Transfer comparison |
| --- | ---: | ---: | ---: | ---: | --- |
| Flask template preparation, combined vs split helpers | 2 / 4 | 6 / 7 | 6 / 10 | **4 / 8** | Combined helper, correctly forecast a four-fact difference |
| Flask environment flags, shared lookup vs pure parser | 2 / 2 | 6 / 6 | 6 / 6 | **4 / 4** | Abstained on a tie |
| HTTPX typed bodies, dedicated stream helper vs reuse existing encoder | 2 / 3 | 4 / 6 | 6 / 7 | **9 / 9** | Dedicated helper, forecast a one-fact difference on an observed tie |
| pytest argument discovery, parameter predicate vs shared selector | 2 / 2 | 6 / 6 | 6 / 6 | **4 / 4** | Abstained on a tie |

The mean absolute errors on the eight outcomes were **3.375** for declared-only, **2.375** for same-repository history, and **2.125** for cross-repository history. Transfer’s net improvement over same-repository history came from the two HTTPX estimates. Pooling these cases with the four variants from the first pilot gives errors of **3.08**, **1.67**, and **2.33**, respectively. The pooled comparison is descriptive because several cases share the same repositories, task families and training data.

Every policy selected the same alternative in each new task. All selected variants achieved the minimum observed graph size, including three pairs where both implementations tied. Transfer produced a strict ranking for two pairs. It correctly separated the only observed unequal pair, which the declared-only policy also got right. In a retrospective check on the original two pilot tasks, the rule abstained for both and avoided the earlier choices that cost one and three additional facts. The fresh pairs provide no measured selection gain beyond declared facts, even though transfer improved the size estimate in this batch. These results isolate a historical estimator, so a JEPA contribution would require its own comparison.

## Artifacts and reproduction

The completed run is under `.pilot/prospective-transfer-guard`. `capture.json` records the same historical training cutoff as the first pilot, the task declarations, the comparison status and each policy’s choice. `report.json` contains the observed changes, errors and regret relative to the smallest validated alternative. All eight patches were checked against their respective bases. The capture SHA-256 is `12b255ff50c8295b9301abe2dc84511b3ce45bd0b2c0a7dc1f0f02a6f28f9fb1`.

Register in a fresh output directory with the pinned bare repositories and the frozen training corpus, apply the saved patches to the corresponding worktrees, and commit each child after registration. Run grading against the same plans and acceptance suite. Replaying these patches verifies this measurement. Fresh prospective evidence needs new plans and implementations.

```powershell
python -B -m fixtures.verify_prospective_residual register --output .pilot/prospective-transfer-guard-replay --plans fixtures/prospective-transfer-guard-plans.json --suite fixtures/prospective_transfer_guard_acceptance.py
python -B -m fixtures.verify_prospective_residual grade --output .pilot/prospective-transfer-guard-replay --plans fixtures/prospective-transfer-guard-plans.json --suite fixtures/prospective_transfer_guard_acceptance.py
```
