# Prospective test of residual forecasts

Each task had two implementation plans with the same behavioral requirements. We froze all four declarations, the acceptance suite, the historical counts, and the resulting plan choices before editing either repository. The captured choices were then compared against direct successors of the pinned base commits. These are independent test changes on real codebases, created for this experiment. [Plans](../../fixtures/prospective-residual-plans.json) · [Runner](../../fixtures/verify_prospective_residual.py) · [Acceptance suite](../../fixtures/prospective_residual_acceptance.py)

## Observed graph edits

One fact is an added or removed indexed node or typed edge. The residual is the number of actual facts in the scoped Python graph beyond the exact projected facts. Each of the four implementations fulfilled its declarations and passed the task’s acceptance suite. The tests covered Flask’s fallback, custom-provider and JSON response behavior, and HTTPX’s default conversion, explicit encoding and invalid-codec behavior. The HTTPX base showed the expected absence of the new keyword.

| Repository and implementation | Declared | Observed residual | Observed total | Declared-only forecast | Same-repository forecast | Cross-repository forecast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flask, helper in JSON facade | 2 | 4 | 6 | 2 | 6 | 6 |
| Flask, helper in shared provider | 3 | 4 | 7 | 3 | 7 | 3 |
| HTTPX, reuse existing encoder | 1 | 0 | 1 | 1 | 2 | 6 |
| HTTPX, extract private encoder | 2 | 2 | 4 | 2 | 4 | 6 |
| **Mean absolute error in facts** | | | | **2.50** | **0.25** | **2.75** |

The same-repository and cross-repository estimators used the same signed-footprint rule and per-plan file budget, with training frozen before 1 January 2024 UTC. The cross-repository pool excluded the repository under test. The historical rule required three matching commits and used a zero residual when there was insufficient support. The capture records the support count and up to 12 example revisions per forecast.

## Did the forecasts improve the plan choice?

Both declared-only and same-repository policies chose the smallest validated graph change in both pairs. The same-repository estimator improved the size forecasts while preserving those two choices.

| Task | Cross-repository choice | Extra graph facts over the smallest validated alternative | Cause |
| --- | --- | ---: | --- |
| Flask JSON provider selection | Shared provider | 1 | Two matching historical examples triggered the zero fallback. This made the shared-provider forecast smaller than the supported facade forecast. |
| HTTPX encoding support | Private encoder | 3 | Both alternatives had a forecast of 6 facts and touched one file. The final identifier tie-break picked the private encoder. |

On these pairs, missing evidence and ties both affected the decision. Two task pairs are too few to establish a general performance ordering, and this study isolates graph-size estimation and plan selection from agent and JEPA performance. The next pilot tested a rule that abstains on missing or tied transfer estimates across four fresh pairs. [Prospective transfer follow-up](prospective-transfer-guard.md)

## Inspect and reproduce

The completed run is under `.pilot/prospective-residual-pairs`. `capture.json` holds the sealed declarations, forecasts, choices, pinned source graphs and test provenance. `report.json` holds the outcomes, errors and decision costs. The per-repository folders hold the detached checkouts, acceptance logs and binary-safe Git patches. The verified capture SHA-256 is `8119b8c5f27d2c1f7385a521b542f9c107dcc83d15d81954a597bcad628115f3`.

Use the pinned bare repositories under `.pilot/python-only-transfer/repos`, the frozen corpus under `.pilot/residual-transfer-2024`, and the acceptance dependencies recorded in the capture. Run registration in a fresh directory. Apply the four saved patches to the corresponding new detached worktrees and commit each on its registered base after registration. Then grade the variants under the same runtime. This reproduces the measurement of the established cases. Fresh prospective evidence requires new tasks and captured forecasts before implementation.

```powershell
python -B -m fixtures.verify_prospective_residual register --output .pilot/prospective-residual-reproduction
python -B -m fixtures.verify_prospective_residual grade --output .pilot/prospective-residual-reproduction
```
