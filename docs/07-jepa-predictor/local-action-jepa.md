# Action-conditioned local JEPA

This experiment forecasts the signed types of relationship edits around a proposed change. Its two learned models use the same plan tokens, path tokens, and local graph features. The comparison asks whether a JEPA prediction loss improves the same supervised edge forecast.

## Scope and targets

The forecast starts with declared file paths. For historical cases that have a subject and lack a saved plan, it ranks file paths and symbol names in the parent graph by overlap with the request. It adds at most 12 neighboring file paths through existing non-containment relations. The resulting set is fixed before the held-out successor graph is read. A declared new file can belong to that set even when the parent graph has no node for it.

The scorer diffs exact edges by source ID, relation, and target ID. It records edits incident to the fixed scope and aggregates them into separate addition and removal channels by source kind, relation, and target kind. A rewire between two functions therefore contributes to removal and addition even if the local call count stays constant. The output ranks these signed types within the selected scope. The report retains local and global edit counts and measures how much edit mass falls within the scope and the training vocabulary.

Model outputs include the probability of a local relationship edit, the conditional number of changes, and a conditional distribution over signed relation types. The common supervised loss uses binary cross-entropy, log-size regression on movers, and cross-entropy against observed type shares. The auxiliary JEPA loss predicts the difference between past and future local encodings using the same EMA teacher for both endpoints. It trains the representation alongside the unchanged supervised heads. Three seeds are averaged within each model. The comparison also includes persistence, historical frequency, text retrieval, and ridge with the same local graph and action inputs.

## Data and chronology

The **FastAPI historical arm** fits on 346 consecutive first-parent transitions and tests the remaining 173. Both training and test anchors are inferred from the parent graph and the recorded subject. Subjects are retrospective request proxies. Eleven fit transitions and 17 test transitions had local edge edits. Sixteen test transitions changed a local relationship other than containment.

The **declared-plan arm** uses ten original pre-implementation captures from the controlled `pythonQEPest` pilots. Each case retains its captured intent and declared paths. The fit uses 566 earlier FastAPI and `pythonQEPest` transitions, with paths from 140 historical Git records and inferred anchors for the rest. Those historical declarations come from earlier implemented changes. The test uses the archived plan paths alone. All training transitions predate the captured plans. Six plans had local edge edits and five changed a local relationship other than containment.

The experiment freezes the case manifest before fitting. It saves and hashes every prediction and scope before opening any held-out successor graph for scoring. The declared-plan results come from a replay of captured inputs. Several alternatives share the same task and base, which limits what ten cases can establish about generalization.

## Results

Mean total variation of the signed edge-type shares on local edge movers. It runs from zero for an exact match to one for disjoint shares. Lower is better.

| Model | FastAPI, 17 movers | Declared plans, 6 movers |
| --- | ---: | ---: |
| Historical frequency | 0.7349 | 0.7395 |
| Text retrieval | 0.7437 | 0.7489 |
| Local ridge | **0.6598** | **0.7001** |
| Local supervised MLP | 0.6606 | 0.7039 |
| Local MLP with JEPA loss | 0.6611 | 0.7033 |

The paired block interval for **JEPA minus the supervised MLP** on the FastAPI share metric was [−0.00091, +0.00149]. Local ridge also recovered 60.6% of changed non-containment types in the top three on the FastAPI movers, versus 38.8% for text retrieval and 41.1% for both MLPs. In the declared-plan arm, text retrieval and both MLPs reached 80% on five cases. The ridge movement score was strongest in both arms. The forecast of zero edges had the lowest all-case size error in FastAPI, where most snapshots were stationary within their local scope.

The inferred scopes covered 64.0% of global changed edge mass in FastAPI, and their training vocabulary covered 83.9% of the local mass. The declared-plan scopes covered 86.7% of global edit mass, with every observed local type present in the vocabulary. These percentages come from different cohorts and document how much each run could evaluate. The MLP encoders used roughly one to two effective dimensions in both arms. The useful signal in this pilot came from the local graph and action context. The JEPA auxiliary objective produced no consistent improvement over the matched model.

## Fresh connector pair

Two plans introduced the same delimiter-aware header helper in `pythonQEPest`. One placed it in a separate module and connected it with an import. The other placed it in the existing file. The plans, acceptance script, scopes, and model predictions were sealed before applying either patch. Both alternatives started at `f4a887dcd522889e2e146202285b8983254267c7` and passed the same four acceptance checks in separate worktrees. Training reused the same 566 earlier transitions as the declared-plan replay.

| Expected local edits | Separate module | Same file |
| --- | ---: | ---: |
| Text retrieval | 3.47 | 3.23 |
| Local ridge | 3.86 | 5.17 |
| Local supervised MLP | 2.61 | 2.68 |
| Local MLP with JEPA loss | 2.57 | 2.64 |
| **Observed local edits** | **4** | **2** |

The separate module added an import, a call, and two containment relations. The same-file version added the call and function containment. Text retrieval ranked the smaller realized edit correctly. The local models ranked the two alternatives in reverse order on this pair. A useful next benchmark would encode stated operations such as creating a module or adding an import as explicit inputs with a deterministic baseline, then evaluate model skill on adjacent effects beyond those declarations.

## Collateral effects of structured plans

The next pilot supplied exact `add` and `remove` declarations. Each declaration identifies the relation and the file path, kind, and name of both endpoints. The scorer first diffs the exact edge IDs. A declaration excludes a changed edge only when both endpoints resolve uniquely and the declared change actually occurred. Unmatched or ambiguous declarations stay visible in the report. Other edges of the same type remain in the scored target.

All methods received the same structured declarations and pre-change scope. The declared-only baseline forecast zero collateral edges. The learned heads predicted the probability, size, and signed edge-type shares of the residual edits. The JEPA variant added an auxiliary latent displacement loss computed from collateral edge counts, with the parent node counts held fixed. Declared additions and removals contribute zero to that auxiliary target.

The fit used 566 earlier FastAPI and `pythonQEPest` transitions. In 52 fit examples the preparer disclosed one operation from the already observed historical transition and trained against the rest. Forty-six fit examples had local collateral. For evaluation, the plans were written and the forecasts were sealed before either alternative was implemented. The eight alternatives started from the same `pythonQEPest` base, split across four tasks. All passed the common task-specific validation suite in separate worktrees.

All six declared edges were fulfilled. Removing them left **12 collateral edges** across the eight alternatives. Six alternatives had collateral edits. Seven of the 12 edges were containment and five were calls or imports.

| Forecaster | Collateral size MAE, all 8 ↓ | Edge-type share error, 6 movers ↓ | Correct ordering of 4 pairs ↑ |
| --- | ---: | ---: | ---: |
| Declared only | 1.50 | — | 0, all tied |
| Historical frequency | **1.08** | 0.739 | 0, all tied |
| Text retrieval | 3.87 | **0.717** | 2 |
| Local ridge | 1.56 | 0.783 | 2 |
| Local supervised MLP | 3.08 | 0.774 | 2 |
| Same MLP with JEPA loss | 3.09 | 0.777 | 2 |

A single historical estimate was closest in absolute count and gave every alternative the same rank. Text retrieval best estimated the mix of collateral types. The matched MLPs made the same four pair rankings, and their movement Brier scores were also near equal at 0.152 for supervised and 0.153 for JEPA. The eight cases are controlled variants from one base. An independent set of tasks is needed to estimate whether the model can improve decisions in other repositories.

The scoring split works. A harder follow-up can derive predictable containment from a declaration's named endpoints and score the residual after that rule-based expansion. This will put more of the evaluation on surrounding changes that require additional evidence.

The capture manifest pins `base_sha`, `available_at`, `validation_suite_sha256`, and the `training` prefixes as `{ "index", "through" }` references. Each case includes `case_id`, `task`, `intent`, `planned_paths`, and `declared_edges`. For example, an exact import declaration uses the following shape.

```json
{
  "change": "add",
  "source": {"path": "helpers/columns.py", "kind": "file", "name": "columns.py"},
  "relation": "IMPORTS",
  "target": {"path": "helpers/header.py", "kind": "file", "name": "header.py"}
}
```

Score sealed forecasts against a manifest containing their `forecast_sha256` and an `outcomes` array with each `case_id`, `index`, `revision`, `suite_sha256`, `passed`, and `validated_at`. The score command checks that each outcome is a direct first-parent child of the registered base, was committed after the forecast, and uses the common validation suite.

```powershell
python -m fixtures.replay_collateral capture base.sqlite plans.json --output forecasts.json
python -m fixtures.replay_collateral score forecasts.json outcomes.json --output report.json
```

## Reproduce

Use the saved SQLite index and the original sealed plan artifacts with NumPy and PyTorch installed. The output includes per-case forecasts, exact signed edit types used for scoring, scope coverage, and checksums.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m fixtures.replay_local_jepa .pilot/fastapi-scale.sqlite .pilot/p2-prospective-q84p9ygc .pilot/p3-paired-pythonqepest-rncxiyl8 --output .pilot/local-jepa-replay
```
