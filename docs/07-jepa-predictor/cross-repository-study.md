# Cross-repository study of collateral graph changes

Can a model predict the relationship changes a proposed edit leaves unstated in a repository it has never trained on? The study will measure whether local graph context improves those forecasts and whether a JEPA loss adds value to a matched supervised model. The latest `pythonQEPest` pilot established the scoring workflow on eight alternatives from one base. Seven of its 12 collateral edits were containment edges, so the new study will focus on changes between components and remove predictable containment from the primary target. [Structured-plan pilot](local-action-jepa.md#collateral-effects-of-structured-plans)

## Repositories and task selection

| Repository | Starting scope | Cases to collect |
| --- | --- | --- |
| Full Stack FastAPI Template | `frontend/src` and `backend/app` | Clients and handlers, endpoint contracts, service calls, and ORM or persistence links |
| Linux | A bounded driver subsystem such as `drivers/leds`, with its relevant headers and tests | Driver callbacks, shared helpers, includes, and test interfaces |
| Cataclysm: Bright Nights | A bounded gameplay subsystem and its relevant tests, starting with map or overmap code | Cross-module calls, class boundaries, helper moves, and include changes |

Use `pythonQEPest` to check that capture, exact subtraction, and scoring continue to work. Start with a scope and extraction check in each main repository, then aim for 30 independently scoped tasks per repository. Use that as a collection target and estimate the final sample requirement from the variability of paired errors in the pilot. Include plans with no residual edge movement and plans that cross module boundaries. Related commits, revisions of the same plan, and alternatives for one task belong to the same evaluation unit. [Prior scopes and extraction coverage](../project-space/mixed-benchmark.md) · [Linux pilot scopes](linux-kernel.md)

Prefer plans captured before implementation on a pinned base. Archive the original issue or plan version, its timestamp, intended paths and symbols, exact declared operations, and intended validation checks. Keep prospective captures and historical replays as distinct cohorts. A commit subject can support an exploratory replay and a timestamped pre-change record supports the prospective result.

## What counts as a collateral change

1. **Capture the plan.** Record exact declarations such as an added import or a replaced call with uniquely identified endpoints. Freeze the neighborhood and the candidate locations using the base graph and the plan. Use the same scope and review budget for every model.
2. **Expand the declarations with a fixed rule baseline.** Derive extractor facts with explicit premises, such as file containment when a plan declares a new file and its parent directory is known. Preserve evidence for each deduction and freeze the rules before scoring. Require separate evidence for a specific import or downstream call.
3. **Compare against the implementation.** Diff the exact edge IDs between the registered base and outcome. Subtract uniquely matched, realized edges from the explicit declarations and fixed rule deductions. The remaining signed edge edits are the residual. Report ambiguous or unrealized declarations separately and keep their observed edits eligible for residual scoring.

For example, a plan can declare a new API handler, its file, and a client import. The rule baseline can account for the declared import and the handler’s containment. A changed persistence call or a rebind in an existing consumer is a residual if it was absent from the plan and deductions. Keep residual edits outside the frozen neighborhood in the denominator of location recall and report how much of the full residual the scope covers. [Exact edge matching](../../fixtures/collateral_edges.py)

## Comparison and split

Use leave-one-repository-family-out folds. Fit vocabularies, representation transforms, retrieval corpora, model weights, and calibration on other project families using only observations available before the held-out forecast window. Keep related Cataclysm forks in one family if the corpus expands. The held-out repository contributes its base graph and the captured plan at inference. Report an in-project chronological baseline separately to measure how much performance depends on local history.

| Method | Role in the comparison |
| --- | --- |
| Declarations and fixed rules | Account for known effects and provide the zero-residual baseline. |
| Text and plan retrieval | Retrieve earlier changes from the eligible corpus and estimate the residual using the same declared plan fields. |
| Local ridge | Estimate residual impact from the plan and frozen typed neighborhood. Compare with ridge on the plan alone to measure the contribution of graph features. |
| Local supervised model | Set the learned baseline with a movement gate and heads for residual type shares and size. |
| Matched model with a JEPA loss | Keep the input, capacity, readouts, optimization budget, and seeds fixed. Add only the latent residual prediction objective. |

Fit and tune on earlier windows from the source repositories. Use the validation results to freeze choices before opening the target outcomes. Save forecasts, scope, rule deductions, model versions, and checksums first. For paired candidates, pin the same base, run both isolated implementations with common task-specific acceptance checks, and record both successes and failures. [Capture and paired evaluation workflow](../08-review-report/paired-forecasts.md)

## Scoring and the decision after the study

- **Primary outcome.** Compare per-task error in signed, non-containment residual edge-type shares on cases with such movement. Use half the L1 distance between predicted and observed shares. Count unsupported types as missed mass. A forecast of no residual receives the maximum share error of 1 on a mover. Give each held-out repository equal weight in the headline result.
- **Localization and calibration.** Report how many residual-affected files appear in the top five review candidates, using the full indexed residual as the denominator. Include scope coverage and unseen edge-type coverage. Report Brier score for any residual movement and absolute count error on every case, including stationary cases. Keep containment as a secondary breakdown.
- **Decision quality.** On paired tasks, report validation success, selection of the alternative with less residual impact among those that passed, and the extra residual edits from the selected alternative relative to the best passing candidate. Record validation time and forecast latency separately.
- **Uncertainty.** Compare models on identical tasks and resample task groups within repositories. Report paired intervals, per-repository results, and sensitivity to large edits and extraction coverage. Use the pilot to set a minimum useful improvement and acceptable count error and review cost before scoring the locked cohort.

Advance JEPA if it improves on the matched supervised model and the strongest simple baseline by the predeclared amount on the primary held-out score. Require a paired interval favoring JEPA against the matched control, gains supported across repositories, and acceptable count error and review cost. If the evidence favors ridge or retrieval, keep that method as the forecast baseline and investigate the missed edge types, uncovered paths, and parser limits. Store the case manifests, frozen predictions, realized residuals, and scoring commands so the next comparison can use the same evidence.

## Verification run

The first verification ran one paired helper extraction per repository from the original upstream Git base. Each pair used a same-file helper and a separate-file helper. All six forecasts, scopes, and rule deductions were sealed before creating the first outcome commit. In each fold, the other two repository families supplied the eligible archived training history. The held-out repository supplied its pinned base graph and plans.

| Held-out repository and base | Scoped change | Non-containment residuals, same file / separate file |
| --- | --- | ---: |
| Full Stack FastAPI Template `af086764b361` | Extract test-email dispatch behind the existing route | 4 / 7 |
| Linux `8e04e5382aa9` | Extract GPIO LED level selection | 0 / 1 |
| Cataclysm: Bright Nights `b1271ee847c7` | Extract separator trimming in overmap note labels | 0 / 1 |

All six declared calls and all nine rule-derived containment edges matched the observed graph changes. After subtraction, **13 non-containment edits** remained. FastAPI had changes to calls and imports. Each native separate-file alternative had one residual include. The shared top-five file list recovered both affected files for each native include and covered 50% and 67% of the affected files in the FastAPI alternatives. These are coverage checks for the pre-change review list. The trained models in this run predict edge types and counts.

| Held-out fold | Text retrieval | Plan-only ridge | Local ridge | Supervised MLP | Same MLP with JEPA |
| --- | ---: | ---: | ---: | ---: | ---: |
| FastAPI, 2 movers | **0.359** | 0.459 | 0.481 | 0.513 | 0.514 |
| Linux, 1 mover | 0.851 | 0.725 | 0.690 | 0.618 | **0.617** |
| Bright Nights, 1 mover | 0.935 | 0.872 | 0.839 | 0.803 | **0.802** |

The table reports mean signed edge-type share error on the four residual movers. The largest JEPA difference from its matched control was about 0.0012. The two matched models picked the larger residual in all three pairs. Text retrieval picked the smaller residual in one pair. This is a workflow verification on three tasks. The larger independent cohort is needed for the promotion comparison.

The FastAPI checks compared the route decorators and exercised dispatch and the response with local stubs. The native checks compared parse error counts and verified the extracted source expressions with Tree-sitter. A keyword mismatch in the FastAPI mock was repaired after capture and recorded as a validation amendment. Both alternatives in each pair were checked with the registered replacement harness, using the original sealed forecasts. The cached Bright Nights scope covered the overmap note-label files and the planned private header. The archive lacked `src/string_utils.h`, which was outside the executed scope. Native holdout graphs used extractor v2 and the earlier native training archives used v1. Re-index source histories with the same extractor before promoting a model on a larger cohort.

Run from the repository root with the pinned local archives, NumPy, PyTorch, and native parser dependencies available. The runner uses disposable Git repositories and separate candidate indexes to preserve the upstream bases. It writes plan manifests, forecast checksums, scoped changes, independent validation records, and per-fold reports.

```powershell
$env:PYTHONPATH = '.pilot/native-packages;.'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m fixtures.verify_cross_repository .pilot --output .pilot/cross-repository-verification-run
```

## First public-request forecasts

On 2026-11-28, two forecasts were sealed from independently authored public requests. Each case has its source snapshot, exact Git base, planned paths, graph digest, validation protocol, and forecast checksum under `.pilot/prospective-intake-2026-11-28`. The held-out family supplied the graph and request. Earlier transitions from the other two families supplied training and retrieval.

| Held-out case | Pinned base | Training transitions / movers | Outcome |
| --- | --- | ---: | --- |
| Expose the existing item search filters through the Bright Nights Lua API. [Bright Nights #10942](https://github.com/cataclysmbn/Cataclysm-BN/issues/10942) | `b23356ad33af5` | 562 / 41 | Awaiting a validated implementation |
| Reject negative pagination in the FastAPI Template items and users list routes. This selects one task from the discussion. [FastAPI Template #2454](https://github.com/fastapi/full-stack-fastapi-template/discussions/2454) | `f8c6c147b12b` | 156 / 27 | Awaiting a validated implementation |

The forecast estimates the probability of at least one signed, non-containment edge edit beyond the declared changes. The expected count includes zero-movement outcomes. Both values describe the forecast over the frozen neighborhood around the planned files.

| Case | Model | Probability of any residual edit | Expected residual edits |
| --- | --- | ---: | ---: |
| Bright Nights Lua filters | Text retrieval | 32.7% | 2.62 |
| | Local ridge | 93.0% | 14.05 |
| | Supervised MLP | 37.1% | 12.24 |
| | Matched MLP with JEPA | 36.7% | 12.12 |
| FastAPI pagination | Text retrieval | 10.6% | 0.54 |
| | Local ridge | 13.1% | 0.27 |
| | Supervised MLP | 36.4% | 1.29 |
| | Matched MLP with JEPA | 36.3% | 1.29 |

These estimates are fixed for later scoring. The largest practical disagreement is over how many Bright Nights edits to expect. The supervised and JEPA forecasts are close in both cases. With zero scored outcomes, the batch gives no estimate of forecast accuracy or JEPA's contribution.

Bright Nights declared two calls from the Lua registration to the existing C++ filters. Native extractor v2 resolves direct calls to same-file definitions or definitions in included headers. These two filters are defined in another translation unit, so the current graph can miss the calls even when the binding works. Record this coverage gap and keep runtime acceptance separate from graph matching. The native source archives also still use v1. Treat these forecasts as the intake pilot and use consistent native extraction for the promotion cohort. [Native call resolution](../../jepa_git/native_graph.py)

The Linux LED leads reviewed in this pass had patches available. The Linux prospective fold remains open pending a standalone request against a readable base. The first two forecasts can be scored when a same-base outcome passes their registered checks. Record the outcome SHA, acceptance logs, and any changed paths outside the frozen index before computing the metrics. [Linux LED subsystem archive](https://lore-kernel.gnuweeb.org/linux-leds/) · [Outcome recording workflow](../08-review-report/paired-forecasts.md)

The 29 November eligibility audit found that the FastAPI author had already prepared and linked a solution in PR #2455 before the forecast. Keep the archived forecast for solution-visible replay and exclude it from the clean prospective cohort. The original body, comments, and cross-reference timeline are all relevant when admitting an open request. [FastAPI discussion and PR reference](https://github.com/fastapi/full-stack-fastapi-template/discussions/2454)

## Python-only transfer replay

This replay tests two questions on historical Git transitions. Does local graph state improve forecasts when added to the plan-only ridge inputs? Does the JEPA loss improve on the same supervised network with the same inputs and seeds?

The corpus uses the Python graphs from the FastAPI Template and pythonQEPest archives together with the Python source trees of Flask, HTTPX, and pytest. The replay keeps Python files, their symbols, and their directory ancestors. It measures added and removed non-containment edges. Each fold trains exclusively on the other families before 2024-01-01, with up to 120 recent eligible transitions per training family. It evaluates up to 100 seeded, uniformly sampled post-cutoff transitions that touched Python in the indexed source.

The first pass uses the parent graph and the historical commit subject to infer a neighborhood. The masked pass replaces every subject with the same phrase. Both passes withhold the changed paths, new graph, and exact edge edits from the predictor. Commit subjects can contain implementation details. The masked pass checks that source of information, and the independently authored intake remains the prospective benchmark. Historical cases have no reliable exact declarations, so their target includes all observed Python relationship changes.

Type-share error is half the L1 distance between predicted and observed signed edge-type shares on cases with graph movement. Movement Brier and expected-count absolute error include stationary cases. Each repository contributes equally to the headline averages. Intervals use paired resampling of consecutive case blocks within each tested family. [Replay runner](../../fixtures/replay_python_transfer.py)

The fresh Git archives used Flask `49943b5a94413a530761350f04e896f76e8d620e`, HTTPX `e347fb5e93b91f7cf63a575f595f33db8d90fe20`, and pytest `b5b89d99ef8e8b13f50f87e73aefb50eb5b6ada2`. Run from the workspace root with the archived indexes and bare Git repositories available.

```powershell
$env:GIT_NO_LAZY_FETCH = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m fixtures.replay_python_transfer `
  --archive fastapi-template .pilot/fastapi-scale.sqlite `
  --archive pythonqepest .pilot/pythonqepest-experimental.sqlite `
  --git flask .pilot/python-only-transfer/repos/flask.git src/flask flask `
  --git httpx .pilot/python-only-transfer/repos/httpx.git httpx `
  --git pytest .pilot/python-only-transfer/repos/pytest.git src/pytest src/_pytest `
  --output .pilot/python-only-transfer/replay.json
```

The run scored 330 held-out Python changes. Of those, 103 changed a non-containment relationship. The FastAPI Template contributed 42 cases and 15 movers, pythonQEPest 76 and 30, Flask 60 and 11, HTTPX 52 and 13, and pytest 100 and 34. Each model trained on 240 or 360 first-parent transitions from the other families, depending on the fold.

| Model | Type-share error with subject | Type-share error with subject masked |
| --- | ---: | ---: |
| Historical frequency | **0.60422** | **0.60422** |
| Text retrieval | 0.62752 | 0.66087 |
| Plan-only ridge | 0.63774 | 0.61023 |
| Local graph ridge | 0.68601 | 0.63270 |
| Supervised MLP | 0.66669 | 0.63872 |
| Matched MLP with JEPA | 0.66631 | 0.63837 |

JEPA reduced type-share error by 0.00038 with subjects available. The paired 95% interval for JEPA minus supervised was `[-0.00084, +0.00004]`. With subjects masked, JEPA reduced error by 0.00035 and the interval was `[-0.00050, -0.00021]`. That masked improvement is about 0.035 percentage points on the error scale. Historical frequency also had the best movement Brier score at 0.217 in both passes. Predicting zero edits had the lowest count MAE at 3.20. JEPA's count MAE was 3.60 with subjects available and 3.36 when masked.

Adding local graph features to ridge improved type-share error on pythonQEPest in both passes. Across the five projects, the same augmentation increased error by 0.048 with subjects and by 0.022 with subjects masked. These results support testing the graph features for specific projects and leave the historical frequency model as the strongest shared baseline for the edge mix. The experiment measures structural relationship edits under historical replay. Prospective accuracy and placement in the 3D view are separate outcomes.

### Training history and latent width

The scaling comparison uses the 330 registered cases from the masked-subject replay. It changes one factor per run. The history run adds older transitions within the same source families, increasing the cap from 120 to 240 per family at latent width 16. The capacity run increases the latent width from 16 to 48 with the original training cohort. Each run fits a matched supervised model and JEPA model with the original seeds and epoch count. The history run therefore also performs more optimizer steps. The comparison measures the effect of widening the learned representation, with the same graph features and neighborhood selection as the replay.

To reproduce the scaling run, use the same repository arguments as above and replace the output argument with the following options.

```powershell
--scale-baseline .pilot/python-only-transfer/replay.json --train-limit 240 --scaled-width 48 --output .pilot/python-only-transfer/scaling.json
```

| Setting | Supervised type-share error | JEPA type-share error | JEPA movement Brier |
| --- | ---: | ---: | ---: |
| Original history, 16 dimensions | 0.63872 | 0.63837 | 0.22499 |
| Double history, 16 dimensions | 0.63933 | 0.64011 | **0.21916** |
| Original history, 48 dimensions | **0.63067** | **0.62958** | 0.22966 |

Widening reduced JEPA type-share error by 0.00879. The paired 95% interval for the wider model minus its baseline was `[-0.01530, -0.00253]`. The supervised model gained 0.00804 from the same increase in width. At width 48, the JEPA loss reduced error by 0.00109 relative to the matched control, with a paired interval of `[-0.00140, -0.00076]`. The wider JEPA model's effective rank averaged 1.18 across folds, up from 1.14 at width 16. Most variation remained concentrated in a small part of the latent space.

The added history increased training movers from 51–93 to 116–188 per fold. JEPA's type-share error changed by +0.00174, with a paired interval of `[-0.01747, +0.02047]`. Its movement probability improved by 0.00583 Brier points in that run. Historical frequency still gave the lowest type-share error, improving from 0.60422 to 0.59865 with more history. These comparisons use the original Python test commits and source families. They cover older samples within those families. Independently authored plans and additional project families would test a different kind of data expansion.

### Module-level JEPA design

Represent each candidate module with a subgraph of named files and symbols, including its typed relationships across the module boundary. Condition on the base graph and the available change request. Train the predictor on future module embeddings and their displacements from the parent. Keep the target subgraphs hidden from the prediction context during training. Graph-JEPA provides a precedent for predicting masked subgraph representations. This experiment would use future snapshots as the prediction target. [Graph-JEPA paper](https://arxiv.org/abs/2309.16014)

Freeze candidate modules from the base graph and plan before inspecting a change. Measure top-five recall of affected modules, signed edge-type error, and count error. Include cross-module changes and stationary controls. This makes module placement a testable output before projecting the vectors into three dimensions for inspection.

## Directed dependency paths for impact ranking

This experiment connects **Stage 02, Graph JEPA**, to the action inputs defined in **Stage 05, Action-Conditioned JEPA**. Each prediction takes a pinned base, intent, and anchor paths for the planned edit. It returns a ranking of other Python modules, with paths through the base graph that reviewers can inspect. Here a Python source file is one module. A file may be an affected endpoint even when its own source text stays the same.

```mermaid
flowchart LR
    A["Plan intent and anchor files"] --> R["Rank candidate modules"]
    G["Pinned base graph"] --> P["Typed paths and source evidence"]
    P --> R
    R --> O["Top-five modules and path evidence"]
    O --> S["Score against observed relationship edits"]
    F["Implemented first-parent delta"] --> S
```

Candidate construction projects the architecture graph onto Python files. Each cross-file arc preserves the relation type, traversal direction, and one source location. An outgoing call follows the stored caller-to-callee edge. A traversal in the other direction reaches a dependent caller. The model sees relation sequences up to two hops from the anchors. Its ranked output also includes a shortest path witness when one exists. Module names break any remaining ranking ties.

Compare distance with degree as a tie-breaker, a supervised scorer with typed paths and no direction, the same scorer with direction, the directed scorer with intent tokens masked, and the directed scorer with a JEPA loss. All learned models use identical seeds and training schedules. The JEPA target is an EMA-encoded difference between the candidate's before and after module features. The before graph supplies all test features. The intent ablation keeps the same anchors, so it measures the value of the additional text tokens after anchor selection.

The target is every module outside the anchor set that is an endpoint of a signed non-containment edit. For an archived captured plan, subtract exact declared changes and fixed rule deductions first. Report candidate coverage separately so a new or otherwise absent module stays in the recall denominator. Score recall at five on cases with at least one affected module outside the anchors and report the number of zero-movement cases for this target. Coarse contract and internal intent labels come from fixed keyword lists and support descriptive slices.

Run on the locked Python replay with leave-one-family-out training before the original date cutoff. Historical subjects supply intent for that replay. A second replay uses the saved pre-implementation inputs of the controlled FastAPI Template and pythonQEPest experiments. The independent FastAPI pagination request provides a current pre-change ranking and awaits a validated outcome. The report saves each prediction's base, anchors, rankings, and paths, then joins the saved rankings with observed outcomes for scoring.

```powershell
$env:GIT_NO_LAZY_FETCH = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m fixtures.replay_impact_paths .pilot --output .pilot/python-only-transfer/impact-paths
```

The replay rebuilt 330 transitions across five Python repository families. In 89 transitions, at least one module outside the anchors was affected. The candidate set covered 93.3% of affected modules on average. The headline score gives each repository equal weight.

| Ranker | Recall at five |
| --- | ---: |
| Graph distance with degree tie-breaking | **35.02%** |
| Supervised typed paths, direction erased | 31.25% |
| Supervised typed paths, directed | 33.50% |
| Directed, intent tokens masked | 33.02% |
| Directed with the matched JEPA loss | 33.02% |

Direction added 2.24 percentage points over the undirected learned scorer. The paired 95% interval was +0.22 to +3.80 points. The directed scorer trailed the distance baseline by 1.52 points, with a paired interval of −5.15 to +1.95 points. The intent and JEPA differences were each under half a point. The contract and internal keyword slices yielded only six and eight moving cases. These slices leave the hypothesis about which way contract and internal changes propagate unresolved.

The learned directed rankers missed every affected module in the 31 moving pytest cases. For each ranker, 62 of 155 returned positions named modules with no path witness from the anchors. The distance baseline supplied a path for all 155 positions and achieved 23.3% recall there. An exploratory check discarded unwitnessed directed results and filled the remaining positions from the distance list. It reached 36.45% overall, 1.44 points above distance, with a paired interval of −3.44 to +6.95 points. This rule was chosen after inspecting the replay and needs a fresh evaluation window.

A follow-up used one disclosed edited file, a historical retrieval baseline, and three fresh implementations. [Undeclared module localization results](undeclared-module-impact.md)

All rankers recovered `backend/app/utils.py` in both captured FastAPI alternatives. These were the only two cases with out-of-anchor impact among the ten archived plan variants, and both came from the same task. For the unscored pagination request, the saved forecast shows `users.py → crud.py` through an existing call at line 61 of `users.py`, and an incoming import from `api/main.py` to the items route. These paths show relationships available before the change.

Use graph distance as the reference ranking for Stage 02 and attach typed path evidence for each candidate. Test reachable-module reranking on fresh tasks in Stage 05. A useful paired design gives a contract change and an internal change the same base and anchor module. Capture both plans, implement them in isolation under the same acceptance checks, and measure caller-side and dependency-side impact separately. This provides a direct test of action-dependent propagation before calibration or integration into an agent planning loop.

### First same-base action pair

Both plans used FastAPI Template base `f8c6c147b12bb1c4d3253cc1b06f8b5ef81b10dd` and anchor `backend/app/crud.py`. The contract plan introduced a compatible lookup entry point and migrated existing callers. The internal plan moved construction of the lookup query behind the existing entry point. A deterministic action rule prioritized incoming paths for the contract plan and outgoing paths for the internal plan. The controls used graph distance and the opposite direction. This pair checks the action interface and the propagation measurement for Stage 05.

On Python 3.14.10, the base and both isolated commits passed the same acceptance harness. It exercised the real SQLModel lookup against SQLite, duplicate and successful signup, and failed login and valid token issuance through FastAPI. The harness used a disposable SQLite database, in-process HTTP requests, and an empty static frontend directory to initialize the backend.

| Plan | Observed graph edits across the anchor | Affected modules outside the anchor | Distance recall at five | Action-directed recall at five | Opposite-direction recall at five |
| --- | --- | ---: | ---: | ---: | ---: |
| Contract | 12 caller-side calls added and 12 removed | 4 | 50% | **100%** | 25% |
| Internal refactor | 1 dependency-side call added and 1 direct model-use edge removed | 1 | 100% | **100%** | 0% |

The contract patch migrated 12 call sites in two application files and two test files. Its declared call from the new entry point to the old one matched the observed graph and was removed before collateral scoring. In the internal patch, the new call reaches the query builder in `models.py`. The extractor no longer attributes the original direct model use to `crud.py`.

The first capture used the workspace's Python 3.12 graph parser. It skipped `backend/app/api/deps.py`, which uses Python 3.14 syntax. The original capture was preserved. After drafting the variants and before committing either one, the forecasts were rebuilt on the same base using Python 3.14.10. The corrected base and both outcomes parsed without syntax errors. The original rankings had identical recall on the corrected outcome labels for this pair.

The predictions, accepted diffs, runtime pins, logs, and scored signed edge changes are under `.pilot/python-only-transfer/action-direction-pair`. The [capture and score runner](../../fixtures/verify_action_direction.py) verifies the forecast and acceptance checksums, direct ancestry, post-capture commit time, and base graph identity. The [acceptance harness](../../fixtures/fastapi_lookup_acceptance.py) is shared across all three snapshots.

This is one controlled pair. Both plans deliberately specify actions with different expected directions. A fresh set of independently authored plans can test whether the directional rule anticipates effects the author did not already describe. Retain graph distance and the reverse-direction control for that comparison.

### First scored external request

On 29 November 2026, the intake checked 13 public issue timelines and reviewed the relevant original posts and comments for existing implementations. The admitted task is the single Click checklist item to rename `convert_type` to `_convert_type`. Its timeline links a downstream pip-tools compatibility PR for a different item. The screen found no linked implementation of the converter rename. [Click request](https://github.com/pallets/click/issues/3847) · [Downstream PR](https://github.com/pypa/pip-tools/pull/2475)

The benchmark pinned Click `08b803cf32ceb2ae6a772c62d5da42757a897d44` and forecast from `src/click/types.py`. Capture sealed the original issue snapshot, the base graph, the acceptance protocol, and three path rankings. The explicit rename rule read each existing relationship incident to `convert_type` and predicted its removal and replacement with the renamed endpoint. It predicted review locations from the same base facts. The benchmark then implemented the request locally in a direct child of the pinned commit. The option, prompt, and converter tests passed on both snapshots with 745 passed and five skipped each. The separate CLI probe passed on both and confirmed the new private name in the candidate.

| Measurement | Result |
| --- | --- |
| Raw signed graph edits in the runtime index | 16, comprising eight added calls and eight removed calls |
| Affected modules outside the anchor | `core.py` and `termui.py` |
| Recall at five before accounting for the rename | Distance 2/2, action direction 2/2, reverse direction 1/2 |
| Explicit rename rule | Predicted all 16 edits and identified both caller modules using two review slots |
| Residual effects after subtracting the rename | Zero edits and zero affected modules |

This case has two different evaluation outcomes. It is a positive control for estimating the expected review scope of an explicit rename. It is a stationary example for the forecast of unexplained effects. Residual recall at five is undefined for this case. Keep it in the residual-movement denominator and use external cases with residual movers to compare residual ranking models. [Capture and scoring runner](../../fixtures/verify_external_rename.py) · [Common acceptance probe](../../fixtures/click_rename_acceptance.py)

## Reuse and caller review for an LLM

The first Stage 06 replay asks a model to choose an existing helper and name callers it would inspect if the helper's interface changed. It uses three controlled capability requests each from the pinned FastAPI Template and Click snapshots. The six reference helpers passed behavior checks on those snapshots. The acceptance checks exercise SQLite lookups and persistence, password-reset token verification, and Click's terminal output, stdin wrapper, and help summary.

Source retrieval ranks module-level functions by token similarity over the path, name, signature, documentation, and a short implementation excerpt. The graph reranker adds evidence of an existing call from the proposed anchor and distance in the base dependency graph. Both model arms see the same union of the two top-five lists and the same file choices in the same order. The graph arm receives the additional path distance and up to two source-located caller examples per candidate. The model picks a candidate, chooses an action, and nominates up to two caller files. The grader checks the helper against the registered behavior tests and the nominated callers against the indexed cross-file call edges.

The paired runs reuse the stored trials, the local Qwen2.5 0.5B model, and the same context and generation limits. The graph input can use more of the common context limit. The display-order diagnostic reverses the candidate cards while leaving IDs, permitted outputs, and the evidence for each candidate fixed. [Replay runner](../../fixtures/replay_reuse_reasoning.py) · [Helper behavior checks](../../fixtures/reuse_acceptance.py)

| Measurement | Source only | Graph assisted |
| --- | ---: | ---: |
| Correct helper retrieved in the top five | 6/6 | 6/6 |
| Mean reciprocal rank across the six tasks | 0.681 | 0.708 |
| Correct reuse choice, original display order | 2/6 | 2/6 |
| Correct reuse choice, reversed display order | 1/6 | 1/6 |
| Verified caller suggestions, original / reversed order | 4 / 4 | 5 / 4 |
| Caller suggestions without a confirming edge, original / reversed order | 7 / 7 | 7 / 8 |

The local model picked the first displayed candidate in **all 24 responses**. Reversing the cards changed its choice on every task in both arms, even though the IDs stayed fixed. This demonstrates position sensitivity in the tested local model and prompt. The caller totals count proposed paths against the reference helper's indexed caller set, so they can include coincidences on tasks where the helper recommendation was wrong.

On the email lookup task, the reference helper and the graph-assisted caller list were both correct in the original display order. The graph arm listed the login and users routes, which both call the helper in the pinned base. The source-only arm listed the login route and the helper's own module. This is an example of an evidence improvement under one display order. The aggregate selection result is unchanged.

The pilot verifies retrieval and helper behavior and exposes the need to validate candidate-order stability before assessing agent decisions. It measures recommendation quality from a fixed pool of candidates. Generated patches and their review cost require a separate outcome test. The frozen trials, prompts, model digest, and per-case outputs are in `.pilot/python-only-transfer/reuse-reasoning`.

### Contract screening and the first reuse patch comparison

Freeze a concrete invocation for each of the six reuse tasks. The contract gate checks whether the caller's positional and named arguments bind to the candidate signature. It records cases where a named argument is accepted only through `**kwargs`. Signature binding checks the mechanics of the proposed call. Return values, behavior, and whether a variadic option is meaningful still require evidence.

The gate retained eight of 35 candidates and kept all six reference helpers. Four tasks had a single compatible candidate. The other two retained candidates with the same usable call shape. A runtime probe against the pinned Click snapshot confirmed why they remain ambiguous under this gate. `open_stream` returns a tuple where the task requires a context manager, and `help_option` returns a decorator where the short-help task needs a string.

| Candidate order | Unfiltered reuse choices | Contract-screened reuse choices |
| --- | ---: | ---: |
| Original order | 2/6 | 5/6 |
| Reversed order | 1/6 | 5/6 |

The source-only and graph-assisted arms gave the same tallies. The same local model still chose the first displayed candidate in every screened prompt. Each order got one of the two ambiguous tasks wrong, and those were different tasks. The improvement is attributable to the structured invocation check on this sample of six controlled requests.

The patch comparison used both recorded choices for FastAPI item creation. The two direct-child commits started at `f8c6c147b12bb1c4d3253cc1b06f8b5ef81b10dd`. A fixed patch recipe replaced the inline persistence body of `POST /api/v1/items/` with a call to the selected candidate. It supplied the same session, body, and owner UUID in each variant. The common in-process test exercised the actual route with SQLite and a synthetic current user.

| Candidate choice | Endpoint result | Signed graph edits |
| --- | --- | ---: |
| Unfiltered route handler | `TypeError` on the `owner_id` argument and zero items written | 2 |
| Screened CRUD helper | HTTP 200 and one item persisted with the expected owner and title | 3 |

The successful patch replaced four duplicated inline persistence operations with the existing helper. The graph recorded an import and call to `crud.py` and removal of a direct model-use edge. Both variants changed one source file. The failed variant had lower graph churn, which makes acceptance a prerequisite for comparing architectural cost. This is a controlled patch from recorded helper selections, with a fixed transformation recipe shared by both variants.

The gate, both order diagnostics, the patch plan, and the SQLite acceptance logs are under `.pilot/python-only-transfer/reuse-contract`. [Signature binding](../../jepa_git/reuse_contract.py) · [Paired patch runner](../../fixtures/verify_reuse_item_patch.py)
