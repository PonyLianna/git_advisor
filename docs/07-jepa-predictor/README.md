# Step 7 · JEPA-style training and evaluation

The predictor uses the frozen typed graph encoder and learns a one-step residual from the current embedding and a proposed action. The viewer shows this forecast alongside each candidate's historical evidence. Available outputs include the predicted after-state vector, the direction's alignment with the declared plan, and ranked links to existing graph entities. Model scores are advisory.

The [ordered-history experiment](temporal-forecast.md) compares a learned temporal encoder with persistence, ridge controls, and shuffled commit history at one, five, and 20 commits.

The [local action experiment](local-action-jepa.md) tests whether a JEPA auxiliary loss improves signed relationship-type forecasts given a proposed change and its local graph context.

The [next study](cross-repository-study.md) tests collateral relationship forecasts on held-out repository families in FastAPI, Linux, and Cataclysm.

The [cross-file reuse benchmark](reuse-retrieval-benchmark.md) compares the Reuse Planner with lexical, graph-ranking, and historical co-change controls on Flask, HTTPX, and pytest.

The [signed dependency experiment](signed-module-impact.md) compares a richer directed neighborhood, signed edge supervision, and a matched temporal JEPA objective on the held-out module-impact benchmark.

The [six-experiment research roadmap](research-roadmap.md) incorporates the forecast and LLM results, adds diagnostics on forecast direction and candidate coverage, and defines the next acceptance tests.

## Run the predictor

In the viewer, open **Place a feature**, select **Train predictor**, then compare the candidate locations. Viewer training uses the current timeline through the selected base commit and its commit subjects. Open **Predictor holdout results** for the comparison and **Advisory forecast** on a placement to inspect its attachments.

The CLI accepts structured historical actions and labeled evaluation plans as well. Use the [controlled fixture](../../README.md#run-the-controlled-example) to try the commands.

```powershell
python -m pip install -r requirements-jepa.txt
python -m jepa_git --db .pilot/fixture.sqlite train-jepa
python -m jepa_git --db .pilot/fixture.sqlite forecast fixtures/placement-proposal.json
```

By default the artifact is saved beside its SQLite index as `<name>.jepa.npz`. `--model` selects a different path. Model files contain NumPy weights and JSON metadata. A forecast verifies the timeline's first revision, extractor version, and index paths. It also checks that the base is at or after the training cutoff. Training reserves the latest quarter of available transitions by default. Override this with `--holdout`, and set the source window with `--scope` and `--through`.

## Training and controls

The dataset pairs each indexed revision with its actual first parent, including the same preselected graph scope on both sides. Target residuals come from their frozen embeddings. The action-conditioned ridge predictor sees the before-state vector, action label, intent tokens, and structured inputs where available. It learns a second set of targets for typed incoming and outgoing attachments involving newly added nodes. Inferred links are ranked against entities present in the before-graph. Supplied links appear with declared provenance.

The chronological holdout compares no change, state-only regression, tag-only regression, nearest historical retrieval, and action shuffling within the same tag and area when a shuffle is possible. The report gives delta RMSE for the whole holdout and for nonzero deltas, plus recall@5 for transitions with inferred attachments. Recall coverage shows how many observed links belong to relation types represented in training.

Commit subjects are retrospective proxies. Forecasts from subject-only training share the same latent prediction across placements with the same intent and action label. Candidate-specific latent signals require structured actions in the training partition. Use `--plans actions.json` with an array of records shaped like this.

```json
{
  "revision": "<observed commit SHA>",
  "intent": "Fetch customers from the CRM source",
  "component_type": "CRM connector",
  "kind": "function",
  "action": "feat",
  "anchor": "backend/app/service.py::sync_customer",
  "dependencies": [{"target": "backend/app/repository.py::save_customer", "relation": "CALLS"}]
}
```

The commit binds the action to its observed outcome. Anchor and dependency inputs resolve against the parent snapshot. Reserve independently written alternatives for `--plan-eval cases.json`. Each case contains `revision` for its base, `proposal` in the [placement format](../06-placement-baseline/README.md#proposal), and `acceptable` as a list of exact candidate names from that proposal. Cases must precede an observed transition in the holdout period. This compares top-1 acceptability between historical placement and forecast alignment, with ties and missing scores reported separately.

## Real-feature placement replay

`benchmark-plans` replays eight pinned feature cases from FastAPI, Linux LED drivers, and FOnline. It distinguishes candidate ranking from after-state prediction and reports whether the predicted delta changes across placements. Historical placement led this initial retrospective suite with seven recorded locations recovered. [Feature cases, commands, and results](../../fixtures/feature-cases/README.md)

The expanded [Linux kernel evaluation](linux-kernel.md) covers separate LED driver and KUnit tooling histories. It records seven more placement cases, compares three-fold and one-step latent forecasts, and identifies structural edits with identical vectors.

## FastAPI pilot result

The verified 104-commit run used 77 training and 26 held-out transitions. All actions in this run came from commit subjects. Three held-out transitions changed the graph embedding and one had attachment targets.

| Baseline or predictor | Holdout delta RMSE | Nonzero delta RMSE | Attachment recall@5 |
| --- | ---: | ---: | ---: |
| Action-conditioned | 0.3543 | 1.0357 | 0.000 |
| No change | 0.3552 | 1.0458 | 0.000 |
| State only | 0.3546 | 1.0426 | 0.000 |
| Tag only | 0.3559 | 1.0421 | 0.000 |
| Shuffled actions | 0.3615 | 1.0568 | 0.000 |
| Historical retrieval | 0.3657 | 1.0078 | 0.000 |

Retrieval had the lowest error on the changed cases, and the one attachment case gave zero recall for every method. The pilot provides a working evaluation path. Real plan-ranking measurement still needs labeled alternatives and more varied structural transitions.

## Expanding-window backtest

The follow-up benchmark selected all 270 available first-parent commits through the FastAPI template's `0.7.0` tag, indexing `backend/app` and `frontend/src`. It used commit subjects, a fixed penalty of 1, and consecutive 54-transition holdouts. Training expanded from 107 to 161 to 215 transitions. Each prediction used its actual parent graph. Each test transition was scored once.

```powershell
python -m jepa_git --db .pilot/fastapi-benchmark.sqlite index .pilot/fastapi-template.git --ref 0.7.0 --limit 270 --path backend/app --path frontend/src
python -m jepa_git --db .pilot/fastapi-benchmark.sqlite benchmark-jepa > .pilot/fastapi-benchmark.json
```

| Method | RMSE over 162 holdout transitions | RMSE over 19 nonzero steps | Attachment recall@5 over 10 cases |
| --- | ---: | ---: | ---: |
| No change | **3.4898** | 10.1901 | 0.0000 |
| Historical retrieval | 3.4906 | 10.1902 | 0.0500 |
| State only | 3.4935 | **10.1885** | 0.0899 |
| Tag only | 3.4988 | 10.1897 | **0.1399** |
| Action-conditioned | 3.6877 | 10.2967 | 0.0999 |
| Shuffled actions | 3.6975 | 10.5419 | **0.1399** |

The action-conditioned model improved on no change on 3 of 19 nonzero steps. With the base graph held fixed, the recorded action had lower error in 6 of 17 comparisons with a different earlier action of the same tag. The alternate action had lower error in the other 11. Each alternate came from the fold's training history and had a different observed nonzero delta.

The SDK generator migration (`529a475`) accounted for 99.7% of the no-change control's squared error. As a sensitivity check, removing that event gave RMSE **1.857** for action conditioning and **0.610** for no change on the remaining 18 nonzero steps. The conditioned model also predicted movement on all 143 stationary embeddings, with median RMSE 0.0109. Two of the 21 changes detected in the symbolic graph shared identical before and after vectors. The benchmark favors keeping symbolic placement evidence and simple baselines available while collecting pre-change plan descriptions and independently labeled alternatives.

## Visualizing the embedding trajectories

The viewer fits PCA to the observed embeddings in the selected scope and projects observed states and forecasts onto the same axes. **Embedding space** supports both 3D and 2D views, commit selection, scoped views, and replay of the saved predictor's subject-based holdout. **Plot candidate forecasts** uses the same projection for a current placement proposal. The benchmark command returns coordinates for all its observed states and test forecasts, along with unprojected errors.

The axes reflect variation in the chosen history. In the 270-commit pilot the first two components captured 99.97% of that variation, dominated by the largest structural shift. Use the focused view to inspect smaller movements. Full-space metrics retain all 256 dimensions. PCA is calculated for display after forecasting.

## Learned encoder comparison

See the [learned JEPA encoder benchmark](encoder-benchmark.md) for the mixed-repository comparison and controls with all commit text and action tags removed.

