# Forecast impact groups

In **3D project space**, select a scope and number of groups, describe a change, and click **Predict group**. The viewer fits e-means on the base revision’s module and document embeddings. It marks the leading predicted group at the mean 3D position of its members and shows the estimated share of structural movement by group. A recorded successor adds a second marker and the measured shares.

The training targets come from exact graph deltas. A changed node contributes one unit to its group. A changed relationship contributes one unit split evenly between its endpoint groups when they differ. Additions and removals are recorded separately. New facts can contribute to existing groups through their paths. A path beyond the base map contributes to **Outside mapped groups**.

The forecast reuses the JEPA-style ridge learner with fixed encoders. It combines the base motif vector, action description, and exact node and relationship occupancy by group. It estimates the distribution and size of movement conditional on a structural change. The group shares describe proportions of changed facts. **Save group forecast** exports the signed shares, 3D group positions, controls, and the recorded comparison when available. The `llm_review` field contains the pre-change evidence and base revision without the successor.

## Movement probability, size intervals, and planned paths

The **Predict group** panel also reports a hurdle forecast. It estimates the probability of any exact graph movement and assigns the remaining probability to zero changed facts. Its positive-size distribution mixes comparable historical changes with the repository's historical positive sizes. The median of the full distribution is the point estimate for absolute size error. A separate median describes size conditional on movement. The original ridge estimates remain available for comparison.

With enough history, the oldest 60% of transitions fit retrieval. The next 20% fit how much to shrink the raw movement estimate toward historical frequency. The last 20% calibrate the size interval with out-of-interval errors from the frozen predictor. The export records calibration counts, raw and adjusted intervals, and supporting commits. Short histories use an empirical interval. The 90% target is evaluated on future windows because coverage can fall under a project shift. [Split quantile calibration](https://arxiv.org/abs/1905.03222)

Enter planned file paths one per line, pass repeated `--planned-path` flags to `forecast-bubble`, or include `"planned_paths": ["tools/check.py"]` in a prospective request. The viewer and export flag declared paths that fall outside mapped groups at the base revision. Paths excluded by indexing or by the selected scope get a separate status. The flags describe where the plan points and leave the statistical group forecast intact. The prospective report counts flags against outcomes where the outside group actually leads.

### Evaluation on the frozen mixed benchmark

The replay uses the same 1,000 cases, 465 movers, original extractor targets, and retrospective commit subjects. Each calibrated model uses 96 earlier cases for retrieval, 32 for its movement gate, and 32 for its size intervals. Scoring opens the held-out targets after generating forecasts.

| Forecast | Movement Brier ↓ | Size MAE, all cases ↓ | Interval coverage | Mean interval width, facts | Leading-group hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero change | 0.4650 | 63.09 | — | — | — |
| Historical hurdle | 0.2569 | 62.94 | 87.4% | 101.4 | 316 / 465 |
| Uncalibrated hurdle on the same fit window | 0.2569 | 63.06 | 86.8% | 130.8 | 341 / 465 |
| Calibrated hurdle | 0.2532 | 63.07 | 88.6% | 149.6 | 341 / 465 |
| Archived text nearest neighbors | — | — | — | — | 354 / 465 |

The calibrated interval covered 75.5% of moving cases and 28.8% of KIAUH movers. All scored group predictors missed the 54 outside-map leaders when given commit text alone. On four new controlled plans executed in an isolated `pythonQEPest` copy, the declared-path check flagged both outside-map leaders and neither of the other cases. The size intervals covered all four cases with a mean width of 189 facts, compared with observed sizes of 0 to 7 facts. That run verifies the detection and scoring path. Its broad intervals and small cohort limit decisions about predictive accuracy.

```powershell
python -m fixtures.replay_hurdle .pilot/mixed-1000 --output .pilot/mixed-1000/hurdle-report.json
```

### C++ function identity

Native extractor version 2 uses the same function identity for equivalent leading and trailing return declarations outside templates. Parameter and qualifier distinctions remain in the signature, and template declarations retain their trailing return spelling because return-type substitution can distinguish overloads. The earlier benchmarks retain their saved native-v1 targets. In a paired re-extraction using the same Bright Nights scope, the two audited trailing-return refactors fell from 1,806 to 182 exact edits and from 1,606 to 100. These counts measure the extracted graph. Use a separate index to compare extractor versions on a shared commit range. [Native extractor](../../jepa_git/native_graph.py)

## Chronological benchmark

The first 60% of transitions define the map and fit the predictor. The same map and weights are used for the rest of the timeline. The benchmark uses recorded commit subjects as proxies for plans and scores top-group hits only on commits with exact graph movement. It compares historical mean shares, a learner using motifs and action, and the same learner augmented with exact occupancy by e-means group.

| Repository scope | Groups | Moving commits / held out | Frequency hits | Motifs + action hits | With group occupancy hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| pythonQEPest `development` package | 4 | 1 / 30 | 1 | 1 | 1 |
| pythonQEPest `experimental` package | 3 | 7 / 60 | 3 | 3 | 3 |
| FastAPI app index | 4 | 23 / 208 | 9 | 9 | 9 |
| FOnline native index | 2 | 19 / 48 | 18 | 18 | 18 |
| FOnline native index | 4 | 19 / 48 | 11 | 11 | 11 |

All three methods chose the same top group on each scored commit in these runs. Distribution scores differed. For FastAPI, mean total-variation error was **0.645** for frequency, **0.620** for motifs and action, and **0.625** with group occupancy. The two FOnline rows use the same holdout and map depth. The finer partition was harder for all three methods.

## pythonQEPest replay

For the GUI refactor in PR 58, the forecast assigned **84.9%** of movement to group 1. The recorded share was **75.3%** of **81** changed facts. The GUI actions group received **1.8%** in the forecast and **16.0%** in the recorded change. Both controls also ranked group 1 first. The model estimated 123 changed facts from the five earlier transitions with graph movement. [Recorded merge](https://github.com/PonyLianna/pythonQEPest/commit/7ae7e822d25cd0016b7aad87195163f8b1da5c4f)

Changing the description from the GUI refactor to a CLI refactor also produced group 1. With four groups, `gui/elements` and `cli` share that group. With eight groups, those modules occupy groups 3 and 2, respectively. The learner still ranked group 1 for both descriptions, which was also the frequency baseline’s choice. The alternate descriptions test sensitivity at a fixed base. They have no recorded outcomes of their own.

## Reproduce

```powershell
python -m jepa_git --db .pilot/pythonqepest.sqlite benchmark-bubbles --scope pythonQEPest
python -m jepa_git --db .pilot/pythonqepest-experimental.sqlite benchmark-bubbles --scope pythonQEPest
python -m jepa_git --db .pilot/fastapi-scale.sqlite benchmark-bubbles
python -m jepa_git --db .pilot/fonline-scale.sqlite benchmark-bubbles --clusters 4
python -m jepa_git --db .pilot/pythonqepest.sqlite forecast-bubble "Refactor the GUI actions and reorganise the table and window controls" --revision cf91746 --scope pythonQEPest --action refactor --clusters 4 --output group-forecast.json
```
