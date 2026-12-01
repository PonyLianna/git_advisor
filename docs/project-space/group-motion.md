# Group motion across commits

For comparisons with published systems, nearest-neighbor retrieval, and random forests, see [Comparing change-impact predictors](algorithm-comparison.md).

In **3D project space**, choose the scope, depth, and group count, then select **Show group motion**. The commit slider selects a first-parent snapshot. The chart shows full-space distances from the previous snapshot, and the rotatable trail shows the centroid positions in the same three PCA axes. **Save motion JSON** exports the embedding basis, group assignments, projected centroids, membership counts and transfers, and each nonzero full-space displacement vector.

The timeline uses one e-means map, vocabulary, set of IDF weights, and PCA projection. The viewer fits them at the selected revision. The benchmark fits them at its training cutoff. Modules are matched by grouped directory path and documents by indexed file lineage. New entities can inherit a mapped parent group or fall outside the map. The map keeps its group IDs across commits. Directory renames appear as entrances and departures, and membership changes are measured against the same groups throughout the replay. Documents use indexed paths in every snapshot so uneven availability of cached document bodies does not create movement.

| Measure | Meaning |
| --- | --- |
| Group centroid | Distance between the means of all members at consecutive snapshots. It can change as members enter or leave. |
| Retained-member centroid | Distance between means calculated using the same members in both snapshots. |
| Mean individual movement | Average of the retained members' individual displacement lengths. It can be large even when their directions cancel. |
| Entered, left, and transferred | Membership changes. Transfers are reported for retained identities that changed groups. |

A missing distance means there is no comparable pair of centroids or no shared membership for that measure. The trace uses Euclidean distance in the full vectors. The 3D trail can compress or hide movement captured by other directions. The viewer shows a retrospective replay. Each benchmark prediction uses the incoming motion at its parent commit and earlier motion.

## Chronological comparison

The motion variant adds per-group features to the same ridge predictor used by **Predict group**. The added features are three projected components of retained-member displacement, two full-space distances, and entry and exit rates. Each feature has an eight-commit exponential half-life. The motion block is scaled from training cases. Every variant is scored against exact graph fact changes assigned to the same fixed groups. Recorded commit subjects serve as proxies for feature plans.

On Cataclysm: Bright Nights, the comparison used the same 500 frozen cases and the first 400 transitions for fitting, of which 24 had graph movement. Sixty held-out cases had graph movement and contributed to the group and size scores.

| Inputs | Leading group hits | Mean group-share error | Mean absolute size error |
| --- | ---: | ---: | ---: |
| Historical group prior | 31 / 60 | 0.5471 | 102.54 facts |
| Motifs and action | 32 / 60 | 0.5032 | 67.65 facts |
| Motifs, action, and occupancy | 32 / 60 | 0.5014 | 66.82 facts |
| Motifs, action, occupancy, and past motion | 33 / 60 | 0.5117 | 84.59 facts |

The motion features corrected two leading-group forecasts and missed one the occupancy model got right. Removing the three largest cases for a sensitivity check gave size errors of 16.86 and 16.58 facts for occupancy and occupancy plus motion, respectively. Their mean group-share errors were 0.5091 and 0.5158. On pythonQEPest `experimental`, the same comparison went from 2 to 3 leading-group hits out of 7 movers and from 0.5104 to 0.5654 share error. The live group forecast still uses the occupancy model.

The Cataclysm replay also illustrates the value of measuring the two distances separately. The two trailing-return-style commits changed 1,806 and 1,606 exact facts, and their largest group centroid shifts were 0.0165 and 0.0103, respectively. The folder reorganization produced a 0.2368 centroid shift in one group. Members retained by that group shifted 0.0243 together, and two entities entered. These values describe this embedding and scope. Exact graph counts remain sensitive to extractor behavior and path filters.

## Compare one motion feature at a time

Run the benchmark with `--ablation` to compare the occupancy baseline and the full motion model with three additional fits. Each adds only one feature family to the same occupancy baseline.

| Feature family | Added inputs |
| --- | --- |
| Retained-member centroid | Three displacement components in the fixed PCA basis and its length in the full space |
| Individual motion | Mean full-space movement of the retained members |
| Membership turnover | Rates of entry and exit |

The whole-group centroid shown in the viewer is a diagnostic. The centroid fit uses the same set of members on both sides of the commit. All fits use the same training cutoff, e-means assignments, ridge penalty, recorded action input, and exact graph-diff targets. For each held-out successor, the report includes both the observed values and each model's predictions. The model can use motion through the parent commit, and only the scoring stage sees the successor. Compare the errors for each matched commit before interpreting differences in the aggregate.

### Cataclysm comparison

The ablation reproduced the original group predictions, size estimates, and observed outcomes on all 500 cases. Each row below uses the same 60 movers. The last column compares absolute size error with the occupancy baseline commit by commit.

| Inputs added to occupancy | Leading group hits | Mean group-share error | Size MAE, facts | Lower / higher size error |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 32 / 60 | 0.5014 | 66.82 | — |
| Retained-member centroid | 33 / 60 | 0.5039 | 77.84 | 22 / 38 |
| Individual motion | 33 / 60 | 0.5031 | 78.50 | 23 / 37 |
| Membership turnover | 31 / 60 | 0.5163 | 84.79 | 18 / 42 |
| All motion features | 33 / 60 | 0.5117 | 84.59 | 24 / 36 |

As a sensitivity check, omitting the three largest changes gives a size MAE of 16.86 for occupancy, 17.76 with the retained-member centroid, and 16.58 using all motion features. On the complete sample, the full motion model estimated about 198 changed facts for `28a7f40`, the centroid fit estimated 462, and the occupancy model estimated 875. The extracted graph registered 1,606, including the effects of the syntax-style change on symbol identities.

For the FastAPI app index, 23 held-out commits had graph movement. The occupancy baseline and every ablation scored 17 leading-group hits. Size MAE was 44.15 for occupancy, 44.09 with the retained-member centroid, 40.41 with turnover, and 40.47 with all motion features. On pythonQEPest `experimental`, seven held-out commits moved. The retained-member centroid matched the baseline's two hits and reduced size MAE from 45.70 to 43.96. These replays measure accuracy against extracted graph edits at the chosen cutoffs and illustrate variation across repositories.

### Size when the leading group is correct

The Cataclysm comparison uses the predictions saved for the same 500 cases. The size head estimates the total changed graph facts in a commit. The estimate within the leading group is the predicted total multiplied by that group's predicted share.

| Predictor | Correct leading groups | Mean actual total size on its hits | Mean predicted total size on its hits | Total size MAE on its hits |
| --- | ---: | ---: | ---: | ---: |
| Occupancy baseline | 32 / 60 | 54.38 | 28.76 | 47.60 |
| With retained-member centroid | 33 / 60 | 101.39 | 44.37 | 80.24 |
| With all motion features | 33 / 60 | 105.88 | 32.31 | 88.70 |

The models' own hits contain different commits. On the 31 commits where the occupancy and full motion models both found the correct leading group, the observed mean total was 56.00 facts. The baseline and full motion models predicted 27.24 and 25.22 facts on average, with total size MAEs of 46.82 and 46.88. Within those correctly identified groups, the observed mean was 33.61 facts and the models estimated 15.41 and 13.94 on average. The retained-member centroid also shared 32 correct cases with the baseline and scored total size MAEs of 47.01 and 47.60, respectively.

The syntax-style commit `28a7f40` was a group hit for both motion variants and a miss for the occupancy baseline. Its 1,606 exact fact changes raised the mean observed size of the motion models' hit sets.

## Reproduce

```powershell
python -m jepa_git --db .pilot/pythonqepest-experimental.sqlite group-motion --scope pythonQEPest --clusters 5 --vectors --output group-motion.json
python -m jepa_git --db .pilot/pythonqepest-experimental.sqlite benchmark-group-motion --scope pythonQEPest --clusters 5 --output group-motion-benchmark.json
python -m jepa_git --db .pilot/pythonqepest-experimental.sqlite benchmark-group-motion --scope pythonQEPest --clusters 5 --ablation --output group-motion-ablation.json
$env:PYTHONPATH = '.'
python -u .pilot/cataclysm-500/benchmark_motion.py --ablation
python -m jepa_git compare-group-sizes .pilot/cataclysm-500/group-motion-ablation.json --output .pilot/cataclysm-500/leading-group-size-comparison.json
```

The Cataclysm benchmark uses the pinned SQLite index and sample manifest. It saves per-case predictions and measured motion in `group-motion-ablation.json`. The comparison command reads those saved predictions and scores each model on its own hits and on hits shared with the baseline.
