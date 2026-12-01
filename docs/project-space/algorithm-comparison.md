# Comparing change-impact predictors

The group forecast predicts the region most affected by a proposed change, the distribution of graph edits across groups, and the total number of graph edits. The current predictor learns these targets with ridge regression on fixed motifs, change text and type, and e-means group occupancy.

The [published-method replay](published-impact-replay.md) implements ImpactMiner's retrieval and history modes, ROSE's file-level rules, and Jimpa's historical-text file ranking on the same Cataclysm cases.

## Related systems

| Published approach | Input and result | Relationship to this project |
| --- | --- | --- |
| ROSE | Starts from a known edit and uses version-history co-change rules to recommend additional files or code entities. | A comparison for propagation from confirmed anchors. Its benchmark gives it an initial edit. [Zimmermann et al.](https://users.ece.utexas.edu/~perry/education/382v-s08/papers/zimmermann.pdf) |
| ImpactMiner | Combines a text request with source text, co-change history, and execution traces when available to estimate affected Java methods. | A direct comparison for impact localization from a request. A follow-up could group its ranked method predictions in the fixed e-means map. [Dit et al.](https://www.cs.wm.edu/~dposhyvanyk/pubs/ImpactMiner_ICSE%2714_CRC.pdf) |
| LocAgent | Builds a heterogeneous code graph and uses an LLM to find relevant files, classes, and functions from an issue. | A comparison for the LLM localization component. Its output is ranked source locations. [Chen et al.](https://aclanthology.org/2025.acl-long.426/) |
| Cross-pipeline code impact analysis | Starts from a pull request and uses telemetry, a dependency graph, embeddings, and an LLM to estimate cross-service impact. | The closest overlap in ingredients. Its analysis can use the proposed diff and runtime traces. [IEEE conference paper](https://ieeexplore.ieee.org/abstract/document/11280467) |
| Temporal Graph Networks | Learn time-dependent graph representations from event streams and can score future links. | A candidate for a learned temporal encoder. Intent conditioning and a group-and-size prediction head would be specific to this project. [Rossi et al.](https://arxiv.org/abs/2006.10637) |

## Same-case benchmark

The pilot adds three alternatives to the existing group-motion report. Both nearest-neighbor methods take a cosine-similarity-weighted average of up to five earlier targets. The text variant uses TF-IDF on commit subjects and falls back to the training mean when there is no shared vocabulary. The graph variant uses the same motif, occupancy, and action features as the ridge baseline. A multi-output random forest uses those same inputs with 256 trees, a minimum leaf size of three, and seed 17.

All methods use the same frozen training cutoff, groups, archived test commits, and target definitions. We score the leading group, total variation in predicted group shares, and mean absolute error in total changed facts. Scores apply to held-out commits with exact graph movement. Commit subjects stand in for the pre-implementation request. The published systems above use their own inputs and tasks. The local numbers are from the three simpler alternative predictors.

### Cataclysm Bright Nights

The training cutoff includes 24 moving commits. Of the 500 held-out cases, 60 had movement in the indexed graph and contribute to these scores.

| Method | Leading group hits | Group-share error | Size MAE in changed facts |
| --- | ---: | ---: | ---: |
| Historical average | 31 / 60 | 0.5471 | 102.54 |
| Ridge with motifs, action, and group occupancy | 32 / 60 | 0.5014 | 66.82 |
| Ridge with all motion features | 33 / 60 | 0.5117 | 84.59 |
| Text nearest neighbors | 34 / 60 | 0.4472 | 66.76 |
| Graph-feature nearest neighbors | 29 / 60 | 0.5360 | 104.86 |
| Random forest | 32 / 60 | 0.5439 | 108.78 |

The text model fixed four leading-group misses by the occupancy ridge model and missed two of its hits. On the 30 commits where both found the correct leading group, their size MAEs were 8.81 and 11.40 facts, respectively. In a separate sensitivity check that omitted the three largest graph diffs, text retrieval still scored more leading-group hits, 33 versus 31. Its size MAE was 39.66 facts, compared with 16.86 for occupancy ridge. This check excludes two C++ style rewrites that affected extracted identities and a directory reorganization.

### Other repositories

On FastAPI, text retrieval and occupancy ridge each scored 17 of 23 leading groups. Text retrieval had slightly lower share error, 0.3864 versus 0.3939, and higher size MAE, 78.96 versus 44.15. Graph-feature retrieval and random forest had size MAEs of 39.40 and 39.95, respectively. On pythonQEPest `experimental`, occupancy ridge, text retrieval, and random forest each scored 2 of 7 leading groups. Occupancy ridge had the lowest share error of those three, 0.5104. The historical average had the lowest size MAE among the methods in the table, 42.32.

## Reproduce

The pilot uses NumPy and scikit-learn 1.9.1. It reconstructs the archived group map and graph targets from each SQLite index, checks that they match, and saves the new per-case forecasts alongside the archived ones. The JSON includes the earlier commits retrieved by the nearest-neighbor models and size comparisons on commits with a correctly predicted leading group.

```powershell
$env:PYTHONPATH = '.'
python .pilot/cataclysm-500/benchmark_alternatives.py .pilot/cataclysm-500/history.sqlite .pilot/cataclysm-500/group-motion-ablation.json .pilot/cataclysm-500/alternative-model-benchmark.json
python .pilot/cataclysm-500/benchmark_alternatives.py .pilot/fastapi-scale.sqlite .pilot/fastapi-group-motion-ablation.json .pilot/fastapi-alternative-model-benchmark.json
python .pilot/cataclysm-500/benchmark_alternatives.py .pilot/pythonqepest-experimental.sqlite .pilot/pythonqepest-group-motion-ablation.json .pilot/pythonqepest-alternative-model-benchmark.json
```
