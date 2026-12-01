# Mixed repository benchmark

The dataset has 200 held-out first-parent commits each from [Linux](https://github.com/torvalds/linux), [Cataclysm: Bright Nights](https://github.com/cataclysmbn/Cataclysm-BN), [Cataclysm: Dark Days Ahead](https://github.com/CleverRaven/Cataclysm-DDA), [FOnline](https://github.com/cvet/fonline), and [KIAUH](https://github.com/dw-0/kiauh).

## Dataset protocol

Each repository has a recorded tip, source scope, and chronological cutoff. We sample 200 from the 240 newest commits that touch the selected scope using seed 42. The preceding 160 scope-touching commits form the training period. Intervening first-parent snapshots remain in the timeline to keep temporal features aligned with real commit gaps. We select cases by Git paths before extracting or scoring graph changes. Each test case records its actual first parent.

The exact scopes and SHAs are in `dataset-manifest.json`. Linux covers selected kernel subsystems, the Cataclysm indexes cover selected game code and tests, FOnline covers engine source and documentation, and KIAUH uses the full tree. The compact indexes retain node and edge evidence from the existing extractors. They reuse a stored graph when a commit leaves the scoped tree unchanged. Exact blob matches preserve identities for unambiguous moves within the scope. Other moves can appear as deletions and additions.

## Evaluation

Each model fits separately on the earlier history of its own repository. Each repository has a fixed e-means map fitted at its cutoff. The test request is represented by the recorded commit subject. All methods see the same test commits and are evaluated on the same observed graph edits. Group identifiers belong to their own repositories.

The group and size scores use the commits that changed indexed graph facts. The dataset retains the stationary cases and their forecasts. C/C++ and Python receive syntax-level graph extraction. KIAUH's Bash files receive file and containment facts in the exact graph, and the published retrieval adapters index Bash function bodies. This limits what the graph target can detect in Bash-only edits. The published impact methods produce ranked locations. Their joint impact scores use the ridge forecast for total size and compare allocation across groups.

Pooled accuracy gives each moving commit equal weight. Mean repository accuracy gives each repository equal weight. Total size error is measured in the number of changed graph facts, so larger graphs and broad edits can dominate the pooled mean.

## How to read the group scores

All 81 graph-moving Cataclysm-DDA commits had the same leading group under the frozen map. In FOnline, the largest group led in 92 of 98 cases. Group-share error and size error help differentiate methods in these repositories.

KIAUH's training cutoff precedes its Bash-to-Python rewrite. The outside-map group led in 54 of 73 graph-moving tests. The occupancy ridge forecast selected it in none of those cases. That portion of the cohort measures how the frozen maps handle newly appearing parts of a project.

## Results

All 15 prediction variants ran on all 1,000 cases. Of these, 465 changed the indexed graph and contribute to the group and size metrics. The remaining 535 touched the indexed files while leaving the extracted graph fixed.

| Repository | Held-out cases | Graph movers | Occupancy ridge hits | Text-neighbor hits |
| --- | ---: | ---: | ---: | ---: |
| Linux | 200 | 130 | 104 | 117 |
| Bright Nights | 200 | 83 | 54 | 53 |
| Cataclysm-DDA | 200 | 81 | 81 | 81 |
| FOnline | 200 | 98 | 92 | 92 |
| KIAUH | 200 | 73 | 9 | 11 |
| **Total** | **1,000** | **465** | **340** | **354** |

| Predictor | Leading group hits | Mean repository accuracy | Group-share error | Mean size error in graph facts |
| --- | ---: | ---: | ---: | ---: |
| Historical average | 316 / 465 | 66.56% | 0.3638 | 130.27 |
| Occupancy ridge | 340 / 465 | 70.25% | 0.3068 | 130.20 |
| Group-motion ridge | 340 / 465 | 70.25% | 0.3082 | 129.79 |
| Text nearest neighbors | 354 / 465 | 72.56% | 0.2508 | 127.28 |
| Graph-feature nearest neighbors | 347 / 465 | 71.57% | 0.2594 | 130.69 |
| Random forest | 328 / 465 | 68.41% | 0.3553 | 129.86 |
| ImpactMiner retrieval and history | 323 / 465 | 67.41% | 0.3313 | — |
| Seeded ROSE | 329 / 465 | 68.59% | 0.3012 | — |
| Jimpa file retrieval | 353 / 465 | 72.13% | 0.2433 | — |

Text retrieval gained 13 leading-group hits over occupancy ridge on Linux and two on KIAUH, and lost one on Bright Nights. Jimpa produced the lowest mean group-share error. The totals for occupancy and group-motion ridge were equal, and the latter's share error was slightly higher. On the sensitivity check that omits the three largest movements in each repository, text retrieval scored 346 of 450 leading groups and Jimpa scored 345. Size MAE was 67.92 for text retrieval and 69.68 for occupancy ridge.

## Reproduce

The pilot directory contains the pinned Git repositories, per-repository manifests, graph indexes, and predictions. The published ports use Tree-sitter C/C++ and Bash, Python AST, NumPy, scikit-learn, and NLTK. The Bash grammar uses the workspace-local installation of version 0.25.1. With the clones and parser packages available, run each repository below and then aggregate the reports. [Tree-sitter Bash package](https://pypi.org/project/tree-sitter-bash/0.25.1/)

```powershell
$env:PYTHONPATH = '.pilot/native-packages;.pilot/mixed-1000/packages;.'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$repos = 'linux', 'cataclysm-bn', 'cataclysm-dda', 'fonline', 'kiauh'
foreach ($repo in $repos) {
    python -u .pilot/mixed-1000/dataset.py $repo
    python -u .pilot/mixed-1000/benchmark.py $repo
}
python .pilot/mixed-1000/benchmark.py summary
python .pilot/mixed-1000/plot.py
```

The aggregate produces `cases.jsonl` with one record per test case, `dataset-manifest.json` with the five pinned sample definitions, and `summary.json` with pooled and per-repository metrics.
