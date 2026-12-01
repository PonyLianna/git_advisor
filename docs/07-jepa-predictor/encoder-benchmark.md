# Learned JEPA encoder on the mixed repository benchmark

This replay compares a learned temporal encoder with the fixed 256-dimensional motif vector. It uses the same 1,000 held-out commits, exact graph targets, and repository group maps as the mixed benchmark. Each repository has 160 earlier, scope-touching transitions for encoder training. The impact readout fits on the earlier transitions with exact graph movement, using the same ridge fit and group and size targets as the existing occupancy forecast. [Mixed benchmark protocol](../project-space/mixed-benchmark.md)

## Model and controls

The online encoder sees a partially masked parent motif vector. A predictor conditions on the change description and action tag when supplied. It estimates the latent representation of the observed successor motif vector. The target encoder follows an exponential moving average of the online encoder. Gradients stop at the target. The variance and covariance terms encourage use of multiple coordinates. This is a repository-motif adaptation of the joint-embedding predictive objective. [I-JEPA paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf) · [VICReg paper](https://openreview.net/pdf?id=iWpcWZ8phD)

Once pretraining ends, the group readout receives the online encoder's **parent** representation. The group map, occupancy features, ridge penalty, change-description features where allowed, and edit targets are shared across representations. The experiment compares raw motifs, standardized motifs, PCA, a randomly initialized frozen encoder, a static encoder trained with the parent as its target, and the temporal JEPA encoder. The static and temporal encoders use the same architecture and three fixed seeds.

The initial encoder's training effective rank was close to one despite a nominal width of 16 coordinates. A follow-up uses a 32-component PCA whitening transform fit on training states, a stronger variance target, and an off-diagonal correlation penalty. The follow-up retains a same-dimensional frozen PCA control. Its preprocessing and regularization choices were checked using training effective rank. Because these are previously studied holdouts, the follow-up is exploratory.

## Leakage checks

- Each training revision is at or before its repository cutoff. A held-out forecast uses the actual parent graph and forecasts are generated before the scoring stage loads the held-out successor vectors and graph-diff targets.
- The text-enabled model uses recorded commit subjects as change descriptions. A second arm removes the entire text and action block during both pretraining and readout. This controls for descriptions written after a change was implemented.
- The novel-parent subset includes moving cases whose exact raw motif vector never appeared as either endpoint of a training transition. Exact motif novelty is a limited check because nearby motifs and repeated architectural patterns can still occur.
- The unchanged fixed encoder and its text-enabled forecasts must reproduce the archived baseline per commit. The group metrics use the same 465 graph-moving test cases as the original benchmark.

## Results

| Representation | Leading-group hits with text | Group-share error with text | Size MAE with text | Leading-group hits with no text or tags |
| --- | ---: | ---: | ---: | ---: |
| Fixed motifs | 340 / 465 | 0.3068 | 130.20 | 316 / 465 |
| Initial temporal JEPA | 339 / 465 | 0.3103 | 130.68 | 316 / 465 |
| Whitened PCA | 337 / 465 | 0.3302 | 132.15 | 284 / 465 |
| Regularized static encoder | 337.3 / 465 | 0.3319 | 137.91 | 284.7 / 465 |
| Regularized temporal JEPA | 337.3 / 465 | 0.3320 | 137.88 | 284.3 / 465 |

The learned results are averages across the three fixed initializations. Regularized JEPA scored 338, 335, and 339 leading-group hits with text. The corresponding static encoder scored the same number of hits on each seed. Regularized JEPA's no-text group-share error was 0.3893 versus 0.3637 for fixed motifs, with size MAEs of 139.19 and 130.25.

Of the 465 graph movers, 458 used a parent motif vector absent from the encoder's training pairs. On those cases, the no-text fixed baseline scored 309 hits and regularized temporal JEPA averaged 278.3. In the KIAUH audit, replacing all held-out text and action features with random values left every no-text forecast exactly unchanged.

The regularized encoder had a training effective rank of about 8 to 10 in Linux, the two Cataclysm repositories, and FOnline. KIAUH remained near rank 2.2. On commits with motif movement, predicting the future latent vector had higher mean squared error than carrying the parent latent vector forward for all three seeds in both variants. Persistence and temporal prediction in this check use the same target encoder. The experiment found no forecasting lift from the learned temporal encoder on this cohort.

## Reproduce

```powershell
$env:PYTHONPATH = '.'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$repos = 'linux', 'cataclysm-bn', 'cataclysm-dda', 'fonline', 'kiauh'
foreach ($repo in $repos) {
    python .pilot/mixed-1000/jepa_features.py $repo
    python .pilot/mixed-1000/benchmark_jepa_encoder.py $repo
    python .pilot/mixed-1000/benchmark_jepa_encoder.py $repo --regularized
}
python .pilot/mixed-1000/benchmark_jepa_encoder.py summary
python .pilot/mixed-1000/benchmark_jepa_encoder.py summary --regularized
```

Results and the separated training, context, and scoring arrays are stored under `.pilot/mixed-1000/jepa-encoder`.
