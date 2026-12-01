# Temporal JEPA with ordered commit history

The deployment criterion for the temporal experiment was an improvement over persistence and a matched parent-only model on the one-commit target without action text. The ordered-history models fell short on this replay. Increasing the effective rank of the encoder also failed to improve the forecast.

## Cohort and forecast-time inputs

The experiment locked **185 previously unselected origins** from Linux, Cataclysm: Bright Nights, Cataclysm: Dark Days Ahead, FOnline, and KIAUH. It used the untouched portion of the existing mixed replay window and required 20 subsequent first-parent commits at every origin. The 1,000 cases previously scored by the mixed benchmark were excluded. This provides reserved cases within an already studied time period. A new release window would supply stronger independent evidence.

Each forecast sees the parent and its previous four first-parent states. It predicts where the graph's motif vector will be after 1, 5, and 20 commits. These are direct forecasts from the same origin. The primary arm supplies no text. A secondary arm supplies the recorded subject of the first commit as a retrospective proxy for a request, with the same input for every learned method.

The within-repository arm fits on earlier commits from the same project. The transfer arm leaves out the target repository and its family, including both Cataclysm forks when either is held out. Each training repository contributes a contiguous earlier prefix available by the earliest target base timestamp. This left 150 eligible test origins from four repositories. KIAUH's earliest reserved origin predates the available source histories. Training outcomes stop at the respective fold cutoff. Forecasts are saved and hashed before the evaluation step opens the held-out successor vectors.

## Models and error units

The shared evaluation space is the signed logarithm of the fixed 256-dimensional motif vector, $s(x)=\operatorname{sgn}(x)\log(1+|x|)$. RMSE measures differences in those coordinates and lower is better. Persistence forecasts zero displacement. Additional baselines extrapolate the latest or mean displacement or fit ridge regression from the same inputs.

The JEPA experiment encodes each state into 16 dimensions. A residual predictor sees the parent embedding and up to four encoded displacements. It predicts a target embedding for each horizon. The target encoder follows the online encoder with an exponential moving average. During training the same 20% coordinate mask applies across each context window, and variance and correlation penalties encourage a spread of latent coordinates. A ridge decoder fitted on training deltas maps the predicted latent displacement back into the shared motif coordinates. This makes persistence and the learned models comparable on the same target. [I-JEPA](https://arxiv.org/abs/2301.08243) · [Video feature-prediction precedent](https://arxiv.org/abs/2404.08471)

The parent-only control zeros the history input. The shuffled control preserves each origin's observed displacements and permutes their order within that window. The learned controls share architecture, feature dimensions, seeds, and training budget. The report averages seed losses within each case and uses paired time-block intervals within each repository. The intervals describe uncertainty on this small set of repository histories.

## Reserved-case results

All-case signed-log motif RMSE in the primary arm without text.

| Scope | Horizon | Persistence | Parent-only ridge | Ordered ridge | Ordered JEPA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Within repository | 1 | **0.00290** | 0.00380 | 0.00380 | 0.02998 |
| Within repository | 5 | **0.08660** | 0.08734 | 0.08734 | 0.09164 |
| Within repository | 20 | **0.13618** | 0.14337 | 0.14337 | 0.14430 |
| Repository-family transfer | 1 | **0.00263** | 0.00343 | 0.00343 | 0.00563 |
| Repository-family transfer | 5 | **0.00283** | 0.00612 | 0.00612 | 0.00571 |
| Repository-family transfer | 20 | 0.02584 | 0.03393 | 0.03394 | **0.02545** |

The within-repository one-step comparison included 83 motif movers. On those cases, persistence scored 0.00434 RMSE and ordered JEPA scored 0.03221. One-step all-case RMSE for parent-only JEPA was 0.02996 and for shuffled JEPA was 0.03048. Paired error intervals comparing ordering with either learned control included zero. At 20 commits in transfer, the small apparent gain over persistence also had a paired MSE interval that included zero. Shuffled and ordered JEPA had nearly identical error at that horizon.

At 84 of the 185 origins, the four observed incoming motif displacements were all zero. Restricting the one-commit comparison to the 101 origins with recent motion still favored persistence in each repository. Adding the recorded subject left one-commit JEPA worse than persistence in both regimes.

### Whitening and rank sensitivity

The primary within-repository encoders had effective ranks around 1.0–1.12 when averaged by repository across the ordered model's three seeds. An exploratory replay applied training-only 32-component whitening, a stronger variance floor, and a stronger correlation penalty. Effective rank increased to 1.8–8.0 across repositories, while one-commit RMSE rose to 1.52856 within repositories and 0.08013 in transfer. The original and whitened encoders both lost to persistence in their own latent coordinates on one-commit movers in every no-text fold and seed.

Whitened parent vectors were far outside the fitted training range. Across within-repository folds, the 95th-percentile training distance from the whitened center ranged from 2.83 to 4.67. The corresponding held-out distances ranged from 119 to 4,791. This diagnostic shows how strongly these held-out inputs extrapolated in that representation. The replay changed both whitening and regularization together, so the effect of each rests on a separate ablation.

### Replay with plans captured before implementation

The six alternatives from the earlier `pythonQEPest` paired pilot supply pre-implementation plan inputs. The replay checked their original forecast and decision checksums and kept the candidate outcomes separate until predictions were saved. Three alternatives changed the motif vector and three left it fixed. All six share one base, and the model forecasts were generated during this replay from those archived plans. The within-project fit had 24 eligible earlier bases and the transfer fit had 733. Persistence had one-step RMSE of 0.00929. Ordered JEPA with the original plan text scored 0.12467 within the project and 0.01700 in transfer. This pilot checks the pre-change action path on a common base. The reserved repository cohort supplies the test of history across many bases.

## Learning the displacement directly

The original head predicts an after-state anchored to the online parent embedding. The decoder calculates a displacement from the EMA parent. The difference between those two parent encodings can contribute to a predicted move even when the head emits zero. The residual-target variant instead learns $E_{\mathrm{EMA}}(x_{t+h})-E_{\mathrm{EMA}}(x_t)$ from two endpoints encoded in the same pass. The decoder takes the predicted residual directly. Its zero output is exactly the persistence forecast in motif coordinates.

This diagnostic reused the 185 reserved cases, seeds, fit windows, and controls from the original experiment. It changed the prediction objective and its corresponding decoder input. Whitening was disabled in both arms. All forecasts were saved and hashed before scoring loaded successor vectors.

| One-commit RMSE without text | Persistence | Original ordered JEPA | Residual-target ordered JEPA |
| --- | ---: | ---: | ---: |
| Within repository, all 185 cases | **0.00290** | 0.02998 | 0.00490 |
| Within repository, 102 stationary cases | **0** | 0.02804 | 0.00373 |
| Repository-family transfer, 150 cases | **0.002630** | 0.005634 | 0.002632 |

The direct residual reduced the original model's one-commit RMSE by about 84% within repositories. Persistence still had lower error. The median cosine between the three-seed residual ensemble and the realized displacement was −0.087 on the 83 within-repository movers. It pointed in the correct half-space on 19 of those cases. Fitting one uniform shrinkage factor with hindsight chose zero on this fold. That is a diagnostic of weak directional alignment, with no test-time fitting in the reported forecast. The reuse of the same cohorts makes this an architectural ablation. A new cohort would be needed to estimate promotion performance.

```powershell
python -m fixtures.replay_temporal .pilot/mixed-1000 --residual-target --output .pilot/temporal-residual-replay
```

### Experiments that change the source of predictive signal

1. **Condition local JEPA on a proposed action.** Use declared paths and symbols to select a pre-change neighborhood around the candidate. For a new connector, it could cover the existing service, API contract, and persistence interfaces. Predict which local typed relations will change and the conditional edit size. Compare with text retrieval and the same action input without JEPA on paired implementations at a common base. Select the neighborhood before implementation and score on exact graph deltas. [Action-conditioned JEPA precedent in robotics](https://arxiv.org/abs/2506.09985)
2. **Freeze a structural encoder and test whether its representation adds value.** Pretrain it on masked local subgraphs or matched stable symbols across revisions, then freeze it while fitting the action and residual heads. Compare with fixed typed motifs and an encoder trained on the same samples without the JEPA loss. Retain exact fact targets to expose a model that predicts latent change without recovering affected entities.
3. **Separate movement probability, direction, and magnitude.** Train a probability gate on all cases and a conditional residual on observed movers. Calibrate on an earlier window and compare with persistence, especially on stationary commits and unfamiliar architectures. A movement gate addresses false alarms. Improvements in direction still need to appear in held-out cosine or affected-relation scores.

## Decision and reproduction

Persistence is the strongest validated one-commit trajectory baseline in this experiment. These results leave the promotion gate for a learned temporal forecaster unmet. The roadmap calls for strong performance on fresh folds before layering graph or hierarchical prediction heads onto this forecaster. The group-impact and paired-plan benchmarks remain the tests of whether predictions help locate changes or select implementations.

Run from the repository root with the preserved compact indexes and PyTorch installed. The experiment ran with PyTorch `2.15.0+cpu` and one numerical thread per process. Each run writes its split, forecasts, checksums, and results to a fresh directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m fixtures.replay_temporal .pilot/mixed-1000 --output .pilot/temporal-replay
python -m fixtures.replay_temporal .pilot/mixed-1000 --regularized-jepa --output .pilot/temporal-replay-regularized
python -m fixtures.replay_temporal_plans .pilot/mixed-1000 .pilot/p3-paired-pythonqepest-rncxiyl8 --output .pilot/temporal-plan-replay
```
