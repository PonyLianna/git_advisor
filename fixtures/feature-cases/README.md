# Real-feature placement replay

The eight cases pin the implementation commit and its first parent. Each proposal has two or three locations in the base graph. The label is the recorded location of the feature or of the requested part of it. These are retrospectively written cases. They measure recovery of historical decisions. Future cases can use independent review to label several alternatives acceptable.

The FastAPI pagination case cites an earlier pagination request as related evidence. The items-screen proposal and candidate set were reconstructed after the merge. Each case records the origin of its intent and its placement label. The three `*-training.json` files contain six earlier reconstructed actions, separate from the evaluation cases.

## Reproduce the replay

Use the pinned pilot indexes and install `requirements-jepa.txt` in the Python environment. The Linux and FOnline databases were indexed with `requirements-native.txt` enabled.

```powershell
python -m git_advisor --db .pilot/fastapi-benchmark.sqlite benchmark-plans fixtures/feature-cases/fastapi.json --plans fixtures/feature-cases/fastapi-training.json --output .pilot/feature-fastapi-structured.json
python -m git_advisor --db .pilot/linux-leds.sqlite benchmark-plans fixtures/feature-cases/linux-leds.json --plans fixtures/feature-cases/linux-leds-training.json --scope drivers/leds --output .pilot/feature-linux-leds-structured.json
python -m git_advisor --db .pilot/fonline-native.sqlite benchmark-plans fixtures/feature-cases/fonline.json --plans fixtures/feature-cases/fonline-training.json --output .pilot/feature-fonline-structured.json
```

Repeat each command without `--plans` to run the commit-subject control. Give its output a separate path. Each replay freezes predictor weights at the earliest case's base. The historical controls use the history preceding each case. The observed revision must be the direct successor of its base. Supplied training actions must land by the training cutoff. The command fits the predictor in memory and can save a JSON report.

## Results

Correct means the method selected one top-ranked candidate and it matched an observed placement label. Ties and unavailable scores count toward the total of eight cases.

| Method | Correct | Incorrect | Tied | No score |
| --- | ---: | ---: | ---: | ---: |
| Historical placement | 7 | 1 | 0 | 0 |
| Path overlap | 3 | 1 | 4 | 0 |
| Signed architecture direction | 0 | 0 | 2 | 6 |
| JEPA alignment, commit subjects | 1 | 0 | 2 | 5 |
| JEPA alignment, six structured training actions | 3 | 1 | 2 | 2 |

Historical placement recovered four of five FastAPI locations, both Linux locations, and the FOnline location. The subject-only predictor gave identical latent deltas across candidates on all eight cases. The structured-action run produced different latent deltas on seven of eight cases and had lower error than predicting no change at the labeled placement on three of eight. The subject-only run also had lower error on three of eight. Each report keeps candidate scores, abstentions, signed directional similarity to the observed delta, full-vector RMSE, and the maximum forecast distance between alternatives.

The FastAPI SDK-generator migration accounted for 99.6% of the squared training delta magnitude in the initial split. A sensitivity run omitted that training transition and kept the same holdout and ridge penalty. Error dropped sharply for the self-deletion and pagination cases, while forecast alignment recovered two recorded placements out of five and no change still had lower error on four of five. This isolates sensitivity to a large training change and leaves the full-history replay as the primary result. [SDK migration](https://github.com/fastapi/full-stack-fastapi-template/commit/529a475c8dee200710ad70fce263f84512031541)

## Add a prospective case

At feature-request time, record the base SHA, issue or plan source, and candidate anchors in a proposal. Capture the historical placement, direction, and forecast outputs at that base. After merge, bind the first-parent transition and record independently reviewed acceptable alternatives. Add later corrections or reverts with their reason when available. This lets a later evaluation distinguish prediction quality from hindsight and label quality.
