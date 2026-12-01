# Linux kernel evaluation

This run used two bounded first-parent histories from `torvalds/linux`. Each index contains 44 commits. The LED index covers `drivers/leds` and `include/linux/leds.h`. The LED models use `drivers/leds` as their scope. The KUnit index and models cover `tools/testing/kunit`. The checked source code was parsed from Git objects. The evaluation measures graph extraction, latent forecasting, and placement ranking. [Linux source tree](https://github.com/torvalds/linux)

| Pilot | First indexed commit | Pinned tip | Scope |
| --- | --- | --- | --- |
| LED drivers | `cbb4c6d9af7dde462f8c9261bdcd35c47a0b4054` | `05b4738b0078f7d6f154f68068a11c8a0635e9df` | C drivers and LED class code |
| KUnit tooling | `d26143bb38e2546fe6f8c9860c13a88146ce5dd6` | `db0c35ca36526f3072affcb573631ccf8c85f827` | Python runner, configs, tests, and shell completion |

## Graph evidence

- The LED trigger graph captured `led_trigger_notify_hw_control_changed` and three other functions added by the same change, along with seven new edges. At the indexed tip the LED scope had 1,528 function nodes and 1,200 resolved direct-call edges. The native adapter reported partial parses for 130 of 158 eligible native files in the index, which includes the shared header. [LED notification change](https://github.com/torvalds/linux/commit/05b4738b0078f7d6f154f68068a11c8a0635e9df)
- For KUnit completion, the graph captured the new Bash file, Python helpers, test functions, and eleven added edges. The index also identified the standalone `armeb.py` QEMU profile. [Completion change](https://github.com/torvalds/linux/commit/db0c35ca36526f3072affcb573631ccf8c85f827) · [ARM profile](https://github.com/torvalds/linux/commit/ab150c2bbafe9425759eca1e45e08d4ad1456818)
- The LPG firmware-node patch changed two function identities, replacing four graph edges with four of the same types. Its 256-dimensional typed-motif embedding stayed identical. The KUnit `test_data_path` rename also left the vector unchanged. Keep the symbolic diff available when an edit preserves the counted topology. [LPG change](https://github.com/torvalds/linux/commit/cfa0b7d98f3f5b731470ea9b6a6d4825aea1687e) · [KUnit rename](https://github.com/torvalds/linux/commit/1cabad3a)

## Forecast quality

Each backtest holds out the same 26 transitions per scope and scores full-vector delta RMSE. Thirteen LED steps and four KUnit steps moved the embedding. The one-step run refits after each observed transition. Lower RMSE is better.

| Scope and replay | JEPA-style predictor | No change | Lowest error among controls |
| --- | ---: | ---: | --- |
| LED, three chronological folds | 0.15956 | 0.15456 | 0.14742, shuffled actions |
| LED, one transition per fold | 0.15448 | 0.15456 | 0.14589, shuffled actions |
| KUnit, three chronological folds | 0.95378 | 0.95378 | 0.95378, all methods tied |
| KUnit, one transition per fold | 0.94423 | 0.95378 | 0.92945, historical retrieval |

The recorded action beat a same-tag alternate action on four of thirteen LED transitions in the three-fold replay and seven of thirteen in the one-step replay. KUnit provided three comparisons in the one-step replay, with one win. The action-specific direction benchmark scored four of seven held-out LED graph changes and none of the four KUnit graph changes because the earlier same-action examples were sparse. Neither scope produced a calibrated direction threshold in this window.

## Placement replay

The separate [LED cases](../../fixtures/feature-cases/linux-led-expanded.json) and [KUnit cases](../../fixtures/feature-cases/linux-kunit.json) use retrospectively written proposals. Their labels identify the recorded implementation location. Three earlier LED actions and two earlier KUnit actions supply the structured training inputs. The model freezes at the earliest case base per scope.

| Scope | Historical placement | JEPA with commit subjects | JEPA with earlier structured actions |
| --- | ---: | ---: | ---: |
| LED, four cases | 1 first, 1 wrong, 2 no score | 4 ties | 1 first, 3 ties |
| KUnit, three cases | 1 first, 1 wrong, 1 no score | 1 first, 1 tie, 1 no score | 3 first |

At the recorded location, both JEPA variants beat no change on two of the seven after-state forecasts. The KUnit ranking result is promising for the structured inputs used in this suite. Repeat it with independently labeled prospective cases before using the forecast to choose a placement.

## Reproduce

The local partial Git repository `.pilot/linux-review.git` has `led-pilot` and `kunit-pilot` pointing to the pinned tips above. The fetch used `--filter=blob:none` and depth 45. Before indexing, source blobs in the selected scopes and the objects needed for Git change records were fetched in batches. With `requirements-native.txt` and `requirements-jepa.txt` installed, the scoped indexes and reports can be reproduced with the following commands.

```powershell
python -m jepa_git --db .pilot/linux-led-review.sqlite index .pilot/linux-review.git --ref led-pilot --limit 44 --path drivers/leds --path include/linux/leds.h
python -m jepa_git --db .pilot/linux-kunit-review.sqlite index .pilot/linux-review.git --ref kunit-pilot --limit 44 --path tools/testing/kunit
python -m jepa_git --db .pilot/linux-led-review.sqlite benchmark-plans fixtures/feature-cases/linux-led-expanded.json --plans fixtures/feature-cases/linux-led-expanded-training.json --scope drivers/leds --output .pilot/linux-led-expanded-placement-structured.json
python -m jepa_git --db .pilot/linux-kunit-review.sqlite benchmark-plans fixtures/feature-cases/linux-kunit.json --plans fixtures/feature-cases/linux-kunit-training.json --scope tools/testing/kunit --output .pilot/linux-kunit-placement-structured.json
python -m jepa_git --db .pilot/linux-led-review.sqlite benchmark-jepa --scope drivers/leds --folds 26
python -m jepa_git --db .pilot/linux-kunit-review.sqlite benchmark-jepa --scope tools/testing/kunit --folds 26
python -m jepa_git --db .pilot/linux-led-review.sqlite diff 52931e38 cfa0b7d9 --scope drivers/leds
```

Omit `--plans` for the subject-only placement control and use a separate report file. The three-fold runs use `--folds 3`. `benchmark-direction --architecture` evaluates historical directions in the graph embedding space. Omit `--architecture` for the Git footprint version.
