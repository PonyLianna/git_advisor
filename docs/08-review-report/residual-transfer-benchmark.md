# Residual forecasts across repositories

This experiment asks whether the planner can estimate the **additional indexed graph edits** after it has accounted for one declared action. The comparison uses pinned Flask, HTTPX, and pytest repositories. A zero-residual prediction supplies the reference for the same exact signed targets. [Benchmark runner](../../fixtures/benchmark_residual_transfer.py)

## Data and cutoff

The runner uses single-parent commits reachable from each pinned tip. It keeps changes to one to three existing Python files within the production-source scope. File adds, deletes, renames, and edits to files the analyzer could not parse fall outside the design. The preparation deduplicates identical scoped blob transitions and keeps the earliest copy. The training side requires the commit and its ancestors to predate 1 January 2024 UTC. It keeps the latest 180 eligible training transitions per repository and selects up to 160 later transitions per repository by a fixed hash ordering.

In each eligible trial the preparation discloses one exact observed structural action. It prefers additions or removals of a top-level function and otherwise selects a call addition or removal between nodes that already existed. The planner expands the disclosure using the same validated containment and incident-edge rules as the live viewer. The test request contains the declaration, its signed operation counts, a fixed budget of three files, and four numeric features from the parent graph. These are the number of nodes in the anchor file, incoming dependency files, outgoing dependency files, and callers into the anchor. Nearest-neighbor distance sums the absolute differences of the four log-transformed counts.

This is a retrospective partial-disclosure benchmark. A selected action is already known to occur in the historical outcome. It tests the size estimate conditional on that evidence. The replay reads only the training and request files. The grader loads the separately stored test outcomes and restricts the primary error measure to cases where all projected operations actually occurred. This keeps unfulfilled declarations from masquerading as residual prediction errors.

## Compared estimates

| Estimate | How it is calculated |
| --- | --- |
| Zero residual | Use only the declared graph effects. |
| In-repository type match | Use the current signed-footprint median estimator on the repository's frozen training prefix. |
| Cross-repository type match | Run the same estimator on earlier changes from the other repository families. |
| Cross-repository masked median | Use earlier examples with the same disclosed action class and exact signed footprint. Subtract precisely matched declarations from their labels. |
| Cross-repository masked nearest | Use the same masked cohort and take the lower median of the seven nearest parent-graph contexts. |

All history-based methods require at least three matching examples. The end-to-end score falls back to zero on abstentions. The report also compares each method with zero on the exact cases it answered. Counts measure graph facts in the indexed scope. The replay also reports how often real additional edits occur, so an apparently low mean error can be checked against the number of stationary residuals.

## Results

The frozen prefixes contain 540 transitions, including 95 with an eligible disclosed action. The later sample contains 273 transitions and 45 eligible disclosures. Those 45 consist of 6 Flask, 6 HTTPX, and 33 pytest cases. All their projected facts were fulfilled. Additional graph edits occurred in 36 cases, totaling 332 facts with a median of 3 per case.

| Residual estimate | Answered | Mean absolute error with zero fallback | Better / worse than zero |
| --- | ---: | ---: | ---: |
| Zero | 45 / 45 | 7.38 | — |
| In-repository type match | 44 / 45 | 6.84 | 24 / 19 |
| Cross-repository type match | 45 / 45 | **6.18** | 25 / 16 |
| Cross-repository masked median | 38 / 45 | 6.47 | 17 / 4 |
| Cross-repository masked nearest | 38 / 45 | 6.44 | 16 / 8 |

The cross-repository type median reduced pooled mean error by 16.3% against the zero baseline. HTTPX error fell from 11.67 to 7.17 and pytest from 7.36 to 6.42. Flask error rose from 3.17 to 3.83 on six cases. After removing the case with 81 residual facts as a sensitivity check, zero and cross-repository type error were 5.70 and 4.57 on the remaining 44 cases. The nearest-context method improved pooled MAE over the masked median by 0.02 facts. The current context features therefore have limited measured value for this target.

## Transfer to the earlier plan archive

The same training pool was applied to the 11 archived replay cases from the previous study. These plans have direct projections and original file budgets. The forecast used those budgets and projected operation types, saved the new estimates, then loaded the archived outcomes. The three training families are disjoint from all three archive families. The two FastAPI declarations retain their retrospective reconstruction caveat.

| Archive cohort | Answered | Zero residual MAE | Transfer MAE with zero fallback |
| --- | ---: | ---: | ---: |
| Archived pythonQEPest plans | 3 / 8 | **1.13** | 2.13 |
| Archived Click rename | 0 / 1 | 0.00 | 0.00 |
| Reconstructed FastAPI pair | 2 / 2 | 8.00 | **4.00** |

Across the 11 archive cases, both policies accumulated 25 absolute fact errors. The transfer model returned four residual facts for all five supported archive cases. That was closer to both FastAPI outcomes and an overestimate for all three supported pythonQEPest plans. The larger historical benchmark establishes useful conditional signal under partial disclosure. The archived replay leaves the cross-repository estimator experimental for plan review.

A prospective follow-up froze forecasts for two new paired tasks before implementation. Same-repository forecasting had the lowest error, and cross-repository transfer selected the larger graph change in both pairs. [Prospective paired results](prospective-residual-pairs.md)

## Reproduce

Use the pinned bare repositories under `.pilot/python-only-transfer/repos` and a new output directory.

```powershell
python -B -m fixtures.benchmark_residual_transfer freeze --output .pilot/residual-transfer-fresh
python -B -m fixtures.benchmark_residual_transfer replay --output .pilot/residual-transfer-fresh
python -B -m fixtures.benchmark_residual_transfer grade --output .pilot/residual-transfer-fresh
python -B -m fixtures.benchmark_residual_transfer archive --output .pilot/residual-transfer-fresh
```

The files contain the sealed training windows, test requests, held-out labels, per-method predictions, and paired errors. The `archive` command also uses the completed declaration replay under `.pilot/planning-stage-4/scope-control`. The verified benchmark and archive comparison are stored under `.pilot/residual-transfer-2024`. [Original declaration replay](declared-forecast-replay.md)
