# Signed dependency changes for module impact

A module can lose one relationship and gain another of the same type while its feature counts stay equal. This experiment represents a Git transition through signed changes to indexed `source, relation, target` triples. It tests whether retaining those changes helps locate affected modules and whether a temporal JEPA objective adds to a supervised use of the same representation. [Original module-impact benchmark](undeclared-module-impact.md)

## Representation and controls

Each candidate keeps its 14 module counts and the original path features from the disclosed file. A local graph sketch adds 64 buckets for directed typed endpoint roles and 256 signed buckets for incident edge triples. The endpoint block is linear. Subtracting the parent sketch from the successor sketch gives the same result as sketching the added edges with positive signs and the removed edges with negative signs. Different triples can share a bucket, so the experiment scores module rankings. [Experiment runner](../../fixtures/benchmark_signed_impact.py)

| Arm | Training objectives |
| --- | --- |
| Endpoint ranker | Affected-module classification with the richer input |
| Endpoint with signed supervision | Same classifier plus prediction of the signed successor-minus-parent edge sketch |
| Endpoint with JEPA | Same signed supervision plus the change in the exponential-moving-average encoder's latent representation |

The edge loss averages changed and stable buckets separately so a sparse edit contributes to training. The three arms use the original ranking head, the same three seeds, and each target repository's same earlier training exclusions. The four archived methods supply the frozen count-based and retrieval references. The new forecasters receive the original disclosed file and the pinned parent graph. The freeze command builds their test inputs from those parent revisions. The grade command reads the previously recorded outcomes and checks representation coverage on the moving historical cases. The three previously prospective implementations serve as replay cases for this experiment.

## Endpoint results

The signed sketch captured movement in all 306 affected candidate instances, including the 32 whose 14 counts stayed the same. Ranking was evaluated on 320 later queries across five repositories. Recall averages the 84 moving cases within each repository, then gives the repositories equal weight.

| Method | Held-out recall@5 | pytest recall@5 | Replay cases with a hit |
| --- | ---: | ---: | ---: |
| Historical retrieval | 51.1% | 38.5% | 2 / 3 |
| Graph reachability | 47.9% | 34.2% | 3 / 3 |
| Count-based supervised ranker | 42.5% | 0.0% | 2 / 3 |
| Count-based JEPA | 42.3% | 0.0% | 2 / 3 |
| Endpoint ranker | 30.1% | 14.1% | 2 / 3 |
| Endpoint with signed supervision | 29.4% | 10.4% | 2 / 3 |
| Endpoint with JEPA | 28.7% | 10.4% | 2 / 3 |

The endpoint ranker lost 12.3 percentage points compared to the count-based ranker, with a paired interval of −18.0 to −6.6 points. Signed supervision then reduced mean recall by 0.74 points and adding JEPA reduced it by another 0.71 points. The endpoint arms found the pytest and HTTPX replay targets. The count-based models found the Flask and HTTPX targets. The coverage audit confirms that the endpoint sketches preserve observed movement. Forecasting that movement on unseen repositories is a separate requirement.

## Directed roles follow-up

The follow-up removes exact endpoint IDs from both the parent and successor feature vectors by zeroing their input block. The model width, initialization, ranking head, and directed roles match the endpoint run. Both arms omit signed sketch supervision and differ only in the temporal loss. This follow-up reuses the same evaluation cohort and serves as an exploratory ablation.

| Method | Held-out recall@5 | pytest recall@5 | Replay cases with a hit |
| --- | ---: | ---: | ---: |
| Directed roles with supervised ranking | 47.2% | 30.0% | 2 / 3 |
| Directed roles with JEPA | 47.0% | 33.7% | 2 / 3 |

Removing the exact endpoint block improved the matched supervised ranker by 17.0 percentage points, with a paired interval of 10.3 to 23.7 points. The resulting role ranker beat the count-based ranker by 4.7 points, with a paired interval of 2.7 to 6.7 points. Historical retrieval retained the highest mean recall at 51.1%. Adding the temporal loss changed mean recall by −0.21 points, with a paired interval of −2.16 to +1.76 points. JEPA ranked the pytest replay target in the top five and lost the Flask target. The role features recovered two of the 32 originally invisible changes. The signed endpoint sketch recovered all 32.

The endpoint run is under `.pilot/signed-impact-jepa-2026-11-30`. The role ablation is under `.pilot/signed-impact-role-ablation-2026-11-30`. Both include the frozen forecasts, receipts, paired comparisons, and per-case scores.

## Reproduce

```powershell
python -B -u -m fixtures.benchmark_signed_impact freeze --reference .pilot/module-impact-jepa-2026-11-30 --output .pilot/signed-impact-reproduction
python -B -u -m fixtures.benchmark_signed_impact grade --reference .pilot/module-impact-jepa-2026-11-30 --output .pilot/signed-impact-reproduction
python -B -u -m fixtures.benchmark_signed_impact freeze --representation roles --reference .pilot/module-impact-jepa-2026-11-30 --output .pilot/signed-role-reproduction
python -B -u -m fixtures.benchmark_signed_impact grade --reference .pilot/module-impact-jepa-2026-11-30 --output .pilot/signed-role-reproduction
```
