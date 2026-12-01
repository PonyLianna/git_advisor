# Forecasting affected Python modules beyond the declared files

This experiment compares graph reachability, historical retrieval, a supervised graph ranker, and the same ranker with a JEPA objective. It predicts which Python source modules to inspect after receiving a declared file. [Benchmark runner](../../fixtures/benchmark_module_impact.py) · [Fresh plans](../../fixtures/module-impact-plans.json) · [Acceptance checks](../../fixtures/module_impact_acceptance.py)

## Protocol

The historical replay uses the recorded revision selections from the cross-repository study. Training uses commits before 1 January 2024 UTC. Test queries use the later window. Each historical query discloses one changed Python file that existed at the base, picked by a deterministic hash. Commit subjects and the remaining edit paths stay out of the model input. This is a retrospective partial-plan proxy with later labels from Git. The chronological arm trains on the earlier three repositories together. The held-out-repository arm removes the target repository from training. FastAPI and PythonQEPest have no training examples in the sealed window and are held out in both arms. [Earlier impact study](cross-repository-study.md)

The main target is the set of modules outside the disclosed files that gain or lose a non-containment dependency in the indexed graph. An endpoint can be affected even if its file is unwritten. A separate measure checks the other source files edited in the commit. Candidates are the Python modules present at the base, and recall counts all labeled modules, including targets outside the candidate set. The five-slot burden counts suggestions with no matching observed dependency change, including cases with zero labeled impact.

| Method | Signal |
| --- | --- |
| Reachability | Shortest pre-change dependency paths, with degree and path tie-breaks |
| Historical retrieval | Earlier cases with similar anchor connectivity and matching dependency roles. Exact anchor co-change contributes when the repository is available in training |
| Supervised | The existing impact ranker using base module state and directed paths |
| JEPA | The same ranker plus a temporal embedding objective using the earlier successor state |

The fresh plans disclose one file and freeze all four rankings using the held-out-repository model before implementation. Each isolated outcome must pass the frozen functional suite. The reported code-edit and changed-dependency labels come from the resulting pinned commit.

## Results

The sealed selection yielded 320 later queries across five repositories. In 84 cases, at least one undeclared module was affected. Ten revisions in the prior selection had no eligible base file to disclose. The recall columns average over cases with affected modules, then give each repository equal weight. The unmatched column averages over all 320 cases, including those with no labeled impact.

| Method | Later commits, recall@5 | Held-out repo, recall@5 | Held-out unmatched suggestions per query | Fresh target found |
| --- | ---: | ---: | ---: | ---: |
| Reachability | 47.9% | 47.9% | 4.58 / 5 | **3 / 3** |
| Historical retrieval | 49.8% | **51.1%** | **4.57 / 5** | 2 / 3 |
| Matched supervised ranker | **50.5%** | 42.5% | 4.66 / 5 | 2 / 3 |
| Temporal JEPA | 50.4% | 42.3% | 4.66 / 5 | 2 / 3 |

On held-out repositories, JEPA was 0.12 percentage points below the matched supervised model and 8.8 below retrieval. For the latter difference, the paired block-resampling interval was −13.7 to −3.6 points for this cohort. On the separate target of finding other edited Python files still present in the outcome, held-out reachability scored 35.3% recall, retrieval 31.7%, supervised 27.7%, and JEPA 27.6%.

The three fresh implementations passed the functional suite. HTTPX text encoding added a call into `httpx/_utils.py`. The pytest terminal fallback added a call into `src/_pytest/compat.py`. Flask split nested config assignment between `src/flask/config.py` and `src/flask/helpers.py`. JEPA found the HTTPX and Flask modules. The supervised model found the same two. Reachability found all three. Only the Flask case also changed code in the affected module outside the disclosed file.

On 27 moving pytest queries with pytest excluded from training, both neural rankers had zero recall. Nearly all affected targets were present and reachable before implementation. Only 81 of each neural ranker's 135 returned positions had a pre-change path from the disclosed file. Reachability and retrieval each returned 135 witnessed positions, finding 25 and 26 affected targets respectively across those queries. The audit localizes a transfer failure to the ranking stage for this repository. These experiments measure module localization under a fixed review budget. They leave downstream LLM decision quality open.

## Review budget

Replayed the first one through five entries of each frozen held-out-repository ranking. The table gives recall over the 84 cases with affected modules, averaged by repository, and the number of fresh cases where a target appeared within the budget. The full report includes hit rates, unmatched suggestions and results by repository.

| Paths per case | Reachability recall | Retrieval recall | Supervised recall | JEPA recall | Fresh reachability hits | Fresh retrieval hits | Fresh JEPA hits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12.2% | 12.9% | 9.5% | 9.5% | 1 / 3 | 1 / 3 | 0 / 3 |
| 2 | 25.8% | 22.0% | 18.1% | 18.3% | 1 / 3 | 2 / 3 | 0 / 3 |
| 3 | 31.2% | 35.2% | 26.4% | 25.9% | 2 / 3 | 2 / 3 | 0 / 3 |
| 4 | 41.7% | 43.0% | 38.1% | 40.2% | 2 / 3 | 2 / 3 | 1 / 3 |
| 5 | 47.9% | 51.1% | 42.5% | 42.3% | 3 / 3 | 2 / 3 | 2 / 3 |

Cutting reachability from five paths to three saved 1.85 unmatched suggestions per query and lost 16.6 percentage points of recall, calculated before rounding. The Flask target appeared at rank five. The LLM export defaults to five paths from the planner's dependency graph and supports a smaller budget when requested. The benchmark ranker and the planner use different ordering rules. [Export option](../08-review-report/llm-review.md#set-the-dependency-path-budget)

```powershell
python -B -m fixtures.benchmark_impact_budget .pilot/module-impact-jepa-2026-11-30 --output .pilot/module-impact-jepa-2026-11-30/review-budget-replay.json
```

## Reproduce and inspect

The frozen forecasts, historical and prospective reports, pytest path audit, acceptance logs, and patches are under `.pilot/module-impact-jepa-2026-11-30`. The historical report records both evaluation splits and all individual scores.

```powershell
python -B -u -m fixtures.benchmark_module_impact freeze --output .pilot/module-impact-reproduction
python -B -u -m fixtures.benchmark_module_impact grade --output .pilot/module-impact-reproduction
```

The grade command expects committed implementations in the worktrees created by the freeze command. A reproducibility replay can apply the saved patches there after freezing the new predictions.
