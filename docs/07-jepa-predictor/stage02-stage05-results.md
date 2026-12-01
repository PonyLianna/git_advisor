# Graph candidates and paired action forecasts

## 02 · Graph JEPA and the file shortlist

The replay uses the 320 previously sealed Python module-impact queries across five repositories. There are 84 queries with observed dependency changes in undeclared modules. The earlier replay inferred the task from one disclosed changed file, so this is an archival partial-plan comparison. Training uses the same earlier examples and excludes the target repository. Each query keeps the original historical top five in an internal pool capped at 24 files. Directed dependency and dependent paths up to three hops, paths in either direction, and package proximity supply additional candidates. The model sees typed, directional neighbor summaries and portable endpoint roles. The learned rankers share their readout, input and training split. The JEPA arm adds the temporal EMA loss. The score uses the first five files shown to a reviewer. [Runner](../../fixtures/benchmark_graph02_candidates.py) · [Original module-impact evaluation](undeclared-module-impact.md)

| Candidate set | Recall of the available pool | Best possible recall at five slots |
| --- | ---: | ---: |
| Previous union of two top-five lists | 54.6% | 54.5% |
| Expanded pool of up to 24 files | **84.8%** | **80.4%** |
| All indexed base candidates | 94.1% | — |

The expanded pool averaged 22.4 internally considered files per repository. These recall values average across affected cases and then give each repository equal weight. The pool limit changed across the two candidate-set comparisons. The five-slot test below holds the review budget fixed.

| Ranking at five review slots | Macro recall@5 |
| --- | ---: |
| Historical retrieval | **51.1%** |
| Original graph reachability | 47.9% |
| Expanded typed-path ranking | 46.1% |
| Directed roles and neighbor messages, supervised | 43.1% |
| Same features and ranker with JEPA | 42.9% |

The paired difference for JEPA against the matched control was **−0.18 percentage points**, with a 95% time-block interval from **−0.50 to 0.00 points**. The larger pool supplied more relevant files, while the rankers failed to use that added coverage at the fixed review budget. In pytest, the expanded pool covered 68.6% of affected modules and both learned arms recovered 17.6% at five slots. Historical retrieval recovered 38.5%. A follow-on reranker should carry the historical score forward as a feature and test incremental changes to its ordering on freshly locked queries. [Stage 02 report](../../.pilot/stage02-graph-candidates/report.json)

## 05 · Action-conditioned forecasts on paired implementations

Four newly authored tasks each have two alternatives on the same pinned Flask, HTTPX, or pytest Git base. The benchmark fixed the descriptions, declared operations, baseline checks, original supervised and JEPA checkpoint, and eight numerical forecasts before writing the eight Git commits. Every scored commit is a direct child of its registered base. The scorer executes the same task checks and verifies changed paths, Python syntax, new indexed call cycles, and fulfillment of the projected facts. It records remaining signed dependency events separately from containment edits. The original models use per-family training histories with a January 2024 cutoff. This is a prospective implementation pilot on already studied repository families with newly written tasks. [Plans and tests](../../fixtures/stage05_action_cases.py) · [Runner](../../fixtures/benchmark_stage05_actions.py)

| Task | Total facts A / B | Residual facts A / B | Same model input |
| --- | ---: | ---: | --- |
| Flask `Config.pop_namespace` | 3 / 2 | 2 / 1 | Yes |
| Flask template export with a fallback | 3 / 2 | 0 / 0 | No |
| HTTPX `Headers.count_values` | 3 / 2 | 2 / 1 | Yes |
| pytest `TerminalWriter.lines` | 4 / 4 | 2 / 2 | Yes |

All eight patches passed their functional and architecture checks and fulfilled all projected facts. In Flask, the implementation that reused the namespace lookup added an undeclared call from `Config.pop_namespace` to `Config.get_namespace`. In HTTPX, reusing the list added a call from `Headers.count_values` to `Headers.get_list`. The alternate implementations avoided those calls. Within each of these two pairs, both plans had the same numeric state, file budget, and signed type counts. The checkpoint consequently gave the same forecast to alternatives with different outcomes. The pytest pair additionally shows two different explicit call destinations, `TerminalWriter.line` and `TerminalWriter.write`, collapsing to the same action input. [Frozen forecasts](../../.pilot/stage05-action-pairs/capture.json) · [Observed commits and exact dependencies](../../.pilot/stage05-action-pairs/report.json)

| Forecast | MAE over eight implementations, total graph facts | Correct smaller choice, three unequal pairs |
| --- | ---: | ---: |
| Declared graph facts only | **1.25** | 1 / 3 |
| Same-repository history | 3.00 | 1 / 3 |
| Cross-repository history | 3.50 | 1 / 3 |
| Matched supervised checkpoint | 2.12 | 1 / 3 |
| Matched JEPA checkpoint | 2.07 | 1 / 3 |
| JEPA with the paired action footprint swapped | 2.07 | 1 / 3 |

Every method gave a decisive answer on one pair, where the known declared counts already differed. The forecast swapped only the action footprint in the residual head. State, file budget, and declared total stayed attached to the original candidate. The swap changed residual predictions on the template case and preserved the same ordering and aggregate MAE. The exact dependency count scored by sign and type was **0.50 mean L1** with zero residual dependencies, **2.27** with local historical means, and **2.60** with transferred historical means. All four observed residual dependencies were added calls. This is a small action-use test, with clear evidence of input collisions and no added decision wins from the checkpoint.

The next action representation should retain the caller and callee role, reuse versus direct computation, and direction through a module boundary. A new paired cohort can hold the count footprints equal while deliberately varying these signals. Compare state-only supervision, endpoint-aware supervision, and the identical head with the JEPA loss. Check an endpoint swap as well as a count-footprint swap. The outcome measures remain accepted choices and exact residual event error. [Action-conditioned experiment plan](research-roadmap.md#05--action-conditioned-jepa)

## Reproduce

```powershell
python -B -u -m fixtures.benchmark_graph02_candidates freeze --output .pilot/stage02-replay
python -B -u -m fixtures.benchmark_graph02_candidates grade --output .pilot/stage02-replay
python -B -u -m fixtures.benchmark_stage05_actions freeze --output .pilot/stage05-replay
python -B -u -m fixtures.benchmark_stage05_actions implement --output .pilot/stage05-replay
python -B -u -m fixtures.benchmark_stage05_actions grade --output .pilot/stage05-replay
```
