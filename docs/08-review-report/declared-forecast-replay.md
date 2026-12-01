# Forecast declared changes and measure residual effects

The planner now accepts graph operations alongside the implementation description. It checks each operation against the pinned base, projects valid direct changes, and preserves rejected operations with their reasons. On scoring, a declaration accounts for a realized fact only when its sign and exact node or edge identity match the observed graph difference.

## Planner input

Under **Declared graph changes**, supply the same JSON array as the API's optional `declarations` field. Each endpoint uses its exact repository-relative `path`, graph `kind`, and `name`.

```json
[
  {
    "change": "add",
    "node": {"path": "app/crud.py", "kind": "function", "name": "is_email_in_use"}
  },
  {
    "change": "add",
    "source": {"path": "app/crud.py", "kind": "function", "name": "is_email_in_use"},
    "relation": "CALLS",
    "target": {"path": "app/crud.py", "kind": "function", "name": "get_user_by_email"}
  }
]
```

For a new top-level Python function or class in an eligible file, its containment edge follows from the declaration. An explicitly new file can similarly get a containment edge to its indexed directory. Removing a unique node implies removal of its indexed incident edges within scope. Identical declarations count once. The check flags inconsistent operations, missing or ambiguous endpoints, and operations outside the indexed scope. The projected count assumes the accepted operations will be realized.

Historical analogues must contain the whole signed type footprint. For each analogue, subtract the projected fact count from the observed total and estimate the residual using the lower median across matches. The unrestricted control admits all earlier matching transitions. The scope control admits single-parent transitions within the number of files declared by the plan and requires at least three analogues before returning a point estimate. The viewer shows the projected facts even when historical support is insufficient. [Implementation](../../jepa_git/graph_actions.py)

## Paired replay results

The eight pythonQEPest plans reuse exact relations captured before implementation. The replay translates named, absent endpoints on declared paths into explicit new nodes and applies the same containment rules as the viewer. Click uses the names and edge deductions captured before its rename. The two FastAPI declarations are reconstructed from the saved plan intent and Stage 3 implementation recipe, with only a new helper and its direct delegation declared for each plan. This part is a retrospective check. Outcomes were read during grading after the replay forecasts were saved.

| Cohort | Cases | Projected and observed | Total observed facts | History median MAE | Declared-only MAE | Unrestricted analogue MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Archived pythonQEPest plans | 8 | 17 / 17 | 26 | 3.25 | 1.13 | 202.25 |
| Archived Click rename | 1 | 20 / 20 | 20 | — | 0.00 | — |
| Reconstructed FastAPI plans | 2 | 6 / 6 | 22 | 11.00 | 8.00 | 4.00 |

Unrestricted matching predicted 274 changes on six small pythonQEPest alternatives. For the delimiter-module case, four of the five analogous transitions were merges, with 189 to 589 facts changed. Their matching operation types supplied little evidence about the size of a single planned edit. The file-budget and single-parent gate was added after inspecting this failure. It returned no residual estimate on this cohort or on the two FastAPI plans. The saved stage-4 report retains the unrestricted estimates, support counts, and matched facts in every case.

The replay recovered 43 exact signed facts from declarations and source rules. It leaves 25 observed facts to explain across pythonQEPest and FastAPI. The follow-up used independent histories from three repositories and scored the resulting residual estimates on a chronological holdout and this archive. [Residual transfer benchmark](residual-transfer-benchmark.md) · [Replay runner](../../fixtures/benchmark_declared_forecasts.py)

```powershell
python -B -m fixtures.benchmark_declared_forecasts capture --output .pilot/declared-forecast-fresh
python -B -m fixtures.benchmark_declared_forecasts grade --output .pilot/declared-forecast-fresh
```
