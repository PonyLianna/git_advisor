# FastAPI Stage 3 paired implementation

Both alternatives are direct children of FastAPI Template commit `af086764b3615706f278f79273e86df682338108`. The experiment reused the Stage 2 packet, verified its checksum against the planning log, and froze the common test suite before writing either patch. Each alternative ran in a detached Git worktree with a separate copy of the graph index. The experiment extended each frozen index by one snapshot. [Runner](../../fixtures/verify_planning_stage3.py) · [Common acceptance suite](../../fixtures/fastapi_email_plan_acceptance.py)

| Alternative | Source files edited | Exact graph facts changed | Cross-file call-edge edits | Acceptance |
| --- | ---: | ---: | ---: | --- |
| CRUD helper | 2 | 11 | 8 | Passed |
| Private route helper | 1 | 11 | 5 | Passed |

The baseline and both alternatives passed the exact-email lookup, signup, profile update, administrator route, and sign-in checks. The harness used real FastAPI routes, SQLModel, SQLite, and password and JWT handling from the pinned dependency lock. The initial baseline exposed SQLAlchemy's expectation of a UUID object for a SQLite primary-key lookup. An adapter in the common test harness converts the JWT subject string to a UUID at that lookup. The revised suite was frozen before either implementation, and all three checkouts ran it. The experiment exercises an in-process HTTP and SQLite setup. The archived source and graph index keep their original contents.

Both patches added one function and its containment edge. Each added five call edges and removed four. The route helper kept the CRUD source file untouched and reduced the four route-to-CRUD call edges to one call from the private helper. CRUD was the only file outside that plan's declared edit set that appeared as an endpoint of a changed graph fact. The saved review list included it. In the CRUD plan, every affected file was already declared.

| Forecast | Historical movement estimate | Median graph facts | Saved interval | Actual facts |
| --- | ---: | ---: | --- | ---: |
| CRUD helper | 24.0% | 0 | 0–40 | 11 |
| Private route helper | 21.8% | 0 | 0–26 | 11 |

The intervals covered both observations. Both forecasts assigned low movement probabilities and missed the positive edit size despite the plans declaring new helpers. The graph-locality difference is visible in cross-file call edits. The exact-fact objective produced a tie, and the files-edited baseline chose the same route helper as Codex. This single task shows how to check a saved decision and diagnose forecast errors on real changes. Estimating decision lift requires a larger set of paired tasks.

## Reproduce

Use the archived Stage 2 packet, graph index, and FastAPI bare repository. The saved runtime requirements in `.pilot/planning-stage-3/runtime-requirements.txt` pin 45 packages and their wheel hashes from this commit's Poetry lock. Use a new output directory to preserve the original experiment.

```powershell
python -B -m fixtures.verify_planning_stage3 register --output .pilot/stage3-fresh
python -B -m fixtures.verify_planning_stage3 run --output .pilot/stage3-fresh --runtime .pilot/planning-stage-3/runtime
```

The completed run is under `.pilot/planning-stage-3/replay`. It includes the sealed forecasts, decision, two patches, acceptance logs, signed graph evidence, and paired score report. The first SQLite baseline failure is preserved in `.pilot/planning-stage-3/baseline-acceptance.log`.
