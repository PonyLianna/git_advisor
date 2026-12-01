# Finalization plan for the LLM-assisted project graph

The first release should let a developer index a repository at a specific Git commit, describe a feature, and get an LLM-assisted comparison of plausible implementations. The review should identify affected modules, opportunities to reuse existing code, dependency concerns, and tests to run. After implementation, the same record should show which expected changes appeared in the graph and which checks passed.

Reuse the existing planner, evidence log, prospective scorer, and graph viewer. The current evidence packets already contain comparable forecasts, declared graph projections, dependency paths, and reuse results. Across 12 implementations from the two prospective pilots, same-repository history had a mean graph-size error of 1.67 facts, cross-repository history 2.33, and declared-only estimates 3.08. The second pilot’s transfer rule selected the same four plans as the declared-only baseline. Prior local JEPA experiments also show no clear lift over the simpler controls. These results support shipping graph evidence first and measuring what each forecast adds to LLM-assisted decisions. [Planner API](plan-comparison.md) · [Prospective results](prospective-transfer-guard.md) · [Local JEPA ablation](../07-jepa-predictor/local-action-jepa.md)

The v1 CLI includes local model drafting and review, frozen human choices, committed outcome checks, and portable replay. The release walkthrough documents the supported path from a pinned repository and task to a validated change. The four-arm study in Stage 12 remains the protocol for stronger decision-quality claims. [Run the released workflow](release.md)

```mermaid
flowchart LR
    A[Task and pinned Git commit] --> B[LLM drafts alternatives]
    B --> C[Planner validates plans and builds evidence]
    C --> D[LLM writes a cited comparison]
    D --> E[Developer selects a plan or defers]
    E --> F[Isolated implementation and checks]
    F --> G[Compare observed changes with frozen forecast]
```

## 9. Define the LLM evidence contract

The compact evidence export and response validator are available through `llm-review`. The first implementation covers saved alternatives and evidence references. [Commands and smoke runs](llm-review.md)

- Keep `planning-evidence-v1` as the source record. Build a versioned, compact LLM view keyed by packet ID, repository, full base SHA, and scope. Include extractor coverage, relevant code spans, graph paths, reuse candidates and their callers, accepted and rejected declarations, and forecast provenance. Give each claim a resolvable evidence ID. Keep supported history estimates and uncertainty status alongside their target and units.
- The draft response supplies two to four alternatives in the existing planner request format. Each includes an anchor, proposed edit paths, and any explicit graph changes or reuse contract. The review response supplies a choice or deferral, affected modules, reuse options, constraints and risks, assumptions, and acceptance checks. Record evidence IDs for each factual claim. Validate the response shape, candidate IDs, and citations before saving or displaying it as a verified review.
- Keep current observations, proposed edits, and forecast estimates distinguishable in the API and viewer. Show unresolved references, unavailable analyses, and limited language coverage explicitly. Repository source and documents enter the model as evidence excerpts. The runner controls its tool access and accepts data only through the defined interfaces.

**Completion check** Replay the existing FastAPI comparison and trace a reuse claim and dependency path to the pinned source. Verify that unknown IDs, mismatched revisions, and fabricated citations fail validation. [FastAPI comparison](fastapi-planning-stage-3.md)

## 10. Connect one LLM and run the complete review

- Add a small model adapter to the local workflow. Start with JSON export and response import, then run the same exchange with one configurable model. Send a bounded evidence packet and retain the full packet locally. Log model, prompt and packet versions, token use, and elapsed time so a later run can reproduce the setup.
- Use two model calls. The first drafts alternatives from the task and pinned source context. The deterministic planner compiles the comparison. The second explains the tradeoffs from the returned packet, cites evidence, and recommends a plan or defers. Record the developer’s choice separately from the model’s recommendation.
- Reuse the existing viewer to show a compact per-plan review and link into the graph or 3D view. Graph and forecast overlays should share a base, scope, and projection. Once an outcome is indexed, show the observed edits alongside the forecast. Let the user export the review with its citations and identifiers intact.

**Completion check** Run an end-to-end demo on `pythonQEPest` and a cross-layer FastAPI task. A developer can reopen the saved decision, inspect the cited modules and reuse options, and see which implementation checks remain pending.

## 11. Close the loop on implementation

- Save the task, candidate manifests, shared checks, compared evidence and forecasts before editing. Use the developer’s selected candidate in a detached worktree or equivalent isolated checkout at the captured base. The review adapter receives evidence and submits structured records. The separate implementation workflow edits files and runs the approved checks.
- Capture the resulting patch and commit, check results, observed graph delta, and unexpected dependencies. Apply the same checks to both candidates when evaluating alternatives. Use the observed baseline checks to identify failures already present at the base.
- Compare module and edge forecasts directly with the observed graph. Attribute misses to unfulfilled declarations, missed additional graph effects, or extractor limitations where the record supports that diagnosis. Record graph-edit size as one tradeoff alongside task correctness and architecture constraints.

**Completion check** Reopen a frozen comparison and replay its validation and forecast scoring from saved artifacts. Cover a passing candidate, a candidate with a failed check, and a case with incomplete graph coverage. [Existing paired scoring](paired-forecasts.md)

## 12. Measure whether the system improves LLM decisions

Use fixed alternatives and a common acceptance suite for the primary benchmark. Construct a first batch of roughly 24 fresh tasks across at least three repositories, with acceptance and architectural criteria written before reviewing outcomes. Include reuse and new-component tasks, cross-module changes, a repository with little usable history, and a supported non-Python scope. Include pairs with different tradeoffs, cases where the forecasts disagree, and legitimate ties. Keep the initial integration demos outside this comparison.

| Arm | Evidence available to the same LLM |
| --- | --- |
| A | Task, candidates, and normal source inspection at the pinned base |
| B | A plus typed graph paths, reuse evidence, and declared projections |
| C | B plus the strongest eligible historical forecast |
| D | C with only the forecast component switched to the JEPA candidate for the same prediction target |

Hold the model, candidate order within each task, source access, review budget, and scoring fixed across arms. Freeze prompts, retrieval cutoffs, and forecasts before any implementation. Keep future commit messages, patches, and check results out of the review inputs. Test models on later tasks and include a repository-held-out evaluation for cross-repository claims. Retain individual failures and tied results in the report.

The primary metric is the share of all registered tasks where the recommended alternative passes the shared acceptance suite and satisfies the predeclared architectural criteria. An independent reviewer, blinded to which arm recommended each candidate, can mark several alternatives acceptable. Report deferral rate and success on attempted recommendations alongside the overall rate. Secondary measures include affected-module and reusable-helper recall at a fixed review budget, the share of claims actually supported by their cited evidence, forecast error, decision regret among acceptable alternatives, latency, and token cost. Measure interval coverage and width if the product presents forecast intervals as calibrated.

**Completion check** Publish the paired per-task results and uncertainty alongside the aggregates. Arm B versus A tests whether graph evidence adds value. Arm C versus B tests the effect of history. Arm D versus C tests the incremental contribution of JEPA. If the sample cannot distinguish two arms, retain the simpler path and collect a fresh batch before promoting the additional component.

## 13. Release the verified workflow

- Ship the cited planning and review workflow with replayable exports. Show supported same-repository estimates as advisory evidence, with an explicit unavailable state for sparse history. Keep cross-repository transfer and JEPA as optional comparison modes until they show repeatable gains on fresh tasks at the same review budget. Treat graph-size ties and supported alternatives with different tradeoffs as review decisions.
- Document installation, indexing a repository, running the LLM handoff, reopening the packet, and scoring the resulting commit. Include three saved examples covering Python, the FastAPI frontend-to-backend path, and a supported C or C++ scope. Document file-level coverage for languages without a syntax adapter.
- Publish the measured decision and citation results, supported configurations, and remaining limitations. Keep the graph review usable with forecast models disabled and with exported packets when a model connection is unavailable.

**Release check** A new user can take a pinned repository and feature request through plan review, source verification, a recorded choice, and a scored validated change. Grounded citations and artifact replay are release requirements. Claims that the tool improves LLM reasoning or that JEPA helps require the corresponding paired result.
