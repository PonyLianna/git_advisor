# Git project graph and JEPA implementation plan

Build a local tool that reconstructs how a project's architecture changed across Git revisions, embeds those changes in a common vector space, and eventually forecasts where a proposed feature could fit. The first milestone ends at the embedding stage. Given a repository and two commits, the tool should show the architecture at each commit, the structural changes between them, and the corresponding change in the embedding for each affected area.

Implementation notes and acceptance checks are in the step folders under [docs](docs/README.md). The [CLI quickstart](README.md) runs the controlled fixture and the public pilot.

## Cross-language direction and evaluation

Use Git changes as the shared layer across languages. Track the direction of additions, removals, edits, and renames over a file, directory, or whole project. A syntax adapter can add symbols and relationships to the same graph when available. The Python and TypeScript adapters keep their framework evidence, and the C and C++ adapter adds native syntax evidence. A proposal can be scored from its declared file changes or its projected graph delta. A landed revision provides the observed graph delta for comparison.

Build a direction from earlier changes in the same scope and action class, discounting older commits. Publish the signed cosine and supporting commits. Calibrate on an earlier chronological window and evaluate on a later one. Compare action-specific directions with all-action history and keep forecast error, direction agreement, and placement accuracy as separate metrics. Record explicit reverts and independently reviewed follow-up corrections as outcome evidence, and allow several acceptable placements for one request.

Verify the graph against real changes in Linux LED drivers, the FastAPI backend, and FOnline C++ before expanding the training corpus. Add native adapters in the order needed for the user's repositories. [Direction commands and verification](docs/05-embeddings/README.md#action-conditioned-direction)

The first [real-feature placement replay](fixtures/feature-cases/README.md) pins eight observed changes to their base commits. Use it to check ranking behavior, forecast variation across candidates, and after-state error. Expand the corpus with proposals recorded before implementation and with independently reviewed placement labels.

## 1. Choose one end-to-end pilot

Use a small Git fixture with a TypeScript frontend, a FastAPI backend, and SQLAlchemy. This is the proposed reference stack for testing the extractor. The graph schema should express relationships independently of those frameworks so another stack can be added through adapters.

Build the fixture around one traceable path.

```text
Frontend screen → API client → HTTP endpoint → service → repository → ORM model → table
```

Give the fixture a sequence of commits that adds the initial path, introduces a connector, moves a service, changes an endpoint, adds a dependency, and removes an obsolete link. Include a formatting-only commit and a merge. Record the expected nodes and edges at each revision. After the fixture, use one real repository with repeated changes of the same kind to measure extraction quality and collect examples for the predictor.

### Public pilot example

Use the official Full Stack FastAPI Template for the first upstream extraction check. It uses React and TypeScript, FastAPI, and SQLModel on top of SQLAlchemy. Pin the initial graph to commit `c147a95563ab36eefe2bd587df55d462ef4ad4d5` and scope it to user signup. [Upstream repository](https://github.com/fastapi/full-stack-fastapi-template) · [Pinned signup revision](https://github.com/fastapi/full-stack-fastapi-template/tree/c147a95563ab36eefe2bd587df55d462ef4ad4d5)

```text
SignUp → useAuth → UsersService.registerUser
  → POST /api/v1/users/signup → register_user
  → crud.create_user → User → user table
```

Trace the screen in `frontend/src/routes/signup.tsx`, the request through `frontend/src/hooks/useAuth.ts` and the generated `frontend/src/client/services.ts`, the handler in `backend/app/api/routes/users.py`, and persistence in `backend/app/crud.py` and `backend/app/models.py`. Compose the mounted HTTP path from the application prefix, the users router prefix, and the route decorator. [Generated client](https://github.com/fastapi/full-stack-fastapi-template/blob/c147a95563ab36eefe2bd587df55d462ef4ad4d5/frontend/src/client/services.ts#L283) · [FastAPI handler](https://github.com/fastapi/full-stack-fastapi-template/blob/c147a95563ab36eefe2bd587df55d462ef4ad4d5/backend/app/api/routes/users.py#L144) · [CRUD helper](https://github.com/fastapi/full-stack-fastapi-template/blob/c147a95563ab36eefe2bd587df55d462ef4ad4d5/backend/app/crud.py#L10)

| Upstream transition | Expected result versus its first parent |
| --- | --- |
| [Add signup, `c147a95`](https://github.com/fastapi/full-stack-fastapi-template/commit/c147a95563ab36eefe2bd587df55d462ef4ad4d5) | A new frontend screen reaches the existing signup endpoint through the auth hook and generated client. The graph should expose that newly reachable path to the `User` model. |
| [Paginate items, `dda7934`](https://github.com/fastapi/full-stack-fastapi-template/commit/dda7934ed8bbf0c3d507fb0335d31e53394b955f) | The frontend call to `ItemsService.readItems` moves into `getItemsQueryOptions`, with the query wired through the new helper. The request still resolves to the existing items endpoint. |
| [Reorder frontend imports, `ccd85b0`](https://github.com/fastapi/full-stack-fastapi-template/commit/ccd85b098ba60de445a7b0062e9af5ffafd16ec7) | The normalized dependency graph yields an empty structural delta for import reordering. |

These revisions give the extractor a cross-layer addition, a local call-graph rewrite, and a zero-change control. Use the controlled fixture above for connector placement, route rebinding, and merge cases.

**Done when** the expected result is written down for every fixture commit and the real pilot repository has an inventory of parseable files, supported relationships, and historical examples by change type.

## 2. Collect Git revisions and file changes

- Accept a local repository, a ref, and an optional revision range. Resolve the ref to a commit SHA at the start of each run.
- Walk the ref's first-parent history from oldest to newest. Keep all parent SHAs in the commit record. For a merge on that timeline, measure the change against its first parent so the graph shows what landed on the selected branch.
- Read trees and blobs from Git objects. Store the commit and tree IDs, parent IDs, timestamps, commit subject, available action labels, and added, modified, deleted, or renamed paths. Treat action labels as optional metadata. Record the earliest available snapshot as the boundary for a shallow history or bounded range.
- Use SQLite for the local index. Cache syntax extraction by blob ID and extractor version for path-independent facts. Resolve imports, symbols, and cross-file bindings in the context of each snapshot. Key index records by revision and extractor configuration so repeat runs can reuse existing results.

**Done when** indexing is read-only and repeatable, the tool can recover a file at any indexed revision, and fixture tests cover the root or range boundary, rename, deletion, and merge cases. [Git revision traversal](https://git-scm.com/docs/git-rev-list.html) · [Git object access](https://git-scm.com/docs/git-cat-file)

## 3. Extract a typed architecture graph

Represent each snapshot as a directed graph. Files and modules provide containment. Symbols and framework adapters provide the relationships that matter for placement.

| Graph facts | Initial coverage |
| --- | --- |
| Containment and references | Modules, files, functions, classes, `CONTAINS`, `IMPORTS`, and resolvable `CALLS` |
| HTTP boundary | Client requests, server routes, `REQUESTS`, and `HANDLED_BY` |
| Persistence boundary | Repositories, ORM models, tables, `USES_MODEL`, and `MAPS_TO` |

Start with Python's AST and the TypeScript compiler API. Use framework adapters to extract mounted routes, supported client calls, and ORM mappings. Match client calls to routes using the HTTP method, normalized path, and configured service identity. Each relationship should carry its source revision, file and line, extraction method, and resolution status. Keep ambiguous references queryable so a missing match remains visible during analysis. [Python AST](https://docs.python.org/3.12/library/ast.html) · [TypeScript compiler API](https://github.com/microsoft/TypeScript/wiki/Using-the-Compiler-API)

Give entities stable IDs across snapshots where the match is reliable. Use qualified symbols within a module or tracked file lineage, and explicit keys for contracts such as service, HTTP method, and mounted path. Record a rename or move when there is evidence for continuity. Keep ordinary source-location changes out of structural equality checks so shifting line numbers leaves the graph topology intact.

**Done when** a graph query can trace the supported fixture path from the frontend through the ORM mapping, cite the source of every link, and expose unresolved or ambiguous links. Confirm that a server-side route change updates the binding even when the client file stays the same.

## 4. Reconstruct structural history

For each transition, compare the normalized graph of a commit with its selected parent. Record added, removed, or changed nodes and edges, including rebindings such as a client request resolving to a different handler. Associate each event with its commit and supporting code locations. Expose both the graph at one commit and the net difference between any two indexed commits.

Start by building each fixture snapshot from cached syntax facts and resolving its links as a whole. This gives a reference implementation for correctness. When profiling shows that resolution or storage dominates, add dependency-aware recomputation or store periodic checkpoints with deltas. Verify optimized results against a full reconstruction of the same revision.

**Done when** stepping through the fixture shows exactly when the connector appeared, what adopted it, and which links were replaced or removed. A formatting-only commit yields an empty structural delta, and repeated indexing yields the same normalized history.

## 5. Embed snapshots and measure observed dynamics

Build a deterministic encoder first. Use a fixed feature layout for typed node counts, directed edge counts, and short relationship patterns such as `handler → service → repository`. Store a project-wide vector for overview and local vectors for modules and dependency neighborhoods. For candidate comparisons, choose shared anchors and a neighborhood rule from the request and the before-graph so each candidate is assessed over comparable scope.

```text
z(c, s)  = encode(graph at commit c within scope s)
Δz(c, s) = z(c, s) − z(parent(c), s)
```

Use one encoder version and feature layout across a trajectory. Store the encoder version, scope, and revision with every vector. Keep the symbolic graph delta beside it so a distance or directional similarity can be traced to concrete changes. Retrieve transitions by action type and nearby architecture when estimating what a typical change looks like. Report the amount of supporting history alongside similarity.

Check whether adding a connector, changing an HTTP binding, and replacing a persistence relationship produce distinguishable local vectors. On held-out history, measure whether these vectors retrieve related transitions better than file-path overlap or action labels alone. A learned relation-aware graph encoder can then be evaluated against the same baseline if the structural vectors lose distinctions that matter.

**First milestone complete when** the CLI can index the fixture and a real pilot repository, display a revision's architecture, and produce a trajectory for a selected area with commit IDs, graph deltas, and comparable embeddings. The fixture must show the expected vector changes for supported architectural edits and a zero structural vector delta for the formatting-only edit.

## 6. Establish a placement baseline

Define a small action schema for a proposed feature. Capture its intent, component type, known contracts, candidate modules, and dependencies the plan explicitly names. An LLM can translate a request into that schema, with symbols and modules resolved against the indexed graph.

For each candidate, retrieve similar historical transitions and inspect its current dependency neighborhood. Rank plausible attachment points and show their precedent. Apply explicit checks where the project has a rule, such as a service-layer boundary or a required route registration. This baseline gives the first useful placement report and a comparator for the learned predictor.

**Done when** the tool can compare two placements for a proposed `CrmConnector` and cite the current rules and historical changes that support its ranking. It should identify where the available history is too sparse for a confident recommendation.

## 7. Train and test the JEPA-style predictor

Create training examples from `(before neighborhood, structured action, after neighborhood)` for historical commits. Prefer plans or issue descriptions available before the change. Where history only provides a patch, derive a coarse action description and hold back the resulting graph edges and other target details. Track that provenance and test on independently written plans to measure how well training examples match actual use.

Start with a frozen graph encoder and a small action-conditioned predictor. Predict the after-state embedding or its residual from the before-state embedding. Use one-step forecasts first. Add a relation-scoring head to propose concrete attachments, such as `CustomerSyncService CALLS CrmConnector`, so a predicted vector produces something a reviewer can inspect. Track which proposed effects were already named in the action and which the model inferred.

Split the real pilot history chronologically and keep related edits together. Compare with carrying the current state forward, tag-only prediction, historical retrieval, and shuffling actions within the same module and tag. Measure after-state delta error, recall for inferred links, and how often an acceptable plan ranks first. For plan ranking, use plausible alternatives for the same feature and label them using review judgments, known constraints, and targeted tests. The actual historical implementation is one observed outcome. Several placements can satisfy a request. [CodeLeWM action-conditioning controls](https://raw.githubusercontent.com/AbdelStark/CodeLeWM/main/docs/papers/codelewm_final_paper.tex)

**Done when** the evaluation shows whether the structured action improves prediction and placement over the baselines on held-out requests. Promote learned placement scores into the report when they add value over retrieval and graph checks.

## 8. Return a review report for people and LLMs

Provide a human-readable report and a JSON representation of the same result. Include the base revision, proposed placements, existing dependency paths, forecast links, relevant historical commits, concerns to investigate, and the evidence and confidence for each claim. Use the graph to make the forecast inspectable and the source references easy to verify.

For the connector example, the report could suggest attaching `CrmConnector` to `CustomerSyncService`, point to an existing connector that uses this pattern, and flag a plan that introduces direct ORM writes in the connector. It should identify the specific dependency and the project rule or precedent behind the concern. When a patch is available, extract its actual graph delta and compare it with the forecast. That comparison supplies feedback for the next evaluation.

**Done when** a reviewer can use the report to choose between two plausible feature plans, verify the cited architecture at the analyzed revision, and check the projected changes against the resulting patch.

## 9–13. Finalize the LLM-assisted workflow

9. Define the evidence and response contracts on top of the saved planning packet. Validate cited graph facts and source locations against the pinned base.
10. Connect one configurable LLM to draft alternatives and produce a cited comparison. Demonstrate the workflow on `pythonQEPest` and the FastAPI pilot.
11. Freeze decisions and forecasts before editing. Validate the implementation in isolation and score the observed graph changes against the saved forecast.
12. Compare the same LLM with source alone, with graph and reuse evidence, with historical forecasts, and with a JEPA forecast. Use fresh tasks and shared checks to measure the effect on plan quality.
13. Release the reproducible review workflow. Enable forecast components according to the evidence from the paired benchmark.

[Detailed implementation plan, evaluation protocol, and release checks](docs/08-review-report/llm-finalization-plan.md)

[Follow-up research on the six JEPA and software world model stages](docs/07-jepa-predictor/research-roadmap.md)
