# Step 6 · Historical placement baseline

The placement baseline compares candidate attachment points before a patch exists. Use **Place a feature** in the graph viewer or pass a JSON proposal to the CLI.

```powershell
python -m jepa_git --db .pilot/fixture.sqlite placement fixtures/placement-proposal.json
```

## Proposal

- `intent` and `component_type` describe the feature. `kind` is the planned graph node kind and defaults to `function`. `action` defaults to `feat`.
- `candidates` contains at least two locations. A location can be a repository-relative path, a unique symbol, `path::qualified_symbol`, or a graph node ID. File and directory placements model containment. Symbol placements model a call from the selected symbol to the proposed component.
- `dependencies` lists outgoing relationships using `relation` and `target`. The viewer accepts a line such as `CALLS backend/app/repository.py::save_customer`.
- `contracts` lists HTTP endpoints that the plan expects to exist at the selected revision. Use a method and mounted path, such as `POST /api/v1/customers/import`.
- `rules` lists prohibited source and target path pairs. Each rule can name the affected `relations` in JSON. Omitting the relation list applies the pair to every declared dependency. The viewer accepts `source → target`.

## Ranking and evidence

The tool resolves the proposed anchors against the base graph and compares all candidates in the same scope, including their declared dependencies and one-hop neighbors. It uses stable node identities to retrieve precedents across detected file renames. Only transitions strictly earlier than the selected base commit contribute to the ranking.

For each candidate it adds the proposed component and declared links to an in-memory graph, then encodes the resulting change with the existing graph encoder. This projected delta describes the supplied plan. It supplies a comparison query for earlier changes, while the Git graph supplies the observed evidence. A precedent must have changed a fact owned by the candidate's scope, such as an outgoing relationship, a contained node, or the anchor itself.

Each precedent gets a weighted similarity from changed path overlap (35%), action match (15%), positive cosine similarity between the planned and observed deltas (35%), and overlap with the proposal's words (15%). The candidate score is the mean of its best three available precedents. JSON exposes the strongest individual path, action, and vector controls, and each precedent includes its score inputs and source evidence. These heuristic scores are comparable within a proposal and express historical similarity. One or two matching commits yield limited history. With zero matches the score is empty.

Explicit rule conflicts sort behind resolved candidates that satisfy the rules. Unresolved candidates and dependencies, along with missing or ambiguous indexed routes, are reported as findings. Source locations for removals refer to the parent revision, where the removed fact was present. Use the cited commit and source facts to judge whether the historical match supports a new change or supplies a counterexample.

## Verified example

The [CRM connector proposal](../../fixtures/placement-proposal.json) ranks the backend sync service first. Its strongest precedent is the fixture commit that connected the CRM source, before the service moved. The browser placement has zero matching commits and conflicts with the proposal's explicit rule against calling backend persistence directly from the frontend. At the earlier service-move revision, the same backend placement has one matching commit and the proposed `/import` contract is absent from that snapshot.
