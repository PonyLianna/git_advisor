# Step 8 · Human and LLM review report

The implementation target is a shared JSON result and a human-readable rendering. Every report is anchored to a base commit and identifies the proposal and analyzed scope. Each candidate has its intended dependencies, ranked likely attachments, relevant historical commits, and concerns tied to a graph fact or project rule.

Attach a source path and line to current facts, a commit SHA to precedents, and a model or heuristic version to forecasts. Include candidate score, evidence count, and a status for unresolved references where available. This lets the reviewer verify the context behind a suggestion and lets an LLM cite the evidence in its explanation.

For a completed patch, compare the forecast with the graph delta and record which predicted links appeared. Use that evidence to improve the placement and prediction evaluation over successive features.

[LLM integration, evaluation, and release plan](llm-finalization-plan.md)

[Install and run the v1 workflow](release.md)

[Compare generated patches with and without graph context](llm-code-generation.md)
