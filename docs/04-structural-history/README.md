# Step 4 · Structural history

`history` lists the indexed timeline and the Git file changes at each revision. `diff BEFORE AFTER` compares the two graph snapshots and reports added, removed, or moved nodes and relationship changes. Rebinding appears as a removed edge plus a new edge. Compare adjacent revisions to identify when a change landed, or distant revisions for a net difference.

The index keeps a file lineage for the life of the indexed path and carries that lineage across a detected Git rename. Symbols use the file lineage and their qualified names. A deleted file recreated at a later commit receives a new lineage. Lineage starts at the index boundary, so keep that boundary fixed when comparing IDs across runs.

Relationship identity uses its endpoints and type. Source line numbers and import order contribute provenance while the structural comparison uses declarations and links. HTTP bindings are recalculated for each snapshot, including when a server-only edit invalidates a client reference.

The fixture verifies rename continuity, connector deletion, route rebinding, and a merge that adds a route against its first parent. It also verifies that a resumed index produces the same graph as a full run over the same timeline.
