from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from git_advisor.core.graph import Graph, Node, embed, embedding_delta
from git_advisor.core.index import Index
from git_advisor.research.placement import KINDS, RELATIONS, Resolver, array, required_text


@dataclass(frozen=True, order=True)
class Attachment:
    direction: str
    relation: str
    target: str


@dataclass(frozen=True)
class Action:
    label: str
    intent: str
    component: str = ""
    kind: str = ""
    anchor: Node | None = None
    dependencies: tuple[tuple[str, Node], ...] = ()
    contracts: tuple[str, ...] = ()
    provenance: str = "commit_subject"

    def declared(self) -> set[Attachment]:
        edges = {Attachment("outgoing", relation, target.id) for relation, target in self.dependencies}
        if self.anchor is not None and self.anchor.kind not in {"file", "module"}:
            edges.add(Attachment("incoming", "CALLS", self.anchor.id))
        return edges


@dataclass(frozen=True)
class Transition:
    revision: str
    parent: str
    position: int
    before: Graph
    state: list[int]
    delta: list[int]
    attachments: frozenset[Attachment]
    action: Action
    graph_changed: bool


def read_records(path: Path | None, label: str) -> list[dict]:
    if path is None:
        return []
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError(f"{label} must be a JSON array of objects.")
    return records


def learning_module():
    try:
        from git_advisor.research import jepa
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        raise ValueError("Install the predictor dependency with pip install -r requirements-jepa.txt.") from error
    return jepa


def model_path(database: Path, scope: str = ".") -> Path:
    if scope == ".":
        return database.with_suffix(".jepa.npz")
    key = sha256(scope.encode("utf-8")).hexdigest()[:16]
    return database.with_suffix(f".jepa-{key}.npz")


def plans_by_revision(index: Index, records: list[dict]) -> dict[str, dict]:
    plans = {}
    for record in records:
        revision = index.find(required_text(record.get("revision"), "an observed revision for each historical action"))["sha"]
        if revision in plans:
            raise ValueError(f"More than one historical action was supplied for {revision[:7]}.")
        plans[revision] = record
    return plans


def chosen_node(graph: Graph, value, revision: str) -> Node:
    query = required_text(value, "an anchor or dependency in the historical action")
    matches = Resolver(graph).find(query)
    if len(matches) != 1:
        raise ValueError(f"Historical action {revision[:7]} needs a unique before-state node for {query!r}.")
    return matches[0]


def planned_action(record: dict, before: Graph, revision: str) -> Action:
    label = required_text(record.get("action", "feat"), "an action label").lower()
    intent = required_text(record.get("intent"), "a historical feature summary")
    component = required_text(record.get("component_type"), "a historical component type")
    kind = required_text(record.get("kind", "function"), "a node kind").lower()
    if kind not in KINDS:
        raise ValueError(f"Historical action {revision[:7]} has an unsupported node kind.")
    dependencies = []
    for value in array(record, "dependencies"):
        if not isinstance(value, dict):
            raise ValueError("Each historical dependency needs a target and a relation.")
        relation = required_text(value.get("relation", "CALLS"), "a relationship type").upper()
        if relation not in RELATIONS:
            raise ValueError(f"Unknown historical relationship type {relation!r}.")
        dependencies.append((relation, chosen_node(before, value.get("target"), revision)))
    anchor = chosen_node(before, record.get("anchor"), revision) if "anchor" in record else None
    contracts = tuple(required_text(value, "a historical HTTP contract") for value in array(record, "contracts"))
    return Action(label, intent, component, kind, anchor, tuple(dependencies), contracts, "supplied_plan")


def inferred_attachments(before: Graph, after: Graph, action: Action) -> frozenset[Attachment]:
    existing = before.nodes.keys()
    created = after.nodes.keys() - existing
    links = set()
    for source, relation, target in after.edges:
        if relation not in RELATIONS:
            continue
        if source in created and target in existing:
            links.add(Attachment("outgoing", relation, target))
        elif source in existing and target in created:
            links.add(Attachment("incoming", relation, source))
    return frozenset(links - action.declared())


def structure_changed(before: Graph, after: Graph) -> bool:
    if before.nodes.keys() != after.nodes.keys() or before.edges.keys() != after.edges.keys():
        return True
    for key, old in before.nodes.items():
        new = after.nodes[key]
        if (old.kind, old.name, old.path) != (new.kind, new.name, new.path):
            return True
    return False


def transitions(index: Index, through: str | None, scope: str, plans: dict[str, dict]) -> list[Transition]:
    tip = index.find(through)
    rows = index.connection.execute(
        "SELECT graph, sha, position, commit_record FROM git_advisor_snapshots WHERE position <= ? ORDER BY position",
        (tip["position"],),
    )
    previous = None
    observations = []
    seen_plans = set()
    for row in rows:
        current = index.graph(row, scope)
        if previous is not None:
            parent, before, state = previous
            commit = json.loads(row["commit_record"])
            if not commit["parents"] or commit["parents"][0] != parent:
                raise ValueError("The indexed timeline must contain consecutive first-parent snapshots.")
            if row["sha"] in plans:
                action = planned_action(plans[row["sha"]], before, row["sha"])
                seen_plans.add(row["sha"])
            else:
                action = Action(commit["action"] or "unlabeled", commit["subject"])
            after_state = embed(current)
            delta, _ = embedding_delta(after_state, state)
            observations.append(Transition(row["sha"], parent, row["position"], before, state, delta,
                                           inferred_attachments(before, current, action), action,
                                           structure_changed(before, current)))
        else:
            after_state = embed(current)
        previous = row["sha"], current, after_state

    if plans.keys() - seen_plans:
        raise ValueError("Each supplied action must have its parent and observed revision in the selected training history.")
    return observations


def index_identity(index: Index) -> dict:
    stored = index.connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()
    first = index.connection.execute("SELECT sha FROM git_advisor_snapshots ORDER BY position LIMIT 1").fetchone()
    if stored is None or first is None:
        raise ValueError("Index a repository before training a predictor.")
    settings = json.loads(stored[0])
    return {"first_revision": first["sha"], "extractor": settings["extractor"], "paths": settings["paths"]}
