from dataclasses import asdict, dataclass
import json
from math import sqrt
import re
from typing import Iterable

from git_advisor.extractors.base import contract_path
from git_advisor.core.graph import ENCODER_VERSION, Graph, Node, embed, embedding_delta, graph_delta
from git_advisor.core.index import Index


BASELINE_VERSION = "historical-placement-v1"
KINDS = {"function", "class", "file", "module", "endpoint", "orm_model"}
RELATIONS = {"CALLS", "IMPORTS", "MAPS_TO", "MOUNTS", "REQUESTS", "SENDS", "USES_MODEL", "HANDLED_BY"}
HTTP_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE"}
GENERIC_TERMS = {"add", "and", "for", "from", "new", "the", "with", "into", "feature"}


def required_text(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Enter {label}.")
    return value.strip()


def array(record: dict, key: str) -> list:
    value = record.get(key, [])
    if not isinstance(value, list):
        raise ValueError(f"{key} must be an array.")
    return value


def repo_path(path: str) -> str:
    return path.replace("\\", "/").strip("/") or "."


def planned_file_paths(value: list[str]) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("Planned paths must be a list of repository-relative file paths.")
    paths = []
    for item in value:
        path = required_text(item, "a planned file path").replace("\\", "/")
        if any(part in {"", ".", ".."} for part in path.split("/")) or ":" in path or "\0" in path:
            raise ValueError("Use repository-relative file paths without '..' components.")
        paths.append(path)
    return list(dict.fromkeys(paths))


def under(path: str, parent: str) -> bool:
    return parent == "." or path == parent or path.startswith(parent + "/")


def terms(text: str) -> set[str]:
    split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return set(re.findall(r"[^\W_]{2,}", split.lower())) - GENERIC_TERMS


@dataclass(frozen=True)
class Dependency:
    target: str
    relation: str


@dataclass(frozen=True)
class Rule:
    name: str
    source: str
    target: str
    relations: tuple[str, ...]


@dataclass(frozen=True)
class Proposal:
    intent: str
    component_type: str
    kind: str
    action: str
    candidates: tuple[str, ...]
    dependencies: tuple[Dependency, ...]
    contracts: tuple[str, ...]
    rules: tuple[Rule, ...]

    @classmethod
    def parse(cls, record) -> "Proposal":
        if not isinstance(record, dict):
            raise ValueError("The proposal must be a JSON object.")
        intent = required_text(record.get("intent"), "a feature summary")
        component = required_text(record.get("component_type"), "a component type")
        kind = required_text(record.get("kind", "function"), "a node kind").lower()
        action = required_text(record.get("action", "feat"), "an action label").lower()
        if kind not in KINDS:
            raise ValueError(f"Choose a node kind from {', '.join(sorted(KINDS))}.")
        candidates = tuple(dict.fromkeys(required_text(value, "a candidate path or symbol")
                                         for value in array(record, "candidates")))
        if len(candidates) < 2:
            raise ValueError("Enter at least two distinct candidate locations.")

        dependencies = []
        for value in array(record, "dependencies"):
            if not isinstance(value, dict):
                raise ValueError("Each dependency needs a target and a relation.")
            target = required_text(value.get("target"), "a dependency target")
            relation = required_text(value.get("relation", "CALLS"), "a relationship type").upper()
            if relation not in RELATIONS:
                raise ValueError(f"Unknown relationship type {relation!r}.")
            dependency = Dependency(target, relation)
            if dependency not in dependencies:
                dependencies.append(dependency)

        contracts = []
        for value in array(record, "contracts"):
            verb, _, path = required_text(value, "a required HTTP contract").partition(" ")
            if verb.upper() not in HTTP_METHODS or not path.strip().startswith("/"):
                raise ValueError("Write each required HTTP contract as METHOD /mounted/path.")
            contract = f"{verb.upper()} {path.strip()}"
            if contract not in contracts:
                contracts.append(contract)

        rules = []
        for value in array(record, "rules"):
            if not isinstance(value, dict):
                raise ValueError("Each dependency rule needs source and target paths.")
            source = repo_path(required_text(value.get("source"), "a rule source path"))
            target = repo_path(required_text(value.get("target"), "a rule target path"))
            name = required_text(value.get("name", f"{source} → {target}"), "a rule name")
            relations = tuple(required_text(rel, "a rule relationship type").upper()
                              for rel in array(value, "relations"))
            if set(relations) - RELATIONS:
                raise ValueError(f"Rule {name!r} contains an unknown relationship type.")
            rules.append(Rule(name, source, target, relations))
        return cls(intent, component, kind, action, candidates, tuple(dependencies), tuple(contracts), tuple(rules))


class Resolver:
    def __init__(self, graph: Graph):
        self.graph = graph

    def find(self, query: str) -> list[Node]:
        direct = self.graph.nodes.get(query)
        if direct:
            return [direct]
        path = repo_path(query)
        paths = [node for node in self.graph.nodes.values() if node.path == path and node.kind in {"module", "file"}]
        if paths:
            return paths
        source, separator, name = query.replace("\\", "/").partition("::")
        return [node for node in self.graph.nodes.values()
                if (node.path == source and node.name == name if separator else node.name == query)]


@dataclass(frozen=True)
class Anchor:
    node: Node
    ids: frozenset[str]

    @classmethod
    def from_node(cls, graph: Graph, node: Node) -> "Anchor":
        ids = {node.id}
        if node.kind in {"module", "file"}:
            ids.update(other.id for other in graph.nodes.values() if under(other.path, node.path))
        return cls(node, frozenset(ids))

    def includes(self, node: Node) -> bool:
        return node.id in self.ids or (self.node.kind in {"module", "file"} and under(node.path, self.node.path))


def issue(code: str, message: str, evidence: Iterable[Node] = (), severity: str = "review") -> dict:
    return {"code": code, "message": message, "severity": severity, "evidence": [asdict(node) for node in evidence]}


def resolve(resolver: Resolver, query: str, role: str) -> tuple[Node | None, dict | None]:
    matches = resolver.find(query)
    if len(matches) == 1:
        return matches[0], None
    if matches:
        return None, issue(f"ambiguous_{role}", f"{query!r} matches several indexed nodes. Use a path or path::symbol.", matches)
    return None, issue(f"unresolved_{role}", f"{query!r} could not be resolved at the base revision.")


def contract_findings(graph: Graph, contracts: tuple[str, ...]) -> list[dict]:
    findings = []
    endpoints = [node for node in graph.nodes.values() if node.kind == "endpoint"]
    for contract in contracts:
        verb, path = contract.split(" ", 1)
        exact = [node for node in endpoints if node.name == contract]
        matches = exact or [node for node in endpoints if node.name.startswith(verb + " ")
                            and contract_path(node.name.split(" ", 1)[1]) == contract_path(path)]
        if not matches:
            findings.append(issue("missing_contract", f"Required contract {contract} was not found in the indexed routes."))
        elif len(matches) > 1 or sum(edge.relation == "HANDLED_BY" and edge.source == matches[0].id
                                     for edge in graph.edges.values()) > 1:
            findings.append(issue("ambiguous_contract", f"Required contract {contract} resolves to multiple handlers.", matches))
    return findings


def rule_findings(anchor: Anchor, dependencies: list[tuple[Dependency, Node]], rules: tuple[Rule, ...]) -> list[dict]:
    return [issue("prohibited_dependency", f"{rule.name}: {anchor.node.path} → {target.path} ({dependency.relation}).",
                  [anchor.node, target], "blocked")
            for rule in rules for dependency, target in dependencies
            if under(anchor.node.path, rule.source) and under(target.path, rule.target)
            and (not rule.relations or dependency.relation in rule.relations)]


def scope_keys(graph: Graph, anchors: list[Anchor]) -> set[str]:
    seeds = {node.id for node in graph.nodes.values() if any(anchor.includes(node) for anchor in anchors)}
    neighbors = {node for source, relation, target in graph.edges if relation != "CONTAINS"
                 for origin, node in ((source, target), (target, source)) if origin in seeds}
    return seeds | neighbors


def projected_delta(base: Graph, placement: Anchor, proposal: Proposal,
                    dependencies: list[tuple[Dependency, Node]]) -> list[int]:
    anchor = placement.node
    node = "proposal::new_component"
    after = Graph(dict(base.nodes), dict(base.edges))
    after.add_node(node, proposal.kind, proposal.component_type, anchor.path, anchor.line)
    relation = "CONTAINS" if anchor.kind in {"module", "file"} else "CALLS"
    after.add_edge(anchor.id, relation, node, anchor.path, anchor.line, "proposal")
    for dependency, target in dependencies:
        after.add_edge(node, dependency.relation, target.id, anchor.path, anchor.line, "proposal")
    return embedding_delta(embed(after), embed(base))[0]


def cosine(left: list[int], right: list[int]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    if dot <= 0:
        return 0.0
    scale = sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    return min(1.0, dot / scale)


def events(delta: dict, before: Graph, after: Graph) -> list[dict]:
    result = []
    for change, graph in (("added", after), ("removed", before)):
        for edge in delta[f"{change}_edges"]:
            result.append({"change": change, "relation": edge["relation"], "path": edge["path"],
                           "line": edge["line"], "source": asdict(graph.nodes[edge["source"]]),
                           "target": asdict(graph.nodes[edge["target"]])})
        for node in delta[f"{change}_nodes"]:
            result.append({"change": change, "relation": None, "path": node["path"],
                           "line": node["line"], "source": node, "target": None})
    for pair in delta["changed_nodes"]:
        node = pair["after"]
        result.append({"change": "changed", "relation": None, "path": node["path"],
                       "line": node["line"], "source": node, "target": None,
                       "previous_path": pair["before"]["path"]})
    return result


def precedent(anchor: Anchor, proposed: list[int], observed: list[int], changes: list[dict],
              commit: dict, proposal: Proposal, intent_terms: set[str]) -> dict | None:
    local = [event for event in changes if anchor.includes(Node(**event["source"]))
             or (event["relation"] == "CONTAINS" and anchor.includes(Node(**event["target"])))]
    if not local:
        return None
    change_paths = {event["path"] for event in changes}
    path_overlap = len({event["path"] for event in local}) / len(change_paths)
    action_match = float(commit["action"] == proposal.action)
    alignment = cosine(proposed, observed)
    topic_terms = terms(commit["subject"])
    for event in local:
        topic_terms.update(terms(event["source"]["name"]))
        if event["target"]:
            topic_terms.update(terms(event["target"]["name"]))
    topic = len(topic_terms & intent_terms) / max(1, len(intent_terms))
    score = .35 * path_overlap + .15 * action_match + .35 * alignment + .15 * topic
    evidence = sorted(local, key=lambda item: (item["relation"] in {None, "CONTAINS"}, item["path"], item["line"]))
    cited = [event | {"revision": commit["parents"][0] if event["change"] == "removed" else commit["sha"]}
             for event in evidence[:6]]
    return {"sha": commit["sha"], "subject": commit["subject"], "action": commit["action"],
            "score": round(score, 4), "path_overlap": round(path_overlap, 4), "action_match": bool(action_match),
            "delta_similarity": round(alignment, 4), "intent_overlap": round(topic, 4), "changes": cited}


def evaluate(index: Index, revision: str | None, proposal: Proposal) -> dict:
    from git_advisor.research.direction import Change, action_tag, estimate, normalized

    row = index.find(revision)
    base = index.graph(row)
    resolver = Resolver(base)
    concerns = contract_findings(base, proposal.contracts)
    dependencies = []
    for dependency in proposal.dependencies:
        target, concern = resolve(resolver, dependency.target, "dependency")
        if target:
            dependencies.append((dependency, target))
        else:
            concerns.append(concern)

    reports = []
    anchors = []
    resolved = set()
    for query in proposal.candidates:
        node, concern = resolve(resolver, query, "candidate")
        if node and node.id in resolved:
            concern = issue("duplicate_candidate", f"{query!r} resolves to a location already in the proposal.", [node])
            node = None
        if node:
            resolved.add(node.id)
        anchor = Anchor.from_node(base, node) if node else None
        findings = rule_findings(anchor, dependencies, proposal.rules) if anchor else [concern]
        reports.append({"candidate": query, "anchor": asdict(node) if node else None, "concerns": findings,
                        "blocked": any(finding["severity"] == "blocked" for finding in findings), "precedents": []})
        anchors.append(anchor)

    scope = [anchor for anchor in anchors if anchor is not None]
    scope.extend(Anchor.from_node(base, target) for _, target in dependencies)
    scoped_base = base.induced(scope_keys(base, scope))
    vectors = [projected_delta(scoped_base, anchor, proposal, dependencies) if anchor else None for anchor in anchors]
    intent_terms = terms(f"{proposal.component_type} {proposal.intent}")
    structural_commits = 0
    history = index.connection.execute(
        "SELECT graph, commit_record FROM git_advisor_snapshots WHERE position < ? ORDER BY position", (row["position"],)
    )
    previous = None
    directions = []
    for snapshot in history:
        current = index.graph(snapshot)
        if previous is not None and scope:
            keys = scope_keys(previous, scope) | scope_keys(current, scope)
            before, after = previous.induced(keys), current.induced(keys)
            changes = events(graph_delta(before, after), before, after)
            if changes:
                structural_commits += 1
                commit = json.loads(snapshot["commit_record"])
                observed = embedding_delta(embed(after), embed(before))[0]
                if any(observed):
                    tag, provenance = action_tag(commit)
                    directions.append(Change(commit["position"], commit["sha"], commit["subject"], tag, provenance,
                                             normalized(dict(enumerate(observed)))))
                for report, anchor, vector in zip(reports, anchors, vectors, strict=True):
                    if anchor:
                        match = precedent(anchor, vector, observed, changes, commit, proposal, intent_terms)
                        if match:
                            report["precedents"].append(match)
        previous = current

    for report, vector in zip(reports, vectors, strict=True):
        matches = sorted(report["precedents"], key=lambda match: match["score"], reverse=True)
        strongest = matches[:3]
        report["matching_commits"] = len(matches)
        report["evidence"] = "supported" if len(matches) >= 3 else "limited" if matches else "none"
        report["score"] = round(sum(match["score"] for match in strongest) / len(strongest), 4) if strongest else None
        report["controls"] = {signal: max((match[signal] for match in matches), default=None)
                              for signal in ("path_overlap", "action_match", "delta_similarity")}
        report["precedents"] = strongest
        if vector is not None:
            report["architecture_direction"] = estimate(dict(enumerate(vector)), directions, row["position"] - 1, proposal.action)
    reports.sort(key=lambda report: (report["anchor"] is None, report["blocked"], report["score"] is None,
                                    -(report["score"] or 0)))
    return {"revision": row["sha"], "baseline": BASELINE_VERSION, "encoder": ENCODER_VERSION,
            "proposal": asdict(proposal), "history_transitions": max(0, row["position"] - 1),
            "structural_commits": structural_commits, "concerns": concerns, "candidates": reports}
