"""Build a revision-pinned reuse shortlist with source and graph evidence."""

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
import json
from math import sqrt
from pathlib import Path

from git_advisor.research.placement import repo_path, required_text, terms
from git_advisor.research.reuse_contract import RETURN_SHAPES, check_invocation, check_return_shape


SHORTLIST_SIZE = 8


@dataclass(frozen=True)
class ReusePlan:
    revision: str
    intent: str
    anchor: str | None
    positional: int
    keywords: tuple[str, ...]
    return_shape: str

    @classmethod
    def from_record(cls, data):
        if not isinstance(data, dict) or data.keys() - set(cls.__dataclass_fields__):
            raise ValueError("Provide a reuse plan with a revision, intent, and call contract.")
        revision = required_text(data.get("revision"), "an indexed revision")
        intent = required_text(data.get("intent"), "the intended behavior")
        anchor = data.get("anchor")
        anchor = repo_path(required_text(anchor, "a repository-relative anchor")) if anchor is not None else None
        positional = data.get("positional")
        keywords = data.get("keywords", [])
        shape = data.get("return_shape", "any")
        if type(positional) is not int or not 0 <= positional <= 32:
            raise ValueError("Enter a positional argument count from 0 to 32.")
        if (not isinstance(keywords, list) or len(keywords) > 32
                or any(not isinstance(name, str) or not name.isidentifier() for name in keywords)
                or len(set(keywords)) != len(keywords)):
            raise ValueError("Enter up to 32 distinct Python keyword argument names.")
        if not isinstance(shape, str) or shape not in RETURN_SHAPES:
            raise ValueError("Select a supported return shape.")
        return cls(revision, intent, anchor, positional, tuple(sorted(keywords)), shape)


def graph_evidence(graph, anchor: str | None) -> tuple[dict, dict, bool]:
    callers, adjacent = defaultdict(list), defaultdict(set)
    for edge in graph.edges.values():
        if edge.relation not in {"CALLS", "IMPORTS"}:
            continue
        source, target = graph.nodes[edge.source], graph.nodes[edge.target]
        if edge.relation == "CALLS":
            callers[(target.path, target.name, target.line)].append(
                {"path": edge.path, "line": edge.line, "symbol": source.name, "method": edge.method})
        if source.path != target.path:
            adjacent[source.path].add(target.path)
            adjacent[target.path].add(source.path)
    start = {node.path for node in graph.nodes.values() if anchor is not None and node.path == anchor}
    distance = dict.fromkeys(start, 0)
    queue = deque(start)
    while queue:
        path = queue.popleft()
        for neighbor in adjacent[path] - distance.keys():
            distance[neighbor] = distance[path] + 1
            queue.append(neighbor)
    return callers, distance, bool(start)


def shortlist(plan: ReusePlan, catalog: dict, graph, source: str, sha: str, examples: list[dict]) -> dict:
    callers, distance, anchor_found = graph_evidence(graph, plan.anchor)
    query = terms(plan.intent)
    checked = next((example["checks"] for example in examples
                    if ReusePlan.from_record(example["plan"]) == plan), {})
    if not query:
        raise ValueError("Describe the operation with searchable terms.")
    ranked = []
    for card in catalog["cards"]:
        name = terms(card["name"])
        description = terms(card["description"]) | name
        shared = query & description
        if not shared and card["ref"] not in checked:
            continue
        nearby = distance.get(card["path"])
        uses = sorted(callers.get((card["path"], card["name"], card["line"]), ()),
                      key=lambda row: (distance.get(row["path"], float("inf")), row["path"], row["line"]))
        score = len(shared) / sqrt(len(query) * len(description)) if shared else 0.
        score += .10 * len(query & name)
        if nearby is not None:
            score += .08 / (1 + nearby)
        ranked.append((score, card, uses, nearby, sorted(shared)))
    fits, uncertain, rejected = [], [], []
    for score, card, uses, nearby, shared in sorted(ranked, key=lambda row: (-row[0], row[1]["ref"])):
        binding = check_invocation(card["signature"], plan.positional, plan.keywords)
        shape = check_return_shape(card["signature"], plan.return_shape)
        behavior = checked.get(card["ref"], {"status": "untested"})
        row = card | {"score": round(score, 4), "matched_terms": shared, "anchor_hops": nearby,
                      "callers": uses[:5], "caller_count": len(uses), "binding": asdict(binding),
                      "return_check": shape, "behavior": behavior}
        if not binding.compatible or shape == "mismatch" or behavior["status"] == "failed":
            rejected.append(row)
        elif shape == "unknown":
            uncertain.append(row)
        else:
            fits.append(row)
    fits.sort(key=lambda row: row["behavior"]["status"] != "passed")
    rejected.sort(key=lambda row: row["behavior"]["status"] != "failed")
    return {"schema": "reuse-evidence-v1", "source": source, "base_sha": sha, "plan": asdict(plan),
            "anchor_found": anchor_found, "coverage": {"language": "python", "symbols": "top-level synchronous functions",
            "python_files": catalog["python_files"], "skipped_files": catalog["skipped_files"][:12],
            "skipped_file_count": len(catalog["skipped_files"]), "callables": len(catalog["cards"]),
            "matched": len(ranked), "fits": len(fits), "uncertain": len(uncertain), "rejected": len(rejected)},
            "candidates": (fits + uncertain)[:SHORTLIST_SIZE], "rejected": rejected[:SHORTLIST_SIZE]}


def load_examples(path: Path | None) -> list[dict]:
    if path is None:
        return []
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != "reuse-validation-v1":
        raise ValueError("Expected a reuse-validation-v1 report.")
    return report["examples"]
