"""Audit the Flask JSON alias misresolution in the frozen paired benchmark."""

import argparse
import ast
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from fixtures.benchmark_llm_pairs import added_architecture_findings, decision_summary, forecast_summary, registration
from fixtures.verify_prospective_residual import graph_at, graph_hash
from git_advisor.git import Repository, decode
from git_advisor.graph_actions import parse_operation, score
from git_advisor.llm_review import read, save


FLASK_JSON = "src/flask/json/__init__.py"
JSON_TASKS = {"flask-json-load-text", "flask-json-dump-without-file"}


def remove_misresolved_json_calls(graph, repo: Repository, revision: str) -> list[dict]:
    text = decode(repo.run("show", f"{revision}:{FLASK_JSON}"))
    module = ast.parse(text)
    imports = {item.asname: statement.lineno for statement in module.body if isinstance(statement, ast.Import)
               for item in statement.names if item.name == "json" and item.asname}
    rebound = {node.id for node in ast.walk(module) if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))}
    calls_by_line = defaultdict(list)
    for node in ast.walk(module):
        if isinstance(node, ast.Call):
            calls_by_line[node.lineno].append(node.func)
    removed = []
    for key, edge in list(graph.edges.items()):
        target = graph.nodes[edge.target]
        if edge.relation != "CALLS" or edge.path != FLASK_JSON or target.path != FLASK_JSON:
            continue
        calls = calls_by_line[edge.line]
        if len(calls) != 1:
            continue
        callee = calls[0]
        if (isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name) and callee.value.id in imports
                and callee.value.id not in rebound and callee.attr == target.name):
            removed.append({"revision": revision, "path": edge.path, "line": edge.line, "callee": ast.unparse(callee),
                            "alias_import_line": imports[callee.value.id], "resolved_as": target.name,
                            "source": graph.nodes[edge.source].name})
            del graph.edges[key]
    return removed


def audit(pilot: Path, output: Path) -> dict:
    spec, registration_sha = registration(output)
    raw_file = output / "report.json"
    raw_bytes = raw_file.read_bytes()
    original = json.loads(raw_bytes)
    if spec["cohort"] != "jepa-disagreement" or original["registration_sha256"] != registration_sha:
        raise ValueError("Use the scored frozen disagreement cohort.")
    root = pilot / "llm-jepa-disagreement-outcomes"
    capture = read(root / "capture.json")
    outcomes = read(root / "report.json")
    cases = original["cases"]
    revisions = []
    for key in sorted(JSON_TASKS):
        case, task = cases[key], capture["projects"][key]
        if spec["cases"][key]["capture_sha256"] != outcomes["capture_sha256"]:
            raise ValueError("Use the exact committed outcomes referenced by the study.")
        scope, base = task["scope"], task["base"]
        repo = Repository(root / key / "baseline", allow_lazy_fetch=False)
        before = graph_at(repo, base, scope)
        if graph_hash(before) != task["base_graph_sha256"]:
            raise ValueError(f"The original graph changed for {key}.")
        revisions.extend(remove_misresolved_json_calls(before, repo, base))
        plans = {plan["id"]: plan for plan in task["alternatives"]}
        for row in outcomes["outcomes"]:
            if row["task_id"] != key:
                continue
            name, child = row["id"], row["revision"]
            checkout = Repository(root / key / name, allow_lazy_fetch=False)
            after = graph_at(checkout, child, scope)
            revisions.extend(remove_misresolved_json_calls(after, checkout, child))
            checks = added_architecture_findings(before, after)
            case["architecture_findings"][name] = checks
            case["architecture_passed"][name] = not any(checks.values())
            projected = plans[name]["projected"]
            ops = tuple(parse_operation(item["operation"]) for item in projected["facts"])
            observed = score(before, after, ops)
            if not row["validation"]["passed"] or observed["fulfilled"] != row["fulfilled"]:
                raise ValueError("The source audit must preserve acceptance and declaration fulfillment.")
            case["observed_facts"][name] = observed["total"]
            case["actual_residuals"][name] = observed["residual"]
        feasible = [size for name, size in case["observed_facts"].items() if case["architecture_passed"][name]]
        for answer in case["answers"].values():
            selected = answer["selected"]
            accepted = answer["functional"] and case["architecture_passed"][selected]
            answer.update(passed=accepted, regret=case["observed_facts"][selected] - min(feasible) if accepted else None)
    groups = defaultdict(dict)
    for key, case in cases.items():
        groups[case["forecast_stratum"]["status"]][key] = case
    arms = tuple(spec["arms"])
    return {"schema": "paired-llm-disagreement-source-audit-v1", "raw_report_sha256": sha256(raw_bytes).hexdigest(),
            "registration_sha256": registration_sha, "removed_edges": revisions, "cases": cases,
            "summary": {arm: decision_summary([case["answers"][arm] for case in cases.values()]) for arm in arms},
            **forecast_summary(list(cases.values())),
            "strata": {name: {"tasks": list(group), **forecast_summary(list(group.values())),
                              "decisions": {arm: decision_summary([case["answers"][arm] for case in group.values()])
                                            for arm in arms}} for name, group in groups.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--output", type=Path, required=True, help="directory with the frozen model reviews and original grade")
    args = parser.parse_args()
    report = audit(args.pilot, args.output)
    save(args.output / "source-audit.json", report)
    print(json.dumps({"summary": report["summary"], "strata": report["strata"]}, indent=2))
