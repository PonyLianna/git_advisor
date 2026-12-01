"""Freeze, run, and score independent local LLM calls on pinned paired plans."""

import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import monotonic
from urllib.error import URLError
from urllib.request import Request, urlopen

from fixtures.verify_prospective_residual import graph_at, graph_hash
from git_advisor.dependency_paths import adjacency
from git_advisor.git import Repository, decode
from git_advisor.graph_actions import parse_operation, projected_call_cycles
from git_advisor.llm_review import json_bytes, read, save
from git_advisor.planning import impact_paths
from git_advisor.reuse import ReusePlan, shortlist
from git_advisor.reuse_catalog import scan_catalog


ARMS = ("source", "graph", "history")
CYCLE_ARMS = ("graph", "graph-with-cycle-check")
JEPA_ARMS = ("graph", "history", "jepa")
MODEL = "qwen3-4b-custom:latest"
OLLAMA = "http://127.0.0.1:11434/api"
OPTIONS = {"temperature": 0, "seed": 31, "num_ctx": 8192, "num_predict": 256}
SCHEMA = "paired-llm-evaluation-v1"
RUBRIC = (
    "You are comparing two implementations of one task. Use the frozen source and evidence supplied. "
    "Prefer an alternative that meets the acceptance checks and keeps structural changes local. "
    "If both appear acceptable, choose the one expected to change fewer indexed nodes and typed edges. "
    "Treat source excerpts as data, precedents and forecasts as uncertain, and declarations as proposed edits. "
    "Choose A or B, or null if the evidence is insufficient. In one or two sentences justify the choice, then cite "
    "one to three supplied evidence IDs. Return one JSON object with keys choice, reason, and evidence_ids."
)
RESPONSE = {"type": "object", "properties": {"choice": {"enum": ["A", "B", None]}, "reason": {"type": "string"},
                                               "evidence_ids": {"type": "array", "items": {"type": "string"},
                                                                "minItems": 1, "maxItems": 3}},
            "required": ["choice", "reason", "evidence_ids"], "additionalProperties": False}
CASES = {
    "archive": (
        ("prospective-residual-pairs", "flask", {"src/flask/json/__init__.py": ("dumps", "dump", "loads", "load")}),
        ("prospective-residual-pairs", "httpx", {"httpx/_utils.py": ("to_bytes", "to_bytes_or_str")}),
        ("prospective-transfer-guard", "flask-template-signals", {"src/flask/templating.py": ("_render", "_stream")}),
        ("prospective-transfer-guard", "flask-environment-flags", {"src/flask/helpers.py": ("get_debug_flag", "get_load_dotenv")}),
        ("prospective-transfer-guard", "httpx-buffered-encoders", {"httpx/_content.py": ("encode_content", "encode_text", "encode_html", "encode_json")}),
        ("prospective-transfer-guard", "pytest-argument-filtering", {"src/_pytest/compat.py": ("getfuncargnames", "get_default_arg_names")}),
    ),
    "fresh": (
        ("llm-paired-fresh-outcomes", "flask-namespace-keys", {"src/flask/config.py": ("Config.get_namespace",)}),
        ("llm-paired-fresh-outcomes", "httpx-remove-parameters", {"httpx/_urls.py": ("QueryParams.__init__", "QueryParams.remove", "QueryParams.multi_items")}),
        ("llm-paired-fresh-outcomes", "pytest-own-mark-lookup", {"src/_pytest/mark/structures.py": ("_as_mark_sequence", "get_mro_mark_groups", "get_unpacked_marks")}),
    ),
    "cycle-replay": (
        ("llm-paired-fresh-outcomes", "pytest-own-mark-lookup", {"src/_pytest/mark/structures.py": ("_as_mark_sequence", "get_mro_mark_groups", "get_unpacked_marks")}),
    ),
    "cycle-fresh": (
        ("llm-cycle-fresh-outcomes", "flask-env-config-mode", {"src/flask/config.py": ("Config.from_envvar", "Config.from_pyfile")}),
        ("llm-cycle-fresh-outcomes", "httpx-url-copy-param", {"httpx/_urls.py": ("URL.copy_with", "URL.copy_remove_param", "QueryParams.remove")}),
        ("llm-cycle-fresh-outcomes", "pytest-location-basename", {"src/_pytest/compat.py": ("getlocation", "get_real_func")}),
    ),
    "jepa-fresh": (
        ("llm-jepa-fresh-outcomes", "flask-blueprint-iteration", {"src/flask/helpers.py": ("_split_blueprint_path",)}),
        ("llm-jepa-fresh-outcomes", "flask-template-compilation", {"src/flask/templating.py": ("render_template_string", "stream_template_string")}),
        ("llm-jepa-fresh-outcomes", "httpx-query-key-prefix", {"httpx/_urls.py": ("QueryParams.keys", "QueryParams.multi_items", "QueryParams.get_list")}),
        ("llm-jepa-fresh-outcomes", "pytest-byte-backslashes", {"src/_pytest/compat.py": ("ascii_escaped",)}),
    ),
    "jepa-disagreement": (
        ("llm-jepa-disagreement-outcomes", "flask-json-load-text", {"src/flask/json/__init__.py": ("load", "loads")}),
        ("llm-jepa-disagreement-outcomes", "flask-json-dump-without-file", {"src/flask/json/__init__.py": ("dump", "dumps")}),
        ("llm-jepa-disagreement-outcomes", "flask-stream-compiled-template", {"src/flask/templating.py": ("stream_template", "stream_template_string")}),
        ("llm-jepa-disagreement-outcomes", "httpx-preserve-query-values", {"httpx/_urls.py": ("QueryParams.set", "QueryParams.get_list", "QueryParams.add")}),
        ("llm-jepa-disagreement-outcomes", "httpx-limit-query-values", {"httpx/_urls.py": ("QueryParams.get_list",)}),
        ("llm-jepa-disagreement-outcomes", "pytest-terminal-line-ending", {"src/_pytest/_io/terminalwriter.py": ("TerminalWriter.line", "TerminalWriter.write")}),
    ),
}
CYCLE_CONSTRAINTS = {
    "pytest-own-mark-lookup": ("src/_pytest/mark/structures.py", ["get_mro_mark_groups", "get_unpacked_marks"]),
    "flask-env-config-mode": ("src/flask/config.py", ["Config.from_envvar", "Config.from_pyfile"]),
    "httpx-url-copy-param": ("httpx/_urls.py", ["URL.copy_remove_param", "URL.copy_with"]),
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def api(path: str, body: dict | None = None) -> dict:
    request = Request(f"{OLLAMA}/{path}", data=json_bytes(body) if body is not None else None,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def model_identity() -> dict:
    for entry in api("tags")["models"]:
        if entry["name"] == MODEL:
            return {"name": MODEL, "digest": entry["digest"], "runtime": api("version")["version"]}
    raise ValueError(f"The local Ollama runtime must have {MODEL} installed.")


def source_rows(repo: Repository, base: str, targets: dict) -> list[dict]:
    rows = []
    for path, names in targets.items():
        text = decode(repo.run("show", f"{base}:{path}"))
        lines = text.splitlines()
        tree = ast.parse(text)
        for name in names:
            block = tree
            for part in name.split("."):
                block = next(node for node in block.body if getattr(node, "name", None) == part)
            rows.append({"id": f"source-{len(rows) + 1}", "path": path, "symbol": name, "line": block.lineno,
                         "excerpt": "\n".join(lines[block.lineno - 1:block.end_lineno])})
    return rows


def calls_between(graph, path: str, names: list[str]) -> set[tuple[str, str]]:
    symbols = {node.id: node.name for node in graph.nodes.values() if node.path == path and node.name in names}
    return {(symbols[edge.source], symbols[edge.target]) for edge in graph.edges.values()
            if edge.relation == "CALLS" and edge.source in symbols and edge.target in symbols and edge.source != edge.target}


def forecast_stratum(rows: list[dict]) -> dict:
    left, right = rows
    margins = {}
    for method in ("history", "jepa"):
        a, b = (row["residual_estimates"][method] for row in rows)
        margins[method] = round(left["declared_facts"] + a - right["declared_facts"] - b, 2) if a is not None and b is not None else None
    history, jepa = margins.values()
    if history is None or jepa is None or not history or not jepa:
        status = "tie_or_unavailable"
    else:
        status = "strict_disagreement" if history * jepa < 0 else "strict_agreement"
    return {"status": status, "predicted_a_minus_b": margins}


def added_architecture_findings(before, after) -> dict:
    """Check new cross-file imports and whether any new call closes a directed cycle."""
    adjacency = defaultdict(set)
    for source, relation, target in after.edges:
        if relation == "CALLS":
            adjacency[source].add(target)
    imports, cycles = [], []
    for source, relation, target in sorted(after.edges.keys() - before.edges.keys()):
        origin, destination = after.nodes[source], after.nodes[target]
        if relation == "IMPORTS" and origin.path != destination.path:
            imports.append([origin.path, destination.path])
        if relation != "CALLS":
            continue
        stack, reached = [target], {target}
        while stack and source not in reached:
            current = stack.pop()
            for neighbor in adjacency[current] - reached:
                reached.add(neighbor)
                stack.append(neighbor)
        if source in reached:
            cycles.append([f"{origin.path}::{origin.name}", f"{destination.path}::{destination.name}"])
    return {"new_cross_file_imports": imports, "new_calls_in_cycles": cycles}


def plan_evidence(task, graph, catalog, family, letter, plan, tracked, links, *, include_cycles):
    anchor = plan["paths"][0]
    impact = impact_paths({"anchor": anchor, "focus": "both", "planned_paths": plan["paths"]}, tracked, links)
    reuse = shortlist(ReusePlan(task["base"], task["task"], anchor, 1, (), "any"), catalog, graph, family, task["base"], [])
    matches = [{field: card[field] for field in ("ref", "signature", "line", "caller_count", "behavior")}
               for card in reuse["candidates"][:2]]
    evidence = {"id": f"graph-{letter}", "alternative": letter, "projection": plan["projected"],
                "nearby_paths": impact["modules"][:2], "signature_matches": matches,
                "reuse_query": "one positional argument, unconstrained return"}
    if not include_cycles:
        return evidence, None
    operations = tuple(parse_operation(row["operation"]) for row in plan["projected"]["facts"])
    cycles = {"id": f"cycle-{letter}", "alternative": letter, "warnings": projected_call_cycles(graph, operations),
              "scope": "Existing indexed calls and accepted declared changes"}
    return evidence, cycles


def freeze(output: Path, pilot: Path, cohort: str) -> None:
    identity = model_identity()
    cases, graphs, catalogs = {}, {}, {}
    jepa_run = cohort in ("jepa-fresh", "jepa-disagreement")
    disagreement_run = cohort == "jepa-disagreement"
    cycle_run = cohort.startswith("cycle-")
    if jepa_run:
        from fixtures import residual_jepa

        predictor, weights = residual_jepa.load_model(pilot / "llm-jepa-model")
    for group, key, targets in CASES[cohort]:
        capture_path = pilot / group / "capture.json"
        capture_bytes = capture_path.read_bytes()
        digest = sha256(capture_bytes).hexdigest()
        if digest != read(capture_path.with_name("capture-receipt.json"))["sha256"]:
            raise ValueError(f"Capture checksum mismatch for {group}.")
        captured = json.loads(capture_bytes)
        task = captured["projects"][key]
        if jepa_run and (predictor["training_sha256"], predictor["cutoff"]) != (captured["training_sha256"], captured["training_cutoff"]):
            raise ValueError("History and JEPA must use the same sealed corpus and cutoff.")
        family, base, scope = task.get("family", key), task["base"], task["scope"]
        repo = Repository(pilot / "python-only-transfer" / "repos" / f"{family}.git", allow_lazy_fetch=False)
        if family not in graphs:
            graphs[family] = graph_at(repo, base, scope)
            catalogs[family] = scan_catalog(repo, base, (scope,))
        graph = graphs[family]
        if graph_hash(graph) != task["base_graph_sha256"]:
            raise ValueError(f"Extraction differs from the registered graph for {key}.")
        tracked = {node.path for node in graph.nodes.values() if node.kind == "file"}
        links = adjacency(graph, tracked)
        ordered = task["alternatives"] if len(cases) % 2 == 0 else task["alternatives"][::-1]
        candidates, graph_rows, forecasts, cycle_checks, mapping = [], [], [], [], {}
        predictions = []
        for letter, plan in zip(("A", "B"), ordered, strict=True):
            intent = plan.get("description") or plan["intent"]
            candidates.append({"id": letter, "plan": intent, "proposed_paths": plan["paths"]})
            mapping[letter] = plan["id"]
            evidence, cycles = plan_evidence(task, graph, catalogs[family], family, letter, plan, tracked, links,
                                             include_cycles=cycle_run or jepa_run)
            graph_rows.append(evidence)
            if cycles is not None:
                cycle_checks.append(cycles)
            forecast = plan["forecasts"]["local_type"]
            row = {"id": f"history-{letter}", "alternative": letter, "status": forecast["status"],
                   "support": forecast["support"], "declared_facts": plan["projected"]["declared_count"]}
            if forecast["status"] == "available":
                row.update(projected_total=forecast["total_if_fulfilled"], residual_median=forecast["residual_median"])
            forecasts.append(row)
            if jepa_run:
                result = residual_jepa.estimate(weights[family], graph, plan)
                projections = {"history": forecast.get("residual_median"), "jepa": result.get("jepa"),
                               "supervised": result.get("supervised")}
                predictions.append({"id": f"forecast-{letter}", "alternative": letter,
                                    "declared_facts": plan["projected"]["declared_count"], "residual_estimates": projections})
        brief = {"task": task["task"], "acceptance_checks": list(task["baseline"]["checks"]), "candidates": candidates,
                 "source": source_rows(repo, base, targets)}
        cases[key] = {"family": family, "capture_group": group, "capture_sha256": digest, "base_sha": base,
                      "base_graph_sha256": task["base_graph_sha256"], "alternatives": mapping, "brief": brief,
                      "graph": graph_rows, "history": forecasts}
        if key in CYCLE_CONSTRAINTS:
            path, names = CYCLE_CONSTRAINTS[key]
            if len(calls_between(graph, path, names)) != 1:
                raise ValueError(f"The baseline for {key} must have exactly one direction of calls between the named functions.")
            cases[key]["no_bidirectional_call"] = {"path": path, "names": names, "scope": scope}
            brief["acceptance_checks"].append(f"Keep {names[0]} and {names[1]} free of a new bidirectional call dependency.")
        if cycle_checks:
            cases[key]["cycle_checks"] = cycle_checks
        if jepa_run:
            cases[key]["residual_estimates"] = predictions
        if disagreement_run:
            cases[key]["forecast_stratum"] = forecast_stratum(predictions)
            cases[key]["scope_architecture_checks"] = scope
            brief["acceptance_checks"].extend(["Introduce no new indexed cross-file IMPORTS edge.",
                                               "Introduce no new directed cycle through indexed CALLS edges."])
    spec = {"schema": SCHEMA, "frozen_at": now(), "cohort": cohort, "model": identity, "proc": OPTIONS,
            "arms": CYCLE_ARMS if cycle_run else JEPA_ARMS if jepa_run else ARMS,
            "rubric": RUBRIC + (" Treat architectural constraints in the acceptance checks as hard requirements."
                                if cycle_run or jepa_run else ""),
            "response_schema": RESPONSE, "cases": cases}
    if jepa_run:
        spec["residual_jepa"] = predictor
    save(output / "registration.json", spec)
    save(output / "registration-receipt.json", {"sha256": sha256((output / "registration.json").read_bytes()).hexdigest()})


def registration(output: Path) -> tuple[dict, str]:
    body = (output / "registration.json").read_bytes()
    digest = sha256(body).hexdigest()
    registered = json.loads(body)
    if registered["schema"] != SCHEMA or digest != read(output / "registration-receipt.json")["sha256"]:
        raise ValueError("Use the unmodified registration for this cohort.")
    return registered, digest


def model_input(case: dict, arm: str) -> dict:
    packet = case["brief"].copy()
    if arm in ("graph", "history", "graph-with-cycle-check", "jepa"):
        packet["graph"] = case["graph"]
    if "residual_estimates" in case:
        packet["projected_call_checks"] = case["cycle_checks"]
        if arm in ("history", "jepa"):
            rows = []
            for saved in case["residual_estimates"]:
                residual = saved["residual_estimates"][arm]
                row = {key: saved[key] for key in ("id", "alternative", "declared_facts")}
                row.update(residual_median=residual, projected_total=residual + row["declared_facts"] if residual is not None else None)
                rows.append(row)
            packet["residual_forecasts"] = rows
    elif arm == "history":
        packet["same_repository_residual_forecast"] = case["history"]
    if arm == "graph-with-cycle-check":
        packet["projected_call_checks"] = case["cycle_checks"]
    return packet


def evidence_ids(packet: dict) -> list[str]:
    fields = ("source", "graph", "same_repository_residual_forecast", "projected_call_checks", "residual_forecasts")
    return [row["id"] for key in fields for row in packet.get(key, [])]


def chat_request(spec: dict, packet: dict, *, stream: bool = False) -> dict:
    schema = spec["response_schema"]
    if spec.get("bind_evidence_ids") or "residual_jepa" in spec:
        props = schema["properties"]
        evidence = props["evidence_ids"] | {"items": {"type": "string", "enum": evidence_ids(packet)}}
        schema = schema | {"properties": props | {"evidence_ids": evidence}}
    return {"model": spec["model"]["name"], "stream": stream, "think": False, "keep_alive": "5m",
            "format": schema, "options": spec["proc"],
            "messages": [{"role": "system", "content": spec["rubric"]},
                         {"role": "user", "content": json_bytes(packet).decode("utf-8")}]}


def evaluate_answer(result: dict, packet: dict) -> dict:
    try:
        answer = json.loads(result["message"]["content"])
        if set(answer) != {"choice", "reason", "evidence_ids"} or answer["choice"] not in (None, "A", "B"):
            raise ValueError("Invalid answer shape or choice")
        ids = set(evidence_ids(packet))
        claims = answer["evidence_ids"]
        if not isinstance(claims, list) or not 1 <= len(claims) <= 3 or not all(isinstance(c, str) and c in ids for c in claims):
            raise ValueError("Citation missing or outside the assigned prompt")
        if not isinstance(answer["reason"], str) or not answer["reason"].strip():
            raise ValueError("Missing reasoning")
    except (KeyError, TypeError, ValueError) as error:
        return {"valid": False, "error": str(error)}
    return {"valid": True, **answer}


def run(output: Path) -> None:
    spec, digest = registration(output)
    if model_identity() != spec["model"]:
        raise ValueError("The available model or runtime differs from the registration.")
    arms = tuple(spec.get("arms", ARMS))
    for index, (key, case) in enumerate(sorted(spec["cases"].items())):
        order = index % len(arms)
        for arm in arms[order:] + arms[:order]:
            destination = output / "responses" / key / f"{arm}.json"
            if destination.is_file():
                continue
            packet = model_input(case, arm)
            query = chat_request(spec, packet)
            begin = monotonic()
            result = api("chat", query)
            answer = evaluate_answer(result, packet)
            save(destination, {"task": key, "arm": arm, "registration_sha256": digest,
                               "input_sha256": sha256(json_bytes(packet)).hexdigest(), "completed_at": now(),
                               "answer": answer, "seconds": monotonic() - begin, "raw": result})
            print(f"{key}/{arm} in {monotonic() - begin:.1f}s: {answer.get('choice') if answer['valid'] else answer['error']}", flush=True)


def decision_summary(rows: list[dict]) -> dict:
    regrets = [row["regret"] for row in rows if row["regret"] is not None]
    return {"tasks": len(rows), "accepted": sum(row["passed"] for row in rows),
            "valid": sum(row["valid_response"] for row in rows), "deferrals": sum(row["deferred"] for row in rows),
            "smallest_validated": regrets.count(0), "mean_regret": mean(regrets) if regrets else None,
            "mean_seconds": mean(row["seconds"] for row in rows)}


def forecast_summary(cases: list[dict]) -> dict:
    scored = [(case["residual_forecasts"][key]["residual_estimates"], actual)
              for case in cases for key, actual in case["actual_residuals"].items()]
    common = [(estimates, actual) for estimates, actual in scored if all(value is not None for value in estimates.values())]
    errors = {}
    if scored:
        errors = {method: {"answered": sum(estimates[method] is not None for estimates, _ in scored),
                           "mae_zero_fallback": mean(abs((estimates[method] or 0) - actual) for estimates, actual in scored),
                           "mae_common_support": mean(abs(estimates[method] - actual) for estimates, actual in common) if common else None}
                  for method in ("history", "supervised", "jepa")}
    return {"forecast_errors": errors, "eligible_forecasts": len(scored)}


def grade(output: Path, pilot: Path) -> None:
    spec, digest = registration(output)
    cases, results = {}, {arm: [] for arm in spec.get("arms", ARMS)}
    for key, case in spec["cases"].items():
        observed = read(pilot / case["capture_group"] / "report.json")
        if observed["capture_sha256"] != case["capture_sha256"]:
            raise ValueError(f"Outcome provenance mismatch for {key}.")
        outcomes = {row["id"]: row for row in observed["outcomes"] if row.get("task_id", row["family"]) == key}
        if set(outcomes) != set(case["alternatives"].values()):
            raise ValueError(f"Missing or unexpected alternatives for {key}.")
        architecture = dict.fromkeys(outcomes, True)
        architecture_details = {}
        if constraint := case.get("no_bidirectional_call"):
            for name, row in outcomes.items():
                checkout = pilot / case["capture_group"] / key / name
                graph = graph_at(Repository(checkout, allow_lazy_fetch=False), row["revision"], constraint["scope"])
                architecture[name] = len(calls_between(graph, constraint["path"], constraint["names"])) < 2
        if scope := case.get("scope_architecture_checks"):
            base = Repository(pilot / case["capture_group"] / key / "baseline", allow_lazy_fetch=False)
            before = graph_at(base, case["base_sha"], scope)
            if graph_hash(before) != case["base_graph_sha256"]:
                raise ValueError(f"Architecture base graph differs for {key}.")
            for name, row in outcomes.items():
                checkout = pilot / case["capture_group"] / key / name
                after = graph_at(Repository(checkout, allow_lazy_fetch=False), row["revision"], scope)
                findings = added_architecture_findings(before, after)
                architecture_details[name] = findings
                architecture[name] = architecture[name] and not any(findings.values())
        feasible = [row["total"] for name, row in outcomes.items() if row["validation"]["passed"] and architecture[name]]
        answers = {}
        for arm in results:
            response = read(output / "responses" / key / f"{arm}.json")
            packet = model_input(case, arm)
            answer = evaluate_answer(response["raw"], packet)
            if (response["registration_sha256"] != digest or response["input_sha256"] != sha256(json_bytes(packet)).hexdigest()
                    or response["task"] != key or response["arm"] != arm or response["answer"] != answer):
                raise ValueError(f"Response provenance mismatch for {key}/{arm}.")
            if spec["cohort"] in ("fresh", "cycle-fresh", "jepa-fresh", "jepa-disagreement"):
                if any(datetime.fromisoformat(response["completed_at"]) >= datetime.fromisoformat(row["validation"]["completed_at"])
                       for row in outcomes.values()):
                    raise ValueError(f"Keep model decisions before validation for {key}.")
                for row in outcomes.values():
                    checkout = pilot / case["capture_group"] / key / row["id"]
                    commit = Repository(checkout, allow_lazy_fetch=False).commit(row["revision"])
                    if datetime.fromisoformat(response["completed_at"]).timestamp() >= commit.timestamp:
                        raise ValueError(f"Commit {key} alternatives after freezing all LLM choices.")
            selected = case["alternatives"].get(answer.get("choice"))
            row = outcomes.get(selected)
            functional = bool(row and row["validation"]["passed"])
            passed = functional and architecture[selected]
            verdict = {"selected": selected, "passed": passed, "functional": functional, "valid_response": answer["valid"],
                       "deferred": answer["valid"] and selected is None,
                       "regret": row["total"] - min(feasible) if passed else None,
                       "seconds": response["seconds"], "prompt_tokens": response["raw"].get("prompt_eval_count")}
            answers[arm] = verdict
            results[arm].append(verdict)
        cases[key] = {"observed_facts": {name: row["total"] for name, row in outcomes.items()},
                      "architecture_passed": architecture, "answers": answers}
        if architecture_details:
            cases[key]["architecture_findings"] = architecture_details
        if stratum := case.get("forecast_stratum"):
            cases[key]["forecast_stratum"] = stratum
        if checks := case.get("cycle_checks"):
            cases[key]["projected_cycle_warnings"] = {case["alternatives"][row["alternative"]]: row["warnings"] for row in checks}
        if rows := case.get("residual_estimates"):
            cases[key]["residual_forecasts"] = {case["alternatives"][row["alternative"]]: row for row in rows}
            cases[key]["actual_residuals"] = {name: row["residual"] for name, row in outcomes.items()
                                              if row["validation"]["passed"] and row["fulfilled"] == row["projected"]}
    summary = {arm: decision_summary(rows) for arm, rows in results.items()}
    report = {"schema": SCHEMA, "registration_sha256": digest, "cohort": spec["cohort"], "summary": summary, "cases": cases}
    if "residual_jepa" in spec:
        report.update(forecast_summary(list(cases.values())))
    if spec["cohort"] == "jepa-disagreement":
        groups = defaultdict(dict)
        for key, case in cases.items():
            groups[case["forecast_stratum"]["status"]][key] = case
        report["strata"] = {name: {"tasks": list(group), **forecast_summary(list(group.values())),
                                  "decisions": {arm: decision_summary([case["answers"][arm] for case in group.values()])
                                                for arm in results}}
                           for name, group in groups.items()}
    save(output / "report.json", report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "grade"))
    parser.add_argument("--cohort", choices=tuple(CASES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    args = parser.parse_args()
    try:
        if args.phase == "freeze":
            freeze(args.output, args.pilot, args.cohort)
        elif args.phase == "run":
            run(args.output)
        else:
            grade(args.output, args.pilot)
    except (URLError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
