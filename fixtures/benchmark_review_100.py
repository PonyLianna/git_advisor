"""Time and score 100 paired LLM reviews against validated implementations."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from fixtures import paired_review_cases as controlled
from fixtures.benchmark_llm_latency import stream_answer
from fixtures.benchmark_llm_pairs import (RESPONSE, RUBRIC, SCHEMA, added_architecture_findings, chat_request,
                                          evaluate_answer, model_identity, model_input, now, plan_evidence, registration)
from fixtures.verify_llm_graph_evidence import ARMS, GPU_OPTIONS, observed_alternatives, summarize
from fixtures.verify_prospective_residual import graph_at, graph_hash
from git_advisor.dependency_paths import adjacency
from git_advisor.git import Repository
from git_advisor.graph_actions import observed_call_cycles, parse_operations, project, score
from git_advisor.llm_review import json_bytes, read, save
from git_advisor.reuse_catalog import scan_catalog


COHORT = "graph-evidence-timing-100-v1"
VERDICTS = ("passes", "fails", "uncertain")
EXPLANATION = (" Give a reason in at most 22 words. In predictions, say whether each entire plan would pass "
               "the supplied functional and architecture checks. Use uncertain when evidence is missing.")
REVIEW_SCHEMA = RESPONSE | {
    "properties": RESPONSE["properties"] | {"predictions": {"type": "object", "additionalProperties": False,
        "required": ["A", "B"], "properties": {letter: {"enum": list(VERDICTS)} for letter in ("A", "B")}}},
    "required": RESPONSE["required"] + ["predictions"],
}


def digest(value: dict) -> str:
    return sha256(json_bytes(value)).hexdigest()


def graph_details(case: dict, graph, catalog: dict) -> dict:
    tracked = {node.path for node in graph.nodes.values() if node.kind == "file"}
    links = adjacency(graph, tracked)
    task = {"base": case["base_sha"], "task": case["brief"]["task"]}
    graph_rows, checks = [], []
    for letter, plan in case["plans"].items():
        projection = project(graph, parse_operations(plan["declarations"]), case["scope"])
        evidence, cycles = plan_evidence(task, graph, catalog, case["family"], letter, plan | {"projected": projection},
                                        tracked, links, include_cycles=True)
        graph_rows.append(evidence)
        checks.append(cycles)
    return {"graph": graph_rows, "cycle_checks": checks}


def attach_graphs(pilot: Path, output: Path, cases: dict) -> tuple[dict, dict]:
    start = perf_counter()
    synthetic = next(value for value in cases.values() if value["kind"] == "controlled")
    repo = Repository(output / "base-repository", allow_lazy_fetch=False)
    base = synthetic["base_sha"]
    shared = controlled.indexed(repo, base)
    catalog = scan_catalog(repo, base, ())
    setup = {"controlled_base_graph_and_catalog_seconds": perf_counter() - start}
    warm = {}
    for key, case in cases.items():
        family, base, scope = case["family"], case["base_sha"], case["scope"]
        if case["kind"] == "controlled":
            cards = [card for card in catalog["cards"] if card["path"].startswith(scope + "/")]
            warm[key] = shared.scope(scope), {"cards": cards, "python_files": len({card["path"] for card in cards}), "skipped_files": []}
        else:
            address = family, base, scope
            if address not in warm:
                started = perf_counter()
                repo = Repository(pilot / "python-only-transfer" / "repos" / f"{family}.git", allow_lazy_fetch=False)
                warm[address] = graph_at(repo, base, scope), scan_catalog(repo, base, (scope,))
                setup[f"{family}:{base[:8]}_graph_and_catalog_seconds"] = perf_counter() - started
            warm[key] = warm[address]
    return warm, setup


def freeze(pilot: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    earlier, earlier_digest = registration(pilot / "llm-graph-evidence-v1-gpu")
    _, base, recipes = controlled.built_cases(output)
    cases = {}
    for key, case in earlier["cases"].items():
        task = read(pilot / case["capture_group"] / "capture.json")["projects"][key]
        plans = {plan["id"]: plan for plan in task["alternatives"]}
        cases[key] = case | {"kind": "archived", "plans": {letter: plans[name] for letter, name in case["alternatives"].items()}}
    for recipe in recipes:
        scope = recipe["scope"]
        plans = dict(zip(("A", "B"), recipe["plans"], strict=True))
        brief = {"task": recipe["task"], "acceptance_checks": recipe["checks"],
                 "candidates": [{"id": letter, "plan": plan["description"], "proposed_paths": plan["paths"]}
                                for letter, plan in plans.items()],
                 "source": [{"id": f"source-{i}", "path": path, "excerpt": excerpt}
                            for i, (path, excerpt) in enumerate(sorted(recipe["excerpts"].items()), 1)]}
        cases[scope] = {"kind": "controlled", "family": recipe["family"], "scope": scope, "base_sha": base,
                        "alternatives": {letter: item["id"] for letter, item in plans.items()}, "brief": brief,
                        "plans": {letter: {key: val for key, val in plan.items() if key != "patch"} for letter, plan in plans.items()}}
    if len(cases) != 100:
        raise ValueError("Use exactly 16 archived tasks and 84 controlled tasks.")
    warm, setup = attach_graphs(pilot, output, cases)
    for key, case in cases.items():
        before, catalog = warm[key]
        case.update(graph_details(case, before, catalog), base_graph_sha256=graph_hash(before))
    recipes_record = {"base": base, "recipes": recipes}
    save(output / "implementations.json", recipes_record)
    spec = {"schema": SCHEMA, "cohort": COHORT, "frozen_at": now(), "model": model_identity(),
            "proc": GPU_OPTIONS | {"num_predict": 192}, "arms": ARMS, "rubric": RUBRIC + EXPLANATION,
            "response_schema": REVIEW_SCHEMA, "bind_evidence_ids": True, "original_registration_sha256": earlier_digest,
            "implementations_sha256": digest(recipes_record), "prep_seconds": setup, "cases": cases,
            "order": sorted(cases, key=lambda key: sha256(f"order:{key}".encode()).hexdigest())}
    save(output / "registration.json", spec)
    save(output / "registration-receipt.json", {"sha256": sha256((output / "registration.json").read_bytes()).hexdigest()})
    print(f"Froze {len(cases)} paired tasks.", flush=True)


def judge_response(raw: dict, packet: dict) -> dict:
    try:
        answer = json.loads(raw["message"]["content"])
        predictions = answer.pop("predictions")
        if set(predictions) != {"A", "B"} or any(value not in VERDICTS for value in predictions.values()):
            raise ValueError("Expected one checkable outcome prediction for each alternative.")
    except (TypeError, KeyError, ValueError, AttributeError) as error:
        return {"valid": False, "error": str(error)}
    checked = evaluate_answer({"message": {"content": json.dumps(answer)}}, packet)
    return checked | {"predictions": predictions}


def run(pilot: Path, output: Path) -> None:
    spec, checksum = registration(output)
    if spec["cohort"] != COHORT or spec["model"] != model_identity():
        raise ValueError("Use the original 100-task registration and model.")
    warm, setup = attach_graphs(pilot, output, spec["cases"])
    if not (output / "run-setup.json").exists():
        save(output / "run-setup.json", {"registration_sha256": checksum, "prep_seconds": setup})
    for index, key in enumerate(spec["order"]):
        case = spec["cases"][key]
        for arm in (ARMS[::-1] if index % 2 else ARMS):
            path = output / "responses" / key / f"{arm}.json"
            if path.exists():
                continue
            start = perf_counter()
            assembled = case
            if arm == ARMS[1]:
                graph, catalog = warm[key]
                details = graph_details(case, graph, catalog)
                assembled = case | details
            packet = model_input(assembled, arm)
            if packet != model_input(case, arm):
                raise ValueError(f"Rebuilt evidence differs from the frozen prompt for {key}.")
            query = chat_request(spec, packet, stream=True)
            assembly = perf_counter() - start
            raw, first, model_seconds = stream_answer(query)
            answer = judge_response(raw, packet)
            seconds = perf_counter() - start
            save(path, {"task": key, "arm": arm, "registration_sha256": checksum, "input_sha256": digest(packet),
                        "completed_at": now(), "answer": answer, "raw": raw, "seconds": seconds, "front_end_seconds": assembly,
                        "first_content_seconds": first + assembly, "model_seconds": model_seconds})
            print(f"{index + 1:03d}/100 {key}/{arm} {seconds:.2f}s: {answer.get('choice') or answer.get('error')}", flush=True)


def controlled_outcomes(output: Path, manifest: dict) -> dict:
    base = manifest["base"]
    recipes = manifest["recipes"]
    source = Repository(output / "base-repository", allow_lazy_fetch=False)
    before = controlled.indexed(source, base)
    result = defaultdict(dict)
    for index in range(2):
        checkout, revision = controlled.implement(output, base, recipes, index)
        repo = Repository(checkout, allow_lazy_fetch=False)
        assert repo.commit(revision).parents == [base]
        graph = controlled.indexed(repo, revision)
        tests = controlled.run_checks(checkout, recipes)
        for recipe in recipes:
            scope = recipe["scope"]
            old, new = before.scope(scope), graph.scope(scope)
            findings = []
            if recipe["rule"] == "cycles":
                findings = observed_call_cycles(old, new)
            elif recipe["rule"] == "imports":
                findings = added_architecture_findings(old, new)["new_cross_file_imports"]
            result[scope][recipe["plans"][index]["id"]] = {"revision": revision, "functional": tests[scope]["passed"],
                "architecture": not findings, "architecture_findings": findings, "changed_facts": score(old, new, ())["total"],
                "check_run": tests[scope]}
    return result


def timing(rows: list[dict]) -> dict:
    def percentile(values: list[float], p: float) -> float:
        return sorted(values)[ceil(len(values) * p) - 1]

    fields = ("seconds", "front_end_seconds", "first_content_seconds", "model_seconds", "prompt_tokens")
    result = {}
    for arm in ARMS:
        values = {field: [row["answers"][arm][field] for row in rows] for field in fields}
        result[arm] = {key: {"mean": mean(nums), "median": median(nums), "p95": percentile(nums, .95)}
                       for key, nums in values.items()}
    return result


def worksheet(spec: dict, cases: dict, output: Path) -> dict:
    groups = defaultdict(list)
    for key, case in spec["cases"].items():
        groups["archived" if case["kind"] == "archived" else case["family"]].append(key)
    selected = [key for group, keys in groups.items()
                for key in sorted(keys, key=lambda name: sha256(f"prose-review:{name}".encode()).hexdigest())
                [:(6 if group == "archived" else 2)]]
    rows = {}
    for key in selected:
        item, observed = spec["cases"][key], cases[key]["outcomes"]
        entry = {"brief": item["brief"], "truth": {letter: observed[identifier] for letter, identifier in item["alternatives"].items()},
                 "responses": {}}
        order = ARMS if sha256(f"blind:{key}".encode()).digest()[0] % 2 == 0 else ARMS[::-1]
        for label, arm in zip(("X", "Y"), order, strict=True):
            answer = read(output / "responses" / key / f"{arm}.json")["answer"]
            allowed = model_input(item, arm)
            citations = [row for field in ("source", "graph", "projected_call_checks") for row in allowed.get(field, [])
                         if row["id"] in answer.get("evidence_ids", [])]
            entry["responses"][label] = {"answer": answer, "citations": citations}
        rows[key] = entry
    return rows


def grade(pilot: Path, output: Path) -> None:
    spec, checksum = registration(output)
    manifest = read(output / "implementations.json")
    if spec["cohort"] != COHORT or digest(manifest) != spec["implementations_sha256"]:
        raise ValueError("Use the frozen 100-task set and its pinned implementations.")
    # Require all 200 frozen reviews before creating any controlled implementation commits.
    for key in spec["order"]:
        for arm in ARMS:
            saved = read(output / "responses" / key / f"{arm}.json")
            packet = model_input(spec["cases"][key], arm)
            if (saved["registration_sha256"] != checksum or saved["input_sha256"] != digest(packet)
                    or saved["task"] != key or saved["arm"] != arm or saved["answer"] != judge_response(saved["raw"], packet)):
                raise ValueError(f"Review provenance mismatch for {key}/{arm}.")
    controls = controlled_outcomes(output, manifest)
    cases, groups = {}, defaultdict(list)
    quality = defaultdict(lambda: defaultdict(Counter))
    for key, case in spec["cases"].items():
        observed = controls[key] if case["kind"] == "controlled" else observed_alternatives(pilot, key, case)
        viable = {name: row["changed_facts"] for name, row in observed.items() if row["functional"] and row["architecture"]}
        if not viable:
            raise ValueError(f"The task needs at least one viable alternative: {key}.")
        answers = {}
        for arm in ARMS:
            saved = read(output / "responses" / key / f"{arm}.json")
            answer = saved["answer"]
            selected = case["alternatives"].get(answer.get("choice"))
            passed = selected in viable
            regret = viable[selected] - min(viable.values()) if passed else None
            judgments = {}
            for letter, name in case["alternatives"].items():
                prediction = answer.get("predictions", {}).get(letter, "invalid") if answer["valid"] else "invalid"
                actual = "passes" if name in viable else "fails"
                status = "correct" if prediction == actual else prediction if prediction in ("uncertain", "invalid") else "incorrect"
                judgments[letter] = {"prediction": prediction, "actual": actual, "status": status}
                quality["all"][arm][status] += 1
                quality[case["kind"]][arm][status] += 1
                quality[f"actual_{actual}"][arm][status] += 1
            answers[arm] = {"selected": selected, "passed": passed, "valid_response": answer["valid"],
                            "deferred": answer["valid"] and selected is None, "smallest_viable": regret == 0, "regret": regret,
                            "judgments": judgments, "prompt_tokens": saved["raw"]["prompt_eval_count"]} | {
                            name: saved[name] for name in ("seconds", "front_end_seconds", "first_content_seconds", "model_seconds")}
        row = {"kind": case["kind"], "family": case["family"], "answers": answers, "outcomes": observed}
        cases[key] = row
        groups[case["kind"]].append(row)
        groups[case["family"]].append(row)
    save(output / "prose-audit-sheet.json", worksheet(spec, cases, output))
    rows = list(cases.values())
    save(output / "report.json", {"schema": COHORT, "registration_sha256": checksum, "summary": summarize(rows),
                                  "groups": {key: summarize(value) for key, value in groups.items()}, "timing": timing(rows),
                                  "timing_by_kind": {key: timing(groups[key]) for key in ("archived", "controlled")},
                                  "outcome_claims": quality, "cases": cases})
    print(json.dumps(summarize(rows), indent=2), flush=True)


def grade_prose(output: Path, ratings_path: Path) -> None:
    sheet = read(output / "prose-audit-sheet.json")
    ratings = read(ratings_path)
    if sheet.keys() != ratings.keys():
        raise ValueError("Review exactly the selected pairs in the masked worksheet.")
    labels = ("supported", "unsupported", "incorrect")
    counts = {arm: Counter() for arm in ARMS}
    cases = {}
    for key, items in ratings.items():
        if set(items) != {"X", "Y"}:
            raise ValueError(f"Score both explanations for {key}.")
        order = ARMS if sha256(f"blind:{key}".encode()).digest()[0] % 2 == 0 else ARMS[::-1]
        cases[key] = {}
        for masked, arm in zip(("X", "Y"), order, strict=True):
            item = items[masked]
            if set(item) != {"label", "note"} or item["label"] not in labels or not item["note"].strip():
                raise ValueError(f"Provide a supported, unsupported, or incorrect label and a reason for {key}/{masked}.")
            counts[arm][item["label"]] += 1
            cases[key][arm] = item | {"reason": sheet[key]["responses"][masked]["answer"].get("reason", "")}
    save(output / "prose-audit-report.json", {"worksheet_sha256": digest(sheet), "judgments_sha256": digest(ratings),
                                               "summary": counts, "cases": cases})
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "grade", "audit"))
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, help="masked prose ratings for the audit phase")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.pilot, args.output)
    elif args.phase == "run":
        run(args.pilot, args.output)
    elif args.phase == "grade":
        grade(args.pilot, args.output)
    else:
        if not args.judgments:
            parser.error("audit requires --judgments")
        grade_prose(args.output, args.judgments)
