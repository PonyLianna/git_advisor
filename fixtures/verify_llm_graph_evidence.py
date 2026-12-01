"""Replay identical plan choices with and without the v1 graph evidence."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from fixtures.benchmark_llm_pairs import (OPTIONS, RESPONSE, RUBRIC, SCHEMA, added_architecture_findings, calls_between,
                                          decision_summary, evaluate_answer, model_identity, model_input, now,
                                          plan_evidence, registration, run)
from fixtures.benchmark_residual_transfer import read as read_with_digest
from fixtures.verify_prospective_residual import graph_at, graph_hash
from git_advisor.dependency_paths import adjacency
from git_advisor.git import Repository
from git_advisor.graph_actions import parse_operations, project, score
from git_advisor.llm_review import json_bytes, read, save
from git_advisor.reuse_catalog import scan_catalog


COHORTS = ("llm-paired-fresh", "llm-cycle-fresh", "llm-jepa-fresh", "llm-jepa-disagreement")
ARMS = ("source", "graph-with-cycle-check")
COHORT = "graph-evidence-v1-replay"
CPU_OPTIONS = OPTIONS | {"num_ctx": 4096, "num_gpu": 0, "num_batch": 64, "num_thread": 6}
GPU_OPTIONS = OPTIONS | {"num_ctx": 4096, "num_gpu": 999, "num_batch": 32, "num_thread": 4}


def freeze(pilot: Path, output: Path, *, gpu: bool = False) -> None:
    if (output / "registration.json").exists():
        raise ValueError("Choose a new output directory for a replay.")
    cases, original_digests = {}, {}
    for cohort in COHORTS:
        original, digest = registration(pilot / cohort)
        original_digests[cohort] = digest
        for key, previous in original["cases"].items():
            if key in cases:
                raise ValueError(f"Duplicate registered task {key}.")
            folder = pilot / previous["capture_group"]
            capture, capture_digest = read_with_digest(folder / "capture.json")
            if capture_digest != previous["capture_sha256"]:
                raise ValueError(f"Capture checksum mismatch for {key}.")
            task = capture["projects"][key]
            base, scope, family = task["base"], task["scope"], previous["family"]
            if base != previous["base_sha"]:
                raise ValueError(f"Base revision changed for {key}.")
            repo = Repository(pilot / "python-only-transfer" / "repos" / f"{family}.git", allow_lazy_fetch=False)
            graph = graph_at(repo, base, scope)
            catalog = scan_catalog(repo, base, (scope,))
            paths = {node.path for node in graph.nodes.values() if node.kind == "file"}
            links = adjacency(graph, paths)
            plans = {plan["id"]: plan for plan in task["alternatives"]}
            mapping = previous["alternatives"]
            if set(mapping.values()) != plans.keys():
                raise ValueError(f"Candidate manifests differ for {key}.")
            graph_rows, cycle_checks = [], []
            for candidate in previous["brief"]["candidates"]:
                letter = candidate["id"]
                plan = plans[mapping[letter]]
                if candidate["plan"] != (plan.get("description") or plan["intent"]) or candidate["proposed_paths"] != plan["paths"]:
                    raise ValueError(f"Frozen plan brief changed for {key}/{letter}.")
                projection = project(graph, parse_operations(plan["declarations"]), scope)
                evidence, cycles = plan_evidence(task, graph, catalog, family, letter, plan | {"projected": projection},
                                                paths, links, include_cycles=True)
                graph_rows.append(evidence)
                cycle_checks.append(cycles)
            case = {field: previous[field] for field in ("family", "capture_group", "capture_sha256", "base_sha",
                                                         "alternatives", "brief")}
            case.update(original_cohort=cohort, scope=scope, base_graph_sha256=graph_hash(graph),
                        graph=graph_rows, cycle_checks=cycle_checks)
            for field in ("no_bidirectional_call", "scope_architecture_checks"):
                if field in previous:
                    case[field] = previous[field]
            cases[key] = case
    if len(cases) != 16:
        raise ValueError("Use the original 16 unique prospective tasks for the retrospective replay.")
    spec = {"schema": SCHEMA, "frozen_at": now(), "cohort": COHORT, "model": model_identity(),
            "proc": GPU_OPTIONS if gpu else CPU_OPTIONS,
            "arms": ARMS, "rubric": RUBRIC + " Treat architectural constraints in the acceptance checks as hard requirements.",
            "response_schema": RESPONSE, "bind_evidence_ids": True, "original_registrations": original_digests, "cases": cases}
    save(output / "registration.json", spec)
    save(output / "registration-receipt.json", {"sha256": read_with_digest(output / "registration.json")[1]})


def observed_alternatives(pilot: Path, key: str, case: dict) -> dict:
    folder = pilot / case["capture_group"]
    report, report_digest = read_with_digest(folder / "report.json")
    if report["capture_sha256"] != case["capture_sha256"]:
        raise ValueError(f"Outcome provenance mismatch for {key}.")
    baseline = Repository(folder / key / "baseline", allow_lazy_fetch=False)
    before = graph_at(baseline, case["base_sha"], case["scope"])
    if graph_hash(before) != case["base_graph_sha256"]:
        raise ValueError(f"Base graph differs from the one shown for {key}.")
    alternatives = {}
    for row in report["outcomes"]:
        if row.get("task_id", row["family"]) != key:
            continue
        name, revision, validation = row["id"], row["revision"], row["validation"]
        repo = Repository(folder / key / name, allow_lazy_fetch=False)
        commit = repo.commit(revision)
        if commit.parents != [case["base_sha"]] or validation["revision"] != revision or type(validation["passed"]) is not bool:
            raise ValueError(f"The recorded validation does not match the implementation for {key}/{name}.")
        graph = graph_at(repo, revision, case["scope"])
        findings = {}
        if constraint := case.get("no_bidirectional_call"):
            calls = calls_between(graph, constraint["path"], constraint["names"])
            findings["bidirectional_call"] = sorted(calls) if len(calls) >= 2 else []
        if case.get("scope_architecture_checks"):
            findings.update(added_architecture_findings(before, graph))
        alternatives[name] = {"revision": revision, "functional": validation["passed"],
                              "architecture": not any(findings.values()), "architecture_findings": findings,
                              "changed_facts": score(before, graph, ())["total"], "original_report_sha256": report_digest}
    if set(alternatives) != set(case["alternatives"].values()):
        raise ValueError(f"Missing or unexpected outcomes for {key}.")
    return alternatives


def paired(rows: list[dict], field: str) -> dict:
    pairs = [tuple(row["answers"][arm][field] for arm in ARMS) for row in rows]
    return {"both": pairs.count((True, True)), "source_only": pairs.count((True, False)),
            "graph_only": pairs.count((False, True)), "neither": pairs.count((False, False))}


def summarize(rows: list[dict]) -> dict:
    return {"arms": {arm: decision_summary([row["answers"][arm] for row in rows]) for arm in ARMS},
            "paired_accepted": paired(rows, "passed"), "paired_smallest_viable": paired(rows, "smallest_viable"),
            "changed_choices": sum(row["answers"][ARMS[0]]["selected"] != row["answers"][ARMS[1]]["selected"]
                                   for row in rows)}


def grade(pilot: Path, output: Path) -> None:
    spec, digest = registration(output)
    if spec["cohort"] != COHORT or tuple(spec["arms"]) != ARMS:
        raise ValueError("Use the frozen graph evidence replay.")
    cases, groups = {}, defaultdict(list)
    for key, case in spec["cases"].items():
        observed = observed_alternatives(pilot, key, case)
        sizes = [row["changed_facts"] for row in observed.values() if row["functional"] and row["architecture"]]
        smallest = min(sizes) if sizes else None
        answers = {}
        for arm in ARMS:
            response = read(output / "responses" / key / f"{arm}.json")
            packet = model_input(case, arm)
            answer = evaluate_answer(response["raw"], packet)
            if (response["registration_sha256"] != digest or response["input_sha256"] != sha256(json_bytes(packet)).hexdigest()
                    or response["answer"] != answer or response["task"] != key or response["arm"] != arm):
                raise ValueError(f"Replay response provenance mismatch for {key}/{arm}.")
            selected = case["alternatives"].get(answer.get("choice"))
            row = observed.get(selected)
            passed = bool(row and row["functional"] and row["architecture"])
            regret = row["changed_facts"] - smallest if passed else None
            answers[arm] = {"selected": selected, "passed": passed, "valid_response": answer["valid"],
                            "deferred": answer["valid"] and selected is None, "smallest_viable": regret == 0,
                            "regret": regret, "seconds": response["seconds"], "prompt_tokens": response["raw"].get("prompt_eval_count")}
        result = {"family": case["family"], "original_cohort": case["original_cohort"], "outcomes": observed, "answers": answers}
        cases[key] = result
        groups[case["family"]].append(result)
    summary = summarize(list(cases.values()))
    save(output / "report.json", {"schema": SCHEMA, "cohort": COHORT, "registration_sha256": digest,
                                  "evaluation": "retrospective replay of originally prospective tasks",
                                  "summary": summary, "by_repository": {key: summarize(rows) for key, rows in groups.items()},
                                  "cases": cases})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "grade"))
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true", help="freeze a replay with the GPU profile")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.pilot, args.output, gpu=args.gpu)
    elif args.phase == "run":
        run(args.output)
    else:
        grade(args.pilot, args.output)
