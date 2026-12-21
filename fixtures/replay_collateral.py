"""Capture and score local collateral forecasts with exact plan declarations."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from fixtures.collateral_edges import Endpoint, Operation, assess, containment_rules, historical_declaration
from fixtures.local_jepa import Label, Request, request, run_models
from fixtures.replay_local_jepa import Timeline, changed_paths, compare_scores
from git_advisor.bubble_forecast import planned_file_paths
from git_advisor.index import Index
from git_advisor.placement import required_text
from git_advisor.prospective import timestamp, write_record


SCHEMA = "collateral-forecast-v1"


def declarations(value: list[dict]) -> tuple[Operation, ...]:
    if not isinstance(value, list):
        raise ValueError("Declared edges must be a list.")
    result = tuple(Operation.parse(item) for item in value)
    if len(result) != len(set(result)):
        raise ValueError("Declare each exact operation once.")
    return result


def action(graph, intent: str, paths: tuple[str, ...], operations: tuple[Operation, ...]) -> Request:
    item = request(graph, intent, paths)
    return replace(item, operations=tuple(operation.tokens() for operation in operations))


def fit_prefix(timeline: Timeline, cutoff: int, *, noncontainment: bool = False) -> tuple[list[Request], list[Label], int]:
    contexts, targets, disclosed = [], [], 0
    with timeline.connect() as connection:
        index = Index(connection)
        rows = connection.execute("SELECT position, graph, changes FROM git_advisor_snapshots WHERE position <= ? ORDER BY position", (cutoff,))
        before = index.graph(next(rows))
        for row in rows:
            after = index.graph(row)
            commit = timeline.commits[row["position"]]
            paths = changed_paths(row["changes"], timeline.paths)
            context = request(before, commit.subject, paths)
            known = historical_declaration(before, after, context.paths, int(commit.sha[:8], 16), noncontainment=noncontainment)
            targets.append(assess(before, after, context.paths, known, noncontainment=noncontainment).label)
            contexts.append(replace(context, operations=tuple(operation.tokens() for operation in known)))
            disclosed += bool(known)
            before = after
    return contexts, targets, disclosed


def capture(database: Path, manifest: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    started = datetime.now(timezone.utc)
    plan_bytes = manifest.read_bytes()
    plan = json.loads(plan_bytes)
    study = plan.get("held_out_family")
    if timestamp(plan["available_at"]) > started:
        raise ValueError("The plan must already be available at capture time.")
    base = Timeline.open(database)
    if base.commits[-1].sha != plan["base_sha"]:
        raise ValueError("Capture needs the full SHA of the base index tip.")
    with base.connect() as connection:
        index = Index(connection)
        stored = index.find(plan["base_sha"])
        graph = index.graph(stored)
        base_digest = sha256(stored["graph"].encode()).hexdigest()
    query, cases = [], []
    used = set()
    for case in plan["cases"]:
        case_id = required_text(case["case_id"], "a candidate case ID")
        intent = required_text(case["intent"], "a candidate intent")
        task = required_text(case["task"], "a candidate task")
        if case_id in used:
            raise ValueError("Every candidate needs a unique case ID.")
        paths = tuple(planned_file_paths(case["planned_paths"]))
        if not paths:
            raise ValueError("Declare the candidate's planned file paths before forecasting.")
        operations = declarations(case["declared_edges"])
        context = action(graph, intent, paths, operations)
        used.add(case_id)
        query.append(context)
        prepared = {"case_id": case_id, "intent": intent, "task": task, "planned_paths": paths,
                    "scope": sorted(context.paths), "declared_edges": [asdict(op) for op in operations]}
        if study:
            files = tuple(Endpoint.parse(item) for item in case.get("new_files", []))
            symbols = tuple((Endpoint.parse(item["owner"]), Endpoint.parse(item["symbol"]))
                            for item in case.get("new_symbols", []))
            rules = containment_rules(graph, files, symbols)
            review = list(dict.fromkeys((*context.anchors, *sorted(context.paths))))[:5]
            prepared.update(rule_edges=[asdict(op) for op in rules if op not in operations], review_paths=review)
        cases.append(prepared)
    if not query:
        raise ValueError("Provide at least one candidate plan.")

    contexts, labels, disclosed = [], [], 0
    sources = []
    for source in plan["training"]:
        if study and (not source.get("family") or source["family"] == study):
            raise ValueError("Cross-repository training sources must identify a different repository family.")
        timeline = Timeline.open(manifest.parent / source["index"])
        cutoff = next((i for i, row in enumerate(timeline.commits) if row.sha == source["through"]), None)
        if cutoff is None or any(commit.timestamp > started.timestamp() for commit in timeline.commits[:cutoff + 1]):
            raise ValueError("The archived training prefix must have been available before forecast capture.")
        x, y, count = fit_prefix(timeline, cutoff, noncontainment=bool(study))
        contexts.extend(x)
        labels.extend(y)
        disclosed += count
        source_record = {"index": str(timeline.database), "through": source["through"], "transitions": len(x)}
        if study:
            with timeline.connect() as connection:
                settings = json.loads(connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()[0])
            source_record.update(family=source["family"], extractor=settings["extractor"])
        sources.append(source_record)
    if not contexts:
        raise ValueError("Provide an earlier training index with completed transitions.")
    predictions, features, ranks = run_models(contexts, labels, query, plan_only=bool(study))
    predictions["declared_only"] = predictions.pop("no_change")
    record = {"schema": SCHEMA, "captured_at": datetime.now(timezone.utc).isoformat(),
              "base_sha": plan["base_sha"], "base_graph_sha256": base_digest,
              "plan_sha256": sha256(plan_bytes).hexdigest(), "available_at": plan["available_at"],
              "validation_suite_sha256": plan["validation_suite_sha256"], "training": sources,
              "train_cases": len(contexts), "train_movers": sum(bool(label.edits) for label in labels),
              "train_revealed_operations": disclosed, "edge_types": features.edits,
              "encoder_ranks": ranks, "cases": [case | {"predictions": {
                  model: rows[i].tolist() for model, rows in predictions.items()}}
                  for i, case in enumerate(cases)]}
    if study:
        record.update(held_out_family=study, target="noncontainment", rule_set="declared-containment-v1")
    return write_record(output, record)


def summarize(cases: list[dict]) -> dict:
    models = tuple(cases[0]["scores"])
    metrics = {}
    for model in models:
        metrics[model] = {}
        for field in cases[0]["scores"][model]:
            values = [case["scores"][model][field] for case in cases if case["scores"][model][field] is not None]
            if values:
                metrics[model][field] = {"mean": mean(values), "cases": len(values)}
    grouped = defaultdict(list)
    for case in cases:
        grouped[case["task"]].append(case)
    ordering = {}
    for model in models:
        correct, ties, total = 0, 0, 0
        for alternatives in grouped.values():
            if len(alternatives) != 2 or not all(case["passed"] for case in alternatives):
                continue
            a, b = alternatives
            difference = a.get("scored_collateral", a["local_collateral"]) - b.get("scored_collateral", b["local_collateral"])
            if not difference:
                continue
            expected = a["expected"][model] - b["expected"][model]
            total += 1
            ties += abs(expected) < 1.e-9
            correct += abs(expected) >= 1.e-9 and expected * difference > 0
        ordering[model] = {"correct": correct, "ties": ties, "pairs_with_distinct_collateral": total}
    return {"metrics": metrics, "paired_ranking": ordering}


def score(forecast_file: Path, manifest: Path, output: Path) -> dict:
    data = forecast_file.read_bytes()
    forecast = json.loads(data)
    digest = sha256(data).hexdigest()
    outcomes = json.loads(manifest.read_bytes())
    if forecast["schema"] != SCHEMA or outcomes["forecast_sha256"] != digest:
        raise ValueError("The forecast checksum or schema does not match the outcome manifest.")
    results = []
    recorded = {item["case_id"]: item for item in outcomes["outcomes"]}
    if len(recorded) != len(outcomes["outcomes"]) or recorded.keys() != {case["case_id"] for case in forecast["cases"]}:
        raise ValueError("Provide one outcome for every preregistered case.")
    vocabulary = tuple(forecast["edge_types"])
    captured = timestamp(forecast["captured_at"])
    scored = datetime.now(timezone.utc)
    revisions = set()
    study = forecast.get("held_out_family")
    suite = forecast["validation_suite_sha256"]
    amendment = outcomes.get("validation_amendment")
    validation_ready = captured
    if amendment is not None:
        if (not study or not isinstance(amendment, dict)
                or amendment.keys() != {"original_suite_sha256", "replacement_suite_sha256", "reason", "registered_at"}
                or amendment["original_suite_sha256"] != suite):
            raise ValueError("A validation amendment must identify the registered suite and its replacement.")
        required_text(amendment["reason"], "a validation amendment reason")
        suite = required_text(amendment["replacement_suite_sha256"], "a replacement validation suite checksum")
        validation_ready = timestamp(amendment["registered_at"])
        if not captured <= validation_ready <= scored:
            raise ValueError("Register any validation amendment after capture and before scoring.")
    for case in forecast["cases"]:
        info = recorded[case["case_id"]]
        timeline = Timeline.open(manifest.parent / info["index"])
        outcome = timeline.commits[-1]
        validated = timestamp(info["validated_at"])
        if (len(timeline.commits) < 2 or outcome.sha in revisions or outcome.sha != info["revision"]
                or outcome.parents[:1] != [forecast["base_sha"]] or timeline.commits[-2].sha != forecast["base_sha"]
                or info["suite_sha256"] != suite or validated < validation_ready
                or type(info["passed"]) is not bool
                or not captured.timestamp() < outcome.timestamp <= validated.timestamp() <= scored.timestamp()):
            raise ValueError("Use the indexed direct successor, committed after capture and validated with the common suite.")
        revisions.add(outcome.sha)
        with timeline.connect() as connection:
            index = Index(connection)
            before = index.find(forecast["base_sha"])
            if sha256(before["graph"].encode()).hexdigest() != forecast["base_graph_sha256"]:
                raise ValueError("The base graph changed between capture and scoring.")
            before_graph, after_graph = index.graph(before), index.graph(index.find(outcome.sha))
        scope = frozenset(case["scope"])
        explicit = declarations(case["declared_edges"])
        rules = declarations(case.get("rule_edges", []))
        measured = assess(before_graph, after_graph, scope, explicit + rules, noncontainment=bool(study))
        target = replace(measured.label, edits=measured.residual_types) if study else measured.label
        scores = {name: compare_scores(np.array(values), vocabulary, target) for name, values in case["predictions"].items()}
        result = {"case_id": case["case_id"], "task": case["task"], "revision": outcome.sha, "passed": info["passed"],
                        "global_edges": measured.global_edits, "local_edges": measured.local_edits,
                        "global_collateral": measured.label.global_edges, "local_collateral": measured.label.edits.total(),
                        "known_local_collateral": sum(measured.label.edits[key] for key in vocabulary),
                        "fulfilled": [asdict(op) for op in measured.fulfilled], "ambiguous": [asdict(op) for op in measured.ambiguous],
                        "unmatched": [asdict(op) for op in measured.unmatched], "residual_by_type": dict(measured.label.edits),
                        "scores": scores, "expected": {name: values[0] * values[1] for name, values in case["predictions"].items()}}
        if study:
            complete = assess(before_graph, after_graph, scope, explicit + rules)
            review = case["review_paths"]
            affected = measured.residual_paths
            result.update(explicit_matched=sum(op in explicit for op in measured.fulfilled),
                          rules_matched=sum(op in rules for op in measured.fulfilled),
                          residual_all_edges=complete.label.global_edges, review_paths=review,
                          residual_paths=sorted(affected), global_residual_by_type=dict(measured.residual_types),
                          scored_collateral=target.edits.total(),
                          shared_recall_at_5=len(set(review) & affected) / len(affected) if affected else None)
            if target.edits:
                for metric in scores.values():
                    if metric["share_tv"] is None:
                        metric["share_tv"] = 1.
        results.append(result)
    report = {"schema": "collateral-report-v1", "forecast_sha256": digest, "cases": results,
              "base_sha": forecast["base_sha"], "train_cases": forecast["train_cases"],
              "train_movers": forecast["train_movers"], "train_revealed_operations": forecast["train_revealed_operations"],
              **summarize(results)}
    if study:
        report.update(held_out_family=study, target="noncontainment", sources=forecast["training"])
        if amendment is not None:
            report["validation_amendment"] = amendment
    return write_record(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("capture")
    freeze.add_argument("base_index", type=Path)
    freeze.add_argument("plans", type=Path)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("forecast", type=Path)
    evaluate.add_argument("outcomes", type=Path)
    for command in (freeze, evaluate):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = (capture(args.base_index, args.plans, args.output) if args.command == "capture"
              else score(args.forecast, args.outcomes, args.output))
    print(json.dumps(result, indent=2))
