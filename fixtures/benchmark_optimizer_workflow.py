"""Score the embedding optimizer on archived pairs and time the local viewer workflow."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from math import ceil, dist
from pathlib import Path
import sqlite3
from statistics import mean, median
from threading import Thread
from time import perf_counter
from urllib.request import ProxyHandler, Request, build_opener

from fixtures.benchmark_residual_transfer import read
from fixtures.verify_llm_graph_evidence import observed_alternatives
from fixtures.verify_prospective_residual import graph_at, graph_hash
from git_advisor.embedding_optimizer import DEFAULT_WEIGHTS, optimize
from git_advisor.git import Repository
from git_advisor.graph import embed, graph_delta
from git_advisor.graph_actions import observed_call_cycles, parse_operation, score
from git_advisor.index import Index
from git_advisor.llm_review import save
from git_advisor.structure_embedding import coordinates
from git_advisor.viewer import Viewer


def replay_cases(pilot: Path) -> list[dict]:
    registered, digest = read(pilot / "llm-graph-evidence-v1-gpu/registration.json")
    if digest != read(pilot / "llm-graph-evidence-v1-gpu/registration-receipt.json")[0]["sha256"]:
        raise ValueError("Use the original sixteen registered pairs.")
    cases = []
    for key, case in registered["cases"].items():
        folder = pilot / case["capture_group"]
        capture, checksum = read(folder / "capture.json")
        if checksum != case["capture_sha256"]:
            raise ValueError(f"Capture changed for {key}.")
        task = capture["projects"][key]
        old = observed_alternatives(pilot, key, case)
        cases.append({"id": key, "base": case["base_sha"], "scope": case["scope"], "folder": folder / key,
                      "plans": task["alternatives"], "old": old, "base_hash": case["base_graph_sha256"],
                      "acceptance": case["brief"]["acceptance_checks"]})
    folder = pilot / "stage05-action-pairs"
    capture, checksum = read(folder / "capture.json")
    report, _ = read(folder / "report.json")
    if checksum != report["capture_sha256"] or checksum != read(folder / "capture-receipt.json")[0]["sha256"]:
        raise ValueError("Stage 05 outcomes and capture differ.")
    for key, task in capture["tasks"].items():
        old = {row["id"]: {"revision": row["revision"], "functional": row["validation"]["passed"],
                          "architecture": row["accepted"], "changed_facts": row["total"]}
               for row in report["outcomes"] if row["task"] == key}
        cases.append({"id": key, "base": task["base"], "scope": task["scope"], "folder": folder / key,
                      "plans": task["alternatives"], "old": old, "base_hash": task["base_graph_sha256"],
                      "acceptance": task["baseline"]["checks"]})
    return cases


def replay_index(base: str, scope: str, graph) -> Index:
    connection = sqlite3.connect(":memory:")
    connection.executescript("""
        CREATE TABLE git_advisor_index (id INTEGER, settings TEXT);
        CREATE TABLE git_advisor_snapshots (position INTEGER, sha TEXT, commit_record TEXT, changes TEXT, graph TEXT);
    """)
    connection.execute("INSERT INTO git_advisor_index VALUES (?, ?)", (1, json.dumps({"paths": [scope]})))
    connection.execute("INSERT INTO git_advisor_snapshots VALUES (?, ?, ?, ?, ?)",
                       (0, base, json.dumps({"sha": base, "parents": []}), "[]", json.dumps(graph.as_record())))
    return Index(connection)


def replay(case: dict) -> dict:
    base, scope, folder = case["base"], case["scope"], case["folder"]
    before = graph_at(Repository(folder / "baseline", allow_lazy_fetch=False), base, scope)
    if graph_hash(before) != case["base_hash"]:
        raise ValueError(f"Indexed base changed for {case['id']}.")
    request = {"base_sha": base, "scope": scope, "task": {"id": case["id"], "intent": case["id"],
               "acceptance_checks": case["acceptance"]}, "alternatives": [
        {"id": plan["id"], "intent": plan.get("description") or plan.get("intent") or plan["id"],
         "anchor": plan["paths"][0], "planned_paths": plan["paths"], "focus": "both",
         "declarations": plan["declarations"]} for plan in case["plans"]]}
    with closing(replay_index(base, scope, before).connection) as db:
        preview = optimize(Index(db), request)
    options = {}
    for row in preview["alternatives"]:
        name = row["id"]
        known = case["old"][name]
        repo = Repository(folder / name, allow_lazy_fetch=False)
        if repo.commit(known["revision"]).parents != [base]:
            raise ValueError(f"Outcome is not a direct child for {case['id']}/{name}.")
        after = graph_at(repo, known["revision"], scope)
        projected = row.get("declared_structure", {}).get("facts", [])
        match = score(before, after, tuple(parse_operation(fact["operation"]) for fact in projected))
        cycles = observed_call_cycles(before, after)
        if match["total"] != known["changed_facts"]:
            raise ValueError(f"Changed-fact count differs for {case['id']}/{name}.")
        exact = graph_delta(before, after)
        cross = sum(edge["relation"] != "CONTAINS" and after.nodes[edge["source"]].path != after.nodes[edge["target"]].path
                    for edge in exact["added_edges"])
        cost = (DEFAULT_WEIGHTS["embedding_distance"] * dist(embed(before), embed(after))
                + DEFAULT_WEIGHTS["changed_facts"] * len(coordinates(before) ^ coordinates(after))
                + DEFAULT_WEIGHTS["cross_file_additions"] * cross)
        options[name] = {"viable": known["functional"] and known["architecture"] and not cycles,
                         "projected_cycle": bool(row.get("call_cycles")), "observed_cycle": bool(cycles),
                         "observed_cost": cost, "observed_facts": match["total"], "matched_facts": match["fulfilled"],
                         "projected_facts": len(projected), "forecast_error": match["residual"], "status": row["status"],
                         "file_budget": len(next(plan["paths"] for plan in case["plans"] if plan["id"] == name))}
    eligible = {key: row["observed_cost"] for key, row in options.items() if row["viable"]}
    optimum = [key for key, cost in eligible.items() if cost == min(eligible.values())]
    preferred = preview["recommendation"]["preferred"]
    methods = {"optimizer": preview["best"], "guarded_optimizer": [preferred] if preferred else []}
    for key, field in (("planned_files", "file_budget"), ("declared_facts", "projected_facts")):
        eligible_inputs = {name: value[field] for name, value in options.items() if value["status"] == "projected"}
        methods[key] = [name for name, value in eligible_inputs.items() if value == min(eligible_inputs.values())]
    return {"alternatives": options, "observed_best": optimum, "choices": methods,
            "recommendation": preview["recommendation"]}


def performance(db: Path, output: Path) -> dict:
    target = output / "viewer-timing.sqlite"
    if target.exists():
        raise ValueError("Use a new directory for timing.")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as source, closing(sqlite3.connect(target)) as copy:
        source.backup(copy)
    request = json.loads(Path(__file__).with_name("embedding-optimization-request.json").read_text(encoding="utf-8"))
    with Viewer(target, 0) as viewer:
        thread = Thread(target=viewer.serve_forever, daemon=True)
        thread.start()
        client = build_opener(ProxyHandler({}))

        def timed(path: str, payload: dict) -> tuple[dict, float]:
            start = perf_counter()
            req = Request(viewer.url + path, json.dumps(payload).encode(),
                          {"Content-Type": "application/json", "Origin": viewer.url})
            with client.open(req, timeout=40) as response:
                result = json.load(response)
            return result, perf_counter() - start

        compared, optimized = [], []
        try:
            packet, cold_compare = timed("/api/planning/compare", request)
            ref = {"packet_id": packet["packet_id"]}
            first, cold_optimize = timed("/api/planning/optimize-embedding", ref)
            for _ in range(20):
                _, duration = timed("/api/planning/compare", request)
                compared.append(duration)
                result, duration = timed("/api/planning/optimize-embedding", ref)
                if result != first:
                    raise ValueError("The optimizer results drifted across identical requests.")
                optimized.append(duration)
        finally:
            viewer.shutdown()
            thread.join()
    stages = {"compare": compared, "optimize_saved": optimized,
              "compare_then_optimize": [a + b for a, b in zip(compared, optimized, strict=True)]}
    return {"cold_seconds": {"compare": cold_compare, "optimize_saved": cold_optimize},
            "warm_seconds": {stage: {"median": median(values), "p95": sorted(values)[ceil(len(values) * .95) - 1],
                                      "samples": values} for stage, values in stages.items()}}


def run(pilot: Path, output: Path) -> None:
    all_cases = replay_cases(pilot)
    cases = {case["id"]: replay(case) for case in all_cases}
    options = [option for case in cases.values() for option in case["alternatives"].values()]
    predictions = [row for row in options if row["status"] == "projected"]
    rankings = {}
    for method in ("optimizer", "guarded_optimizer", "planned_files", "declared_facts"):
        chosen = [(row, row["choices"][method][0]) for row in cases.values() if len(row["choices"][method]) == 1]
        rankings[method] = {"decisive": len(chosen), "viable_choices": sum(row["alternatives"][key]["viable"] for row, key in chosen),
                            "optimal": sum(key in row["observed_best"] for row, key in chosen),
                            "ties": sum(len(row["choices"][method]) > 1 for row in cases.values()),
                            "deferred": sum(not row["choices"][method] for row in cases.values())}
    timings = performance(pilot / "planning-stage-2/fastapi.sqlite", output)
    projected, matched = sum(row["projected_facts"] for row in predictions), sum(row["matched_facts"] for row in predictions)
    result = {"cases": cases, "pairs": len(cases), "options": len(options), "rankings": rankings, "eligible_plans": len(predictions),
              "declared_fact_precision": matched / projected, "declared_fact_recall": matched / sum(row["observed_facts"] for row in predictions),
              "mean_unprojected_facts": mean(row["forecast_error"] for row in predictions),
              "cycle_confusion": {f"{f}-{a}": sum((row["projected_cycle"], row["observed_cycle"]) == (f, a) for row in options)
                                  for f in (False, True) for a in (False, True)}, "timings": timings}
    save(output / "workflow-report.json", result)
    print(json.dumps({key: value for key, value in result.items() if key not in ("cases", "timings")}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.pilot, args.output)
