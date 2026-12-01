"""Time evidence preparation, streamed first content, and validated LLM reviews."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from urllib.request import Request, urlopen

from fixtures.benchmark_llm_pairs import (CASES, JEPA_ARMS, OLLAMA, api, chat_request, evaluate_answer,
                                         model_identity, model_input, plan_evidence, registration, source_rows)
from fixtures.benchmark_residual_transfer import counts, read
from fixtures.verify_prospective_residual import graph_at, graph_hash
from git_advisor.dependency_paths import adjacency
from git_advisor.git import Repository
from git_advisor.graph_actions import footprint, parse_operation, parse_operations, project, residual_history
from git_advisor.llm_review import json_bytes, save
from git_advisor.reuse_catalog import scan_catalog


def stream_answer(body: dict) -> tuple[dict, float, float]:
    start = perf_counter()
    request = Request(f"{OLLAMA}/chat", data=json_bytes(body), headers={"Content-Type": "application/json"})
    first, final, content = None, None, []
    with urlopen(request, timeout=120) as response:
        for line in response:
            if not line.strip():
                continue
            chunk = json.loads(line)
            if error := chunk.get("error"):
                raise ValueError(f"Streaming model request failed: {error}")
            fragment = chunk.get("message", {}).get("content", "")
            if first is None and fragment.strip():
                first = perf_counter()
            content.append(fragment)
            if chunk.get("done"):
                final = chunk
                break
    finished = perf_counter()
    if first is None or final is None:
        raise ValueError("The model stream ended before returning complete answer content.")
    final["message"] = {"role": "assistant", "content": "".join(content)}
    return final, first - start, finished - start


def assemble(task: dict, case: dict, targets: dict, repo, graph, catalog) -> tuple[dict, dict]:
    family, base = case["family"], task["base"]
    tracked = {node.path for node in graph.nodes.values() if node.kind == "file"}
    links = adjacency(graph, tracked)
    plans = {plan["id"]: plan for plan in task["alternatives"]}
    prepared, candidates, graph_rows, checks = {}, [], [], []
    for letter, name in case["alternatives"].items():
        original = plans[name]
        projected = project(graph, parse_operations(original["declarations"]), task["scope"])
        plan = original | {"projected": projected}
        graph_row, check = plan_evidence(task, graph, catalog, family, letter, plan, tracked, links, include_cycles=True)
        prepared[letter] = plan
        graph_rows.append(graph_row)
        checks.append(check)
        candidates.append({"id": letter, "plan": plan.get("description") or plan["intent"], "proposed_paths": plan["paths"]})
    brief = {"task": task["task"], "acceptance_checks": task["baseline"]["checks"], "candidates": candidates,
             "source": source_rows(repo, base, targets)}
    return {"brief": brief, "graph": graph_rows, "cycle_checks": checks, "residual_estimates": []}, prepared


def attach_forecast(packet: dict, plans: dict, arm: str, history: list, predict_jepa) -> None:
    if arm == "graph":
        return
    for letter, plan in plans.items():
        if arm == "history":
            budget = len(plan["paths"])
            required = footprint(tuple(parse_operation(row["operation"]) for row in plan["projected"]["facts"]))
            sample = [(sha, edits) for sha, file_count, edits in history if file_count <= budget]
            estimate = residual_history(required, sample).get("residual_median")
        else:
            estimate = predict_jepa(plan).get("jepa")
        packet["residual_estimates"].append({"id": f"forecast-{letter}", "alternative": letter,
                                             "declared_facts": plan["projected"]["declared_count"],
                                             "residual_estimates": {arm: estimate}})


def summary(rows: list, timing_fields: tuple[str, ...]) -> dict:
    return {field: {"mean_ms": round(mean(row[field] for row in rows) * 1000, 1),
                    "median_ms": round(median(row[field] for row in rows) * 1000, 1),
                    "min_ms": round(min(row[field] for row in rows) * 1000, 1),
                    "max_ms": round(max(row[field] for row in rows) * 1000, 1)} for field in timing_fields}


def run(pilot: Path, output: Path, repeats: int) -> None:
    if repeats < 1 or output.exists():
        raise ValueError("Use a new output file and at least one repetition.")
    spec, registration_sha = registration(pilot / "llm-jepa-fresh")
    if spec["cohort"] != "jepa-fresh" or model_identity() != spec["model"]:
        raise ValueError("Use the frozen paired JEPA cases and the original local model.")

    setup = {}
    before = perf_counter()
    corpus, train_sha = read(pilot / "residual-transfer-2024" / "training.json")
    if train_sha != spec["residual_jepa"]["training_sha256"]:
        raise ValueError("The history index must use the frozen training corpus.")
    history = defaultdict(list)
    for item in corpus["rows"]:
        row = item["observed"]
        history[row["family"]].append((row["child"], row["file_count"], counts(row["extent"])))
    setup["history_load_seconds"] = perf_counter() - before
    repositories, tasks = {}, {}
    for group, key, targets in CASES["jepa-fresh"]:
        case = spec["cases"][key]
        captured, digest = read(pilot / group / "capture.json")
        if digest != case["capture_sha256"]:
            raise ValueError(f"Plan capture changed for {key}.")
        task = captured["projects"][key]
        family, base, scope = case["family"], task["base"], task["scope"]
        if family not in repositories:
            before = perf_counter()
            repo = Repository(pilot / "python-only-transfer" / "repos" / f"{family}.git", allow_lazy_fetch=False)
            graph = graph_at(repo, base, scope)
            catalog = scan_catalog(repo, base, (scope,))
            setup[f"{family}_graph_and_catalog_seconds"] = perf_counter() - before
            repositories[family] = (repo, graph, catalog)
        if graph_hash(repositories[family][1]) != case["base_graph_sha256"]:
            raise ValueError(f"The base graph differs from the frozen graph for {key}.")
        tasks[key] = (task, targets)

    before = perf_counter()
    from fixtures import residual_jepa

    residual_jepa.torch.set_num_threads(2)
    setup["torch_import_seconds"] = perf_counter() - before
    before = perf_counter()
    checkpoint, weights = residual_jepa.load_model(pilot / "llm-jepa-model")
    if checkpoint != spec["residual_jepa"]:
        raise ValueError("Use the checkpoint pinned in the paired test.")
    setup["jepa_checkpoint_seconds"] = perf_counter() - before

    neutral = {"model": spec["model"]["name"], "stream": False, "keep_alive": "5m", "think": False,
               "messages": [{"role": "user", "content": "Reply with the number 1."}],
               "options": spec["proc"] | {"num_predict": 8}}
    before = perf_counter()
    warmup = api("chat", neutral)
    setup["ollama_warmup_seconds"] = perf_counter() - before
    setup["ollama_warmup_load_seconds"] = warmup.get("load_duration", 0) / 1e9

    expected = {(key, arm): json_bytes(model_input(case, arm)) for key, case in spec["cases"].items() for arm in JEPA_ARMS}
    trials = []
    ordered = sorted(tasks)
    task_positions = {key: index for index, key in enumerate(ordered)}
    for repeat in range(repeats):
        offset = repeat % len(ordered)
        for key in ordered[offset:] + ordered[:offset]:
            task, targets = tasks[key]
            case = spec["cases"][key]
            family = case["family"]
            repo, graph, catalog = repositories[family]
            shift = (repeat + task_positions[key]) % len(JEPA_ARMS)
            for position, arm in enumerate(JEPA_ARMS[shift:] + JEPA_ARMS[:shift], 1):
                started = perf_counter()
                built, plans = assemble(task, case, targets, repo, graph, catalog)
                graph_ready = perf_counter()
                attach_forecast(built, plans, arm, history[family],
                                lambda plan: residual_jepa.estimate(weights[family], graph, plan, methods=("jepa",)))
                forecast_ready = perf_counter()
                packet = model_input(built, arm)
                packet_bytes = json_bytes(packet)
                if packet_bytes != expected[key, arm]:
                    raise ValueError(f"The online prompt differs from the frozen prompt for {key}/{arm}.")
                request = chat_request(spec, packet, stream=True)
                submit = perf_counter()
                result, first, model_seconds = stream_answer(request)
                answer = evaluate_answer(result, packet)
                complete = perf_counter()
                trial = {"task": key, "arm": arm, "repeat": repeat + 1, "position": position, "valid": answer["valid"],
                         "graph_seconds": graph_ready - started, "forecast_seconds": forecast_ready - graph_ready,
                         "request_build_seconds": submit - forecast_ready,
                         "model_first_content_seconds": first, "model_answer_seconds": model_seconds,
                         "first_content_seconds": submit - started + first, "end_to_end_seconds": complete - started,
                         "ollama_load_seconds": result.get("load_duration", 0) / 1e9,
                         "prompt_tokens": result.get("prompt_eval_count"), "answer_tokens": result.get("eval_count"),
                         "input_sha256": sha256(packet_bytes).hexdigest(), "answer": answer}
                trials.append(trial)
                print(f"{repeat + 1}/{key}/{arm}: first {trial['first_content_seconds']:.3f}s, "
                      f"validated {trial['end_to_end_seconds']:.3f}s, valid={trial['valid']}", flush=True)

    fields = ("graph_seconds", "forecast_seconds", "first_content_seconds", "end_to_end_seconds",
              "model_first_content_seconds", "model_answer_seconds", "ollama_load_seconds")
    by_arm = {arm: summary([row for row in trials if row["arm"] == arm], fields) for arm in JEPA_ARMS}
    pairs = {(row["task"], row["repeat"], row["arm"]): row for row in trials}
    paired = {}
    for control in ("graph", "history"):
        paired[f"jepa_minus_{control}"] = summary([
            {field: row[field] - pairs[row["task"], row["repeat"], control][field]
             for field in ("first_content_seconds", "end_to_end_seconds")}
            for row in trials if row["arm"] == "jepa"
        ], ("first_content_seconds", "end_to_end_seconds"))
    report = {"schema": "paired-llm-latency-v1", "registration_sha256": registration_sha, "model": spec["model"],
              "repeats": repeats, "setup": setup, "arms": by_arm, "paired_deltas": paired, "trials": trials}
    save(output, report)
    print(json.dumps({"setup": setup, "arms": by_arm, "paired_deltas": paired}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    run(args.pilot, args.output, args.repeats)
