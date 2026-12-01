"""Replay a wider, base-only graph shortlist with matched supervised and JEPA rankers."""

import argparse
from collections import defaultdict
from itertools import takewhile
from pathlib import Path, PurePosixPath
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from fixtures.benchmark_module_impact import MASKED_INTENT, load_history, measure, summarize
from fixtures.benchmark_residual_transfer import read
from fixtures.benchmark_signed_impact import ROLE_DIMENSIONS, base_graph, neighborhoods
from fixtures.replay_impact_paths import (FEATURES, SEEDS, TOP_K, example, fit_ranker, histories, inputs, module_state,
                                         path_evidence, state_vectors, training_batch)
from git_advisor.dependency_paths import adjacency, distances_and_paths
from git_advisor.llm_review import save


SCHEMA = "graph02-role-message-replay-v1"
POOL_CAP = 24
DIRECTIONS = ("dependent", "dependency")
RELATION_BUCKETS = ("CALLS", "IMPORTS", "other")
MODELS = {"role_message_supervised": "directed", "role_message_jepa": "directed_jepa"}
METHODS = ("retrieval", "reachability", "expanded_typed_paths", *MODELS)


def message_state(graph, modules: tuple[str, ...], anchors: tuple[str, ...]) -> np.ndarray:
    """Pool neighboring module states separately by dependency type and traversal direction."""
    counts = module_state(graph)
    paths = set(counts)
    links = adjacency(graph, paths)
    order = tuple(sorted(paths))
    vectors = dict(zip(order, state_vectors(counts, order), strict=True))
    positions = {path: i for i, path in enumerate(modules)}
    shapes = len(modules), len(DIRECTIONS), len(RELATION_BUCKETS)
    totals = np.zeros((*shapes, len(FEATURES)), dtype=np.float32)
    degree = np.zeros(shapes, dtype=np.float32)
    for path in paths & positions.keys():
        for hop in links.get(path, ()):
            group = hop.relation if hop.relation in RELATION_BUCKETS else "other"
            index = positions[path], DIRECTIONS.index(hop.direction), RELATION_BUCKETS.index(group)
            totals[index] += vectors[hop.target]
            degree[index] += 1
    pooled = totals / np.maximum(1, degree[..., None])
    roles = neighborhoods(graph, modules, anchors)[:, :ROLE_DIMENSIONS]
    channels = len(DIRECTIONS) * len(RELATION_BUCKETS)
    return np.column_stack((state_vectors(counts, modules), roles, np.log1p(degree).reshape(-1, channels),
                            pooled.reshape(-1, channels * len(FEATURES))))


def message_example(name, intent, base, revision, before, after, anchors, *, training=False):
    item = example(name, intent, base, revision, before, after, anchors, training=training)
    modules, anchors = item.context.modules, item.context.anchors
    item.context.state = message_state(before, modules, anchors)
    if training:
        item.future = message_state(after, modules, anchors)
    return item


def candidate_pool(graph, query, history: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    modules = set(query.modules)
    links = adjacency(graph, modules | set(query.anchors))
    directed = {side: distances_and_paths(links, query.anchors, direction=side, max_hops=3)[0] for side in DIRECTIONS}
    anchors = {PurePosixPath(path).parent.parts for path in query.anchors}
    path_rank = sorted(query.modules, key=lambda path: (query.distances.get(path, float("inf")), path))

    def common_prefix(path: str) -> int:
        parts = PurePosixPath(path).parent.parts
        return max((sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(parts, a)))
                    for a in anchors), default=0)

    sources = {"history_top5": history,
               **{side: sorted(modules & distance.keys(), key=lambda path: (distance[path], path))
                  for side, distance in directed.items()},
               "any_direction_path": [path for path in path_rank if query.distances.get(path, float("inf")) <= 3],
               "package_proximity": sorted(query.modules, key=lambda path: (-common_prefix(path), path))}
    pool = dict.fromkeys(history)
    # Protect the archival five-slot baseline. Interleave discovery sources until the fixed cap.
    for offset in range(POOL_CAP):
        for name, paths in sources.items():
            if name != "history_top5" and offset < len(paths) and len(pool) < POOL_CAP:
                pool.setdefault(paths[offset], None)
        if len(pool) >= min(len(modules), POOL_CAP):
            break
    membership = {path: [name for name, paths in sources.items() if path in paths[:POOL_CAP]] for path in pool}
    return list(pool), membership


def predict(graph, row: dict, models: dict) -> dict:
    query = message_example(row["id"], MASKED_INTENT, row["base"], None, graph, None,
                            tuple(row["anchors"])).context
    if list(query.modules) != row["candidates"]:
        raise ValueError(f"Base candidate inventory changed for {row['id']}.")
    pool, signals = candidate_pool(graph, query, row["rankings"]["retrieval"])
    rankings = {name: row["rankings"][name] for name in ("retrieval", "reachability")}
    rankings["expanded_typed_paths"] = sorted(pool, key=lambda path: (
        query.distances.get(path, float("inf")), -len(signals[path]), path,
    ))[:TOP_K]
    features, context_rows = map(torch.from_numpy, inputs(query, "directed"))
    with torch.no_grad():
        for method, ensemble in models.items():
            scores = torch.stack([model(features, context_rows)[0] for model in ensemble]).mean(dim=0).tolist()
            score = dict(zip(query.modules, scores, strict=True))
            rankings[method] = sorted(pool, key=lambda path: (-score[path], path))[:TOP_K]
    return {"id": row["id"], "base": row["base"], "anchors": row["anchors"], "candidates": row["candidates"],
            "pool": pool, "pool_signals": signals, "rankings": rankings,
            "witnesses": {path: path_evidence(query, path) for path in set().union(*map(set, rankings.values()))}}


def freeze(pilot: Path, reference: Path, output: Path) -> None:
    if (output / "forecasts.json").exists():
        raise ValueError("Choose a new output directory for the Stage 02 forecasts.")
    original, original_hash = read(reference / "forecasts.json")
    if read(reference / "forecast-receipt.json")[0]["sha256"] != original_hash:
        raise ValueError("Use the original frozen module-impact benchmark.")
    torch.set_num_threads(1)
    train, _, _, history_hash = load_history(pilot, make_example=message_example, include_test=False)
    if history_hash != original["history_sha256"] or any(len(train.get(name, ())) != count
                                                        for name, count in original["training_rows"].items()):
        raise ValueError("The original earlier training split has changed.")
    sources = histories(pilot)
    replay, timings = {}, {}
    model_cache = {}
    for family, rows in original["historical_predictions"]["held_out_repository"].items():
        started = perf_counter()
        excluded = family if train.get(family) else None
        examples = [item for name, cases in train.items() if excluded != name for item, _ in cases]
        if excluded not in model_cache:
            batch = training_batch(examples, "directed")
            model_cache[excluded] = {name: [fit_ranker(batch, mode, seed) for seed in SEEDS]
                                      for name, mode in MODELS.items()}
        ready = perf_counter()
        replay[family] = [predict(base_graph(sources[family], row["base"]), row, model_cache[excluded]) for row in rows]
        timings[family] = {"training_seconds": ready - started, "forecast_seconds": perf_counter() - ready,
                           "training_examples": len(examples)}
        print(f"{family}: froze {len(rows)} base-only forecasts from {len(examples)} earlier examples", flush=True)
    path = output / "forecasts.json"
    save(path, {"schema": SCHEMA, "reference_forecast_sha256": original_hash, "history_sha256": history_hash,
                "replay": "archived held-out-repository queries", "pool_cap": POOL_CAP, "top_k": TOP_K,
                "seeds": SEEDS, "timings": timings, "predictions": replay})
    save(output / "forecast-receipt.json", {"sha256": read(path)[1]})


def grade(reference: Path, output: Path) -> None:
    forecasts, digest = read(output / "forecasts.json")
    original, original_hash = read(reference / "forecasts.json")
    labels, labels_hash = read(reference / "historical-report.json")
    if (forecasts["schema"] != SCHEMA or digest != read(output / "forecast-receipt.json")[0]["sha256"]
            or len({forecasts["reference_forecast_sha256"], original_hash, labels["forecast_sha256"]}) != 1):
        raise ValueError("Forecast and outcome records do not refer to the same sealed inputs.")
    outcomes = labels["results"]["held_out_repository"]["scored"]
    if forecasts["predictions"].keys() != outcomes.keys():
        raise ValueError("Frozen forecasts and outcome repository sets differ.")
    scored = defaultdict(list)
    for family, predictions in forecasts["predictions"].items():
        baseline = original["historical_predictions"]["held_out_repository"][family]
        for pred, target, old in zip(predictions, outcomes[family], baseline, strict=True):
            pool, affected = set(pred["pool"]), set(target["affected"])
            if (pred["id"] != target["id"] or pred["id"] != old["id"] or len(pool) != len(pred["pool"])
                    or len(pool) > forecasts["pool_cap"] or not pool <= set(old["candidates"])
                    or pred["rankings"]["retrieval"] != old["rankings"]["retrieval"]
                    or any(len(ranking) > forecasts["top_k"] or not set(ranking) <= pool
                           for method, ranking in pred["rankings"].items() if method != "reachability")):
                raise ValueError(f"Invalid scoring alignment or candidate budget for {pred['id']}.")
            row = measure(pred, target["affected"], target["other_edited_paths"])
            scoreable = len(affected & pool)
            scored[family].append(row | {"pool_size": len(pool), "pool_coverage": scoreable / len(affected) if affected else None,
                                         "pool_top5_ceiling": min(scoreable, TOP_K) / len(affected) if affected else None})
    size = {}
    for name, rows in scored.items():
        movers = [row for row in rows if row["affected"]]
        size[name] = {"mean_pool_size": mean(row["pool_size"] for row in rows),
                      **{field: mean(row[field] for row in movers) if movers else None
                         for field in ("coverage", "pool_coverage", "pool_top5_ceiling")}}
    report = {"schema": SCHEMA, "forecast_sha256": digest, "label_report_sha256": labels_hash,
              "candidate_budgets": size,
              "macro_candidate_budgets": {field: mean(row[field] for row in size.values() if row[field] is not None)
                                          for field in next(iter(size.values()))},
              "summary": summarize(scored, methods=METHODS, focus="role_message_jepa",
                                   controls=("role_message_supervised", "retrieval", "reachability")),
              "scored": dict(scored)}
    save(output / "report.json", report)
    print({name: metric["recall_at_5"]["mean"] for name, metric in report["summary"]["metrics"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "grade"))
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reference = args.pilot / "module-impact-jepa-2026-11-30"
    if args.phase == "freeze":
        freeze(args.pilot, reference, args.output)
    else:
        grade(reference, args.output)
