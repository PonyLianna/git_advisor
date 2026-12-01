"""Compare signed endpoint representations with and without temporal JEPA."""

import argparse
from collections import Counter, defaultdict
from functools import partial
from hashlib import blake2b
from pathlib import Path

import numpy as np
import torch

from fixtures.benchmark_module_impact import MASKED_INTENT, METHODS, compare_recall, load_history, measure, summarize
from fixtures.benchmark_residual_transfer import read
from fixtures.replay_impact_paths import FEATURES, SEEDS, example, fit_ranker, forecast, histories, training_batch
from fixtures.replay_python_transfer import ArchivedHistory, Change, python_graph
from fixtures.verify_prospective_residual import graph_at, graph_hash
from git_advisor.extract import file_lineages
from git_advisor.git import Repository
from git_advisor.graph import Graph
from git_advisor.index import Index
from git_advisor.llm_review import save


SCHEMA = "signed-module-impact-v1"
ROLE_DIMENSIONS = 64
EDGE_DIMENSIONS = 256
ARMS = {
    "endpoints": {"endpoint_ranker": ("directed", 0), "endpoint_signed": ("directed", EDGE_DIMENSIONS),
                  "endpoint_jepa": ("directed_jepa", EDGE_DIMENSIONS)},
    "roles": {"role_ranker": ("directed", 0), "role_jepa": ("directed_jepa", 0)},
}


def bucket(parts: tuple[str, ...], dimensions: int) -> tuple[int, int]:
    digest = blake2b("\0".join(parts).encode(), digest_size=8).digest()
    code = int.from_bytes(digest, "little")
    return (code >> 1) % dimensions, 1 if code & 1 else -1


def neighborhoods(graph: Graph, modules: tuple[str, ...], anchors: tuple[str, ...]) -> np.ndarray:
    """Sketch incident typed edges and directed endpoint roles for each module."""
    positions = {path: i for i, path in enumerate(modules)}
    anchor_paths = set(anchors)
    roles = np.zeros((len(modules), ROLE_DIMENSIONS), dtype=np.float32)
    edges = np.zeros((len(modules), EDGE_DIMENSIONS), dtype=np.float32)
    for source, relation, target in graph.edges:
        if relation == "CONTAINS":
            continue
        left, right = graph.nodes[source], graph.nodes[target]
        if left.path not in positions and right.path not in positions:
            continue
        coordinate, sign = bucket((source, relation, target), EDGE_DIMENSIONS)
        for path in {left.path, right.path} & positions.keys():
            edges[positions[path], coordinate] += sign
        for origin, neighbor, direction in ((left, right, "out"), (right, left, "in")):
            if origin.path not in positions:
                continue
            location = "local" if origin.path == neighbor.path else "anchor" if neighbor.path in anchor_paths else "other"
            feature = (direction, relation, origin.kind, neighbor.kind, location)
            index, role_sign = bucket(feature, ROLE_DIMENSIONS)
            roles[positions[origin.path], index] += role_sign
    # The endpoint block stays linear so a difference is the sketch of the signed edit set.
    return np.column_stack((np.sign(roles) * np.log1p(np.abs(roles)), edges * .5))


def endpoint_example(name, intent, base, revision, before, after, anchors, *, training=False, include_endpoints=True):
    item = example(name, intent, base, revision, before, after, anchors, training=training)
    query = item.context
    query.state = np.column_stack((query.state, neighborhoods(before, query.modules, query.anchors)))
    if item.future is not None:
        item.future = np.column_stack((item.future, neighborhoods(after, query.modules, query.anchors)))
    if not include_endpoints:
        # Match the full model's dimensions and initialization while removing exact IDs.
        query.state[:, -EDGE_DIMENSIONS:] = 0
        if item.future is not None:
            item.future[:, -EDGE_DIMENSIONS:] = 0
    return item


def base_graph(source, base: str) -> Graph:
    if isinstance(source, ArchivedHistory):
        with source.timeline.connect() as db:
            index = Index(db)
            return python_graph(index.graph(index.find(base)))
    files = {path: entry for path, entry in source.repo.files(base, source.prefixes).items()
             if path.endswith(".py") and entry.kind == "file"}
    return source.extractor.build(files, file_lineages(files, {}, [], base))


def rank(query_graph: Graph, saved: dict, models: dict, make_example) -> dict:
    item = make_example(saved["id"], MASKED_INTENT, saved["base"], None, query_graph, None, tuple(saved["anchors"]))
    if tuple(saved["candidates"]) != item.context.modules:
        raise ValueError(f"The candidates differ from the original query for {saved['id']}.")
    result = forecast(item.context, models)["rankings"]
    if result.pop("distance") != saved["rankings"]["reachability"]:
        raise ValueError(f"The reachability ranking differs from the original query for {saved['id']}.")
    return saved | {"rankings": saved["rankings"] | result}


def freeze(pilot: Path, reference: Path, output: Path, representation: str) -> None:
    if (output / "forecasts.json").exists() or (output / "forecast-receipt.json").exists():
        raise ValueError("Choose a new forecast output directory.")
    torch.set_num_threads(1)
    previous, digest = read(reference / "forecasts.json")
    if read(reference / "forecast-receipt.json")[0]["sha256"] != digest:
        raise ValueError("The original forecast receipt does not match the file.")
    make_example = partial(endpoint_example, include_endpoints=representation == "endpoints")
    train, _, _, history_digest = load_history(pilot, make_example=make_example, include_test=False)
    if history_digest != previous["history_sha256"] or any(
        len(train.get(family, ())) != count for family, count in previous["training_rows"].items()
    ):
        raise ValueError("The original training selection must be available.")

    historical = previous["historical_predictions"]["held_out_repository"]
    sources = histories(pilot)
    predicted, fresh = {}, {}
    for excluded in (None, *(family for family, rows in train.items() if rows)):
        examples = [item for family, rows in train.items() if family != excluded for item, _ in rows]
        batch = training_batch(examples, "directed")
        models = {
            name: [fit_ranker(batch, mode, seed, edge_dimensions=edge_width) for seed in SEEDS]
            for name, (mode, edge_width) in ARMS[representation].items()
        }
        print(f"Trained matched arms with {excluded or 'no repository'} held out", flush=True)
        for family, rows in historical.items():
            if family == excluded or (excluded is None and not train.get(family)):
                predicted[family] = [rank(base_graph(sources[family], row["base"]), row, models, make_example) for row in rows]
        for name, task in previous["prospective"].items():
            if task["family"] == excluded:
                repo = Repository(pilot / "python-only-transfer" / "repos" / f"{excluded}.git", allow_lazy_fetch=False)
                graph = graph_at(repo, task["base"], task["scope"])
                if graph_hash(graph) != task["base_graph_sha256"]:
                    raise ValueError(f"Pinned base graph changed for {name}.")
                fresh[name] = rank(graph, previous["prospective_predictions"][name], models, make_example)

    if predicted.keys() != historical.keys() or fresh.keys() != previous["prospective"].keys():
        raise ValueError("Every original held-out and fresh query needs a new forecast.")
    save(output / "forecasts.json", {"schema": SCHEMA, "reference_forecast_sha256": digest,
                                    "training_rows": previous["training_rows"], "seeds": SEEDS, "representation": representation,
                                    "historical_predictions": predicted, "fresh_replay_predictions": fresh})
    save(output / "forecast-receipt.json", {"sha256": read(output / "forecasts.json")[1]})


def score(prediction: dict, labels: dict) -> dict:
    if prediction["id"] != labels["id"]:
        raise ValueError("Forecast and outcome IDs must match.")
    return measure(prediction, labels["affected"], labels["other_edited_paths"])


def audit_movement(pilot: Path, predictions: dict, cases: dict) -> dict:
    sources = histories(pilot)
    by_repository = {}
    for family, rows in predictions.items():
        counts = Counter(affected_candidates=0, unchanged_counts=0, unchanged_endpoint_sketch=0, recovered=0,
                         unchanged_counts_and_roles=0)
        for row, labels in zip(rows, cases[family], strict=True):
            if not labels["affected"]:
                continue
            before, after = sources[family].graphs(Change(row["base"], row["id"], "", 0))
            item = endpoint_example(row["id"], MASKED_INTENT, row["base"], row["id"], before, after,
                                    tuple(row["anchors"]), training=True)
            if set(labels["affected"]) != item.affected or tuple(row["candidates"]) != item.context.modules:
                raise ValueError(f"Replayed outcome differs from the frozen labels for {row['id']}.")
            included = np.isin(item.context.modules, labels["affected"])
            unchanged_counts = np.all(item.context.state[:, :len(FEATURES)] == item.future[:, :len(FEATURES)], axis=1)
            unchanged_edges = np.all(item.context.state[:, -EDGE_DIMENSIONS:] == item.future[:, -EDGE_DIMENSIONS:], axis=1)
            unchanged_with_roles = np.all(item.context.state[:, :-EDGE_DIMENSIONS] == item.future[:, :-EDGE_DIMENSIONS], axis=1)
            counts.update({"affected_candidates": int(included.sum()),
                           "unchanged_counts": int((included & unchanged_counts).sum()),
                           "unchanged_endpoint_sketch": int((included & unchanged_edges).sum()),
                           "unchanged_counts_and_roles": int((included & unchanged_with_roles).sum()),
                           "recovered": int((included & unchanged_counts & ~unchanged_edges).sum())})
        by_repository[family] = dict(counts)
    return by_repository


def grade(pilot: Path, reference: Path, output: Path) -> None:
    forecast_data, digest = read(output / "forecasts.json")
    if forecast_data["schema"] != SCHEMA or read(output / "forecast-receipt.json")[0]["sha256"] != digest:
        raise ValueError("Use the original signed endpoint forecasts.")
    previous, reference_digest = read(reference / "forecasts.json")
    history_report, history_digest = read(reference / "historical-report.json")
    fresh_report, fresh_digest = read(reference / "prospective-report.json")
    if any(value != reference_digest for value in (forecast_data["reference_forecast_sha256"],
                                                   history_report["forecast_sha256"], fresh_report["forecast_sha256"])):
        raise ValueError("Outcomes must match the original and extended forecasts.")
    labels = history_report["results"]["held_out_repository"]["scored"]
    cases = {family: [score(prediction, label) for prediction, label in zip(rows, labels[family], strict=True)]
             for family, rows in forecast_data["historical_predictions"].items()}
    fresh = defaultdict(list)
    fresh_cases = {}
    for name, row in forecast_data["fresh_replay_predictions"].items():
        outcome = fresh_report["outcomes"][name]
        if outcome["validation"]["passed"]:
            result = score(row, outcome["metrics"])
            fresh_cases[name] = result
            fresh[previous["prospective"][name]["family"]].append(result)

    representation = forecast_data.get("representation", "endpoints")
    new_methods = tuple(ARMS[representation])
    methods = METHODS + new_methods
    matched, focus = new_methods[-2:]
    historical_summary = summarize(cases, methods=methods, focus=focus,
                                   controls=(*new_methods[:-1], "jepa", "retrieval", "reachability"))
    fresh_summary = summarize(fresh, methods=methods, focus=focus, controls=(matched,))
    coverage = audit_movement(pilot, forecast_data["historical_predictions"], cases)
    ablations = {"representation": compare_recall(cases, new_methods[0], "supervised"),
                 "temporal_jepa": compare_recall(cases, focus, matched)}
    if representation == "endpoints":
        ablations["signed_supervision"] = compare_recall(cases, "endpoint_signed", "endpoint_ranker")
    save(output / "report.json", {"schema": SCHEMA, "forecast_sha256": digest, "representation": representation,
                                  "label_reports_sha256": {"historical": history_digest, "fresh_replay": fresh_digest},
                                  "historical": historical_summary | {"scored": cases},
                                  "fresh_replay": fresh_summary | {"scored": fresh_cases},
                                  "paired_ablations": ablations,
                                  "movement_coverage_by_repository": coverage})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "grade"))
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--representation", choices=ARMS, default="endpoints", help="features to use when freezing forecasts")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.pilot, args.reference, args.output, args.representation)
    else:
        grade(args.pilot, args.reference, args.output)
