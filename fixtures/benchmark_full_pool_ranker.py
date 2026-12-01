"""Test a learned, history-aware reranker over every candidate in a given pool."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fixtures.benchmark_candidate_attention import grading_pairs
from fixtures.benchmark_hybrid_impact import sealed
from fixtures.benchmark_module_impact import (HistoricalRetrieval, MASKED_INTENT, load_history,
                                              measure, summarize)
from fixtures.benchmark_residual_transfer import read
from fixtures.benchmark_signed_impact import base_graph
from fixtures.replay_impact_paths import context, forecast, histories
from git_advisor.llm_review import save


METHOD = "full_pool_reranker"
INVENTORY = "full_inventory_reranker"
CONTROLS = ("retrieval", "target_attention")


def features(query, ranking):
    ranks = {path: 1 / rank for rank, path in enumerate(ranking, 1)}
    return np.column_stack(([ranks[path] for path in query.modules], query.relative, query.orientation, query.state))


def history_rank(retrieval, query, family):
    return retrieval.rank(query, family, forecast(query, {})["rankings"]["distance"], limit=None)


def fit(training: dict):
    x, y, weights = [], [], []
    for family, rows in training.items():
        retrieval = HistoricalRetrieval({name: examples for name, examples in training.items() if name != family})
        for item, _ in rows:
            query = item.context
            target = np.array([path in item.affected for path in query.modules], dtype=np.int8)
            if not len(target):
                continue
            x.append(features(query, history_rank(retrieval, query, family)))
            y.append(target)
            count = int(target.sum())
            if 0 < count < len(target):
                weights.append(np.where(target, .5 / count, .5 / (len(target) - count)))
            else:
                weights.append(np.full(len(target), 1 / len(target)))
    train, weight = np.concatenate(x), np.concatenate(weights)
    scaler = StandardScaler().fit(train, sample_weight=weight)
    model = LogisticRegression(C=.1, max_iter=300)
    model.fit(scaler.transform(train), np.concatenate(y), sample_weight=weight)
    return scaler, model


def freeze(pilot: Path, output: Path) -> None:
    original, original_hash = sealed(pilot / "stage02-graph-candidates")
    train, _, _, history_hash = load_history(pilot, include_test=False)
    if original["history_sha256"] != history_hash:
        raise ValueError("Use the registered chronology.")
    sources, models, results = histories(pilot), {}, {}
    for family, rows in original["predictions"].items():
        key = family if train.get(family) else None
        training = {name: examples for name, examples in train.items() if name != key and examples}
        if key not in models:
            models[key] = (*fit(training), HistoricalRetrieval(training))
        scaler, model, retrieval = models[key]
        results[family] = []
        for row in rows:
            graph = base_graph(sources[family], row["base"])
            start = perf_counter()
            query = context(graph, MASKED_INTENT, tuple(row["anchors"]))
            history = history_rank(retrieval, query, family)
            if list(query.modules) != row["candidates"] or history[:5] != row["rankings"]["retrieval"]:
                raise ValueError(f"Replayed input does not match the frozen baseline for {row['id']}.")
            history_seconds = perf_counter() - start
            logits = model.decision_function(scaler.transform(features(query, history)))
            scores = dict(zip(query.modules, logits, strict=True))
            positions = {path: i for i, path in enumerate(history)}
            order = {path: (-float(score), positions[path]) for path, score in scores.items()}
            rankings = {METHOD: sorted(row["pool"], key=order.__getitem__)[:5],
                        INVENTORY: sorted(query.modules, key=order.__getitem__)[:5]}
            results[family].append({"id": row["id"], "rankings": rankings,
                                    "history_seconds": history_seconds, "ranked_seconds": perf_counter() - start})
        print(f"{family}: froze {len(rows)} rerankings with {sum(map(len, training.values()))} training queries", flush=True)
    path = output / "forecasts.json"
    save(path, {"stage02_sha256": original_hash, "history_sha256": history_hash, "predictions": results})
    save(output / "forecast-receipt.json", {"sha256": read(path)[1]})


def grade(pilot: Path, output: Path) -> None:
    forecasts, digest = sealed(output)
    original, original_hash = sealed(pilot / "stage02-graph-candidates")
    if forecasts["stage02_sha256"] != original_hash:
        raise ValueError("Use the same Stage 02 candidate pools.")
    truth = grading_pairs(pilot, pilot / "optimizer-audit/attention")
    scored, timing, disagreement = {}, [], []
    for family, rows in truth.items():
        scored[family] = []
        for row, base, fresh in zip(rows, original["predictions"][family], forecasts["predictions"][family], strict=True):
            if not row["id"] == fresh["id"] == base["id"]:
                raise ValueError("Misaligned frozen queries.")
            if not (set(fresh["rankings"][METHOD]) <= set(base["pool"])
                    and set(fresh["rankings"][INVENTORY]) <= set(base["candidates"])):
                raise ValueError("A ranking exceeds its candidate set.")
            rankings = row["rankings"] | fresh["rankings"]
            scored[family].append(measure(base | {"rankings": rankings}, row["affected"], row["other_edited_paths"]))
            timing.append((fresh["history_seconds"], fresh["ranked_seconds"]))
            if row["affected"] and set(rankings[METHOD]) != set(rankings["retrieval"]):
                affected = set(row["affected"])
                disagreement.append(len(affected & set(rankings[METHOD])) - len(affected & set(rankings["retrieval"])))
    result = summarize(scored, methods=(*CONTROLS, METHOD, INVENTORY), focus=METHOD, controls=CONTROLS)
    ms = {label: median(value[i] for value in timing) * 1000 for i, label in enumerate(("history", "reranker"))}
    compared = {"queries": len(disagreement), "wins": sum(v > 0 for v in disagreement),
                "losses": sum(v < 0 for v in disagreement)}
    save(output / "report.json", {"forecast_sha256": digest, "summary": result,
                                  "median_cached_ms": ms, "disagreements": compared, "scored": scored})
    print({name: fields["recall_at_5"]["mean"] for name, fields in result["metrics"].items()}, flush=True)
    print(result[f"{METHOD}_minus_control"], compared, ms, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "grade"))
    parser.add_argument("--pilot", default=Path(".pilot"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    opts = parser.parse_args()
    (freeze if opts.phase == "freeze" else grade)(opts.pilot, opts.output)
