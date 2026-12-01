"""Compare target-conditioned attention with frozen repository-impact rankers."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fixtures.benchmark_graph02_candidates import message_example
from fixtures.benchmark_module_impact import MASKED_INTENT, load_history, measure, summarize
from fixtures.benchmark_residual_transfer import read
from fixtures.benchmark_signed_impact import base_graph
from fixtures.replay_impact_paths import EPOCHS, SEEDS, histories, inputs, training_batch
from git_advisor.llm_review import save


NEIGHBORS = 12
METHOD = "target_attention"


def example_inputs(query) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parts = inputs(query, "directed")
    features = np.column_stack(parts)
    width = features.shape[1]
    tokens = np.zeros((NEIGHBORS + 1, width), dtype=np.float32)
    mask = np.zeros(NEIGHBORS + 1, dtype=bool)
    mask[0] = True  # A null token covers isolated anchors and affects every query equally.
    neighbors = sorted((i for i, path in enumerate(query.modules) if query.distances.get(path, 99) <= 2),
                       key=lambda i: (query.distances[query.modules[i]], -query.relative[i, 1], query.modules[i]))[:NEIGHBORS]
    tokens[1:1 + len(neighbors)] = features[neighbors]
    mask[1:1 + len(neighbors)] = True
    return features, tokens, mask


class CandidateAttention(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 16))
        self.query = nn.Linear(16, 16)
        self.key = nn.Linear(16, 16)
        self.value = nn.Linear(16, 16)
        self.rank = nn.Sequential(nn.Linear(32, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, candidates, context, mask, owners):
        target = self.encoder(candidates)
        memory = self.encoder(context)
        key, value = self.key(memory)[owners], self.value(memory)[owners]
        attention = (key * self.query(target)[:, None, :]).sum(-1) / 4
        attention = attention.masked_fill(~mask[owners], -torch.inf).softmax(-1)
        readout = (attention[..., None] * value).sum(1)
        return self.rank(torch.cat((target, readout), dim=1)).squeeze(1)


def fit(rows: list, seeds: tuple[int, ...]):
    examples = [row for row in rows if row.context.modules]
    base, path, _, target, weights = training_batch(examples, "directed")
    features = torch.cat((base, path), dim=1)
    tokens, masks, offsets = [], [], [0]
    for row in examples:
        _, context, mask = example_inputs(row.context)
        tokens.append(context)
        masks.append(mask)
        offsets.append(offsets[-1] + len(row.context.modules))
    context, mask = torch.from_numpy(np.stack(tokens)), torch.from_numpy(np.stack(masks))
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed + 41)
        model = CandidateAttention(features.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        for _ in range(EPOCHS):
            for group in torch.randperm(len(examples), generator=rng).split(12):
                selected = group.tolist()
                ids = torch.cat([torch.arange(offsets[row], offsets[row + 1]) for row in selected])
                owners = torch.repeat_interleave(torch.arange(len(selected)),
                                                 torch.tensor([offsets[row + 1] - offsets[row] for row in selected]))
                logits = model(features[ids], context[group], mask[group], owners)
                loss = (F.binary_cross_entropy_with_logits(logits, target[ids], reduction="none") * weights[ids]).sum() / weights[ids].sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        models.append(model.eval())
    return models


def predict(graph, frozen: dict, models: list) -> dict:
    start = perf_counter()
    query = message_example(frozen["id"], MASKED_INTENT, frozen["base"], None, graph, None, tuple(frozen["anchors"])).context
    if list(query.modules) != frozen["candidates"]:
        raise ValueError(f"Mismatched candidate inventory for {frozen['id']}.")
    features, tokens, mask = example_inputs(query)
    positions = {path: i for i, path in enumerate(query.modules)}
    pool = frozen["pool"]
    candidates = torch.from_numpy(features[[positions[path] for path in pool]])
    with torch.no_grad():
        scores = torch.stack([model(candidates, torch.from_numpy(tokens[None]), torch.from_numpy(mask[None]),
                                    torch.zeros(len(pool), dtype=torch.long)) for model in models]).mean(0).tolist()
    by_path = dict(zip(pool, scores, strict=True))
    rank = sorted(pool, key=lambda path: (-by_path[path], path))[:5]
    return {"id": frozen["id"], "ranking": rank, "cached_base_scoring_seconds": perf_counter() - start}


def freeze(pilot: Path, output: Path) -> None:
    torch.set_num_threads(1)
    stage = pilot / "stage02-graph-candidates"
    original, original_hash = read(stage / "forecasts.json")
    if read(stage / "forecast-receipt.json")[0]["sha256"] != original_hash:
        raise ValueError("Compare with the frozen Stage 02 pools.")
    train, _, _, history_hash = load_history(pilot, make_example=message_example, include_test=False)
    if history_hash != original["history_sha256"]:
        raise ValueError("Use the original chronological split.")
    sources = histories(pilot)
    predictions, model_cache = {}, {}
    for family, rows in original["predictions"].items():
        excluded = family if train.get(family) else None
        if excluded not in model_cache:
            examples = [row for name, entries in train.items() if name != excluded for row, _ in entries]
            model_cache[excluded] = fit(examples, SEEDS)
        predictions[family] = [predict(base_graph(sources[family], row["base"]), row, model_cache[excluded]) for row in rows]
        print(f"Sealed {len(rows)} {family} attention rankings.", flush=True)
    path = output / "forecasts.json"
    save(path, {"schema": "target-conditioned-repository-attention-v1", "reference_sha256": original_hash,
                "history_sha256": history_hash, "seeds": SEEDS, "predictions": predictions})
    save(output / "forecast-receipt.json", {"sha256": read(path)[1]})


def grading_pairs(pilot: Path, output: Path) -> dict:
    forecast, digest = read(output / "forecasts.json")
    stage = pilot / "stage02-graph-candidates"
    original, hashes = read(stage / "forecasts.json")
    observed, observed_hash = read(pilot / "module-impact-jepa-2026-11-30" / "historical-report.json")
    stage_report, _ = read(stage / "report.json")
    if (forecast["reference_sha256"] != hashes or digest != read(output / "forecast-receipt.json")[0]["sha256"]
            or stage_report["forecast_sha256"] != hashes or stage_report["label_report_sha256"] != observed_hash):
        raise ValueError("Forecast and label receipts do not match.")
    truth = observed["results"]["held_out_repository"]["scored"]
    scored = defaultdict(list)
    for family, predictions in forecast["predictions"].items():
        for next_row, old, outcome in zip(predictions, original["predictions"][family], truth[family], strict=True):
            if next_row["id"] != old["id"] or old["id"] != outcome["id"] or not set(next_row["ranking"]) <= set(old["pool"]):
                raise ValueError("The query alignments or candidate budgets differ.")
            ranks = old["rankings"] | {METHOD: next_row["ranking"]}
            row = measure(old | {"rankings": ranks}, outcome["affected"], outcome["other_edited_paths"])
            scored[family].append(row | {"rankings": ranks, "cached_base_scoring_seconds": next_row["cached_base_scoring_seconds"]})
    return dict(scored)


def grade(pilot: Path, output: Path) -> None:
    scored = grading_pairs(pilot, output)
    methods = tuple(next(iter(scored.values()))[0]["rankings"])
    result = summarize(scored, methods=methods, focus=METHOD, controls=("retrieval", "role_message_supervised", "role_message_jepa"))
    budget = {}
    for limit in range(1, 6):
        budget[str(limit)] = {}
        for method in methods:
            groups, all_rows = [], []
            for rows in scored.values():
                affected_scores, query_scores = [], []
                for row in rows:
                    affected, ranked = set(row["affected"]), row["rankings"][method][:limit]
                    hits = len(affected.intersection(ranked))
                    query_scores.append((len(ranked), hits))
                    if affected:
                        affected_scores.append((hits / len(affected), bool(hits), hits == len(affected)))
                if affected_scores:
                    groups.append([mean(metric) for metric in zip(*affected_scores, strict=True)])
                all_rows.extend(query_scores)
            recall, hit, complete = [mean(metric) for metric in zip(*groups, strict=True)]
            shown, matched = [sum(n) for n in zip(*all_rows, strict=True)]
            budget[str(limit)][method] = {"macro_recall": recall, "macro_hit_rate": hit, "macro_complete_rate": complete,
                                           "shown": shown, "matched": matched, "micro_precision": matched / shown if shown else None,
                                           "mean_suggestions": shown / len(all_rows), "mean_unmatched": (shown - matched) / len(all_rows)}
    durations = sorted(row["cached_base_scoring_seconds"] for rows in scored.values() for row in rows)
    save(output / "report.json", {"protocol": "320 archived base-only graph queries with shared candidate pools of up to 24 files",
                                  "summary": result, "budget": budget,
                                  "cached_graph_attention_ms": (np.quantile(durations, [.5, .95]) * 1000).tolist(),
                                  "scored": scored})
    print({method: round(value["macro_recall"], 4) for method, value in budget["5"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "grade"))
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (freeze if args.phase == "freeze" else grade)(args.pilot, args.output)
