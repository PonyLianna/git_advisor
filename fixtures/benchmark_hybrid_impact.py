"""Freeze a history/attention fusion and locate misses using archived ground truth."""

import argparse
from pathlib import Path
from statistics import mean

from fixtures.benchmark_candidate_attention import grading_pairs
from fixtures.benchmark_module_impact import measure, summarize
from fixtures.benchmark_residual_transfer import read
from git_advisor.llm_review import save


TOP_K = 5
RANK_OFFSET = 10
METHOD = "history_attention_fusion"


def sealed(folder: Path) -> tuple[dict, str]:
    report, digest = read(folder / "forecasts.json")
    if read(folder / "forecast-receipt.json")[0]["sha256"] != digest:
        raise ValueError(f"Forecast receipt does not match in {folder}.")
    return report, digest


def fuse(history: list[str], attention: list[str]) -> list[str]:
    scores = dict.fromkeys(history + attention, 0.0)
    for ranking in (history, attention):
        for rank, path in enumerate(ranking, 1):
            scores[path] += 1 / (RANK_OFFSET + rank)
    # Stable ties favor the historical order, then the path.
    historical_order = {path: rank for rank, path in enumerate(history)}
    return sorted(scores, key=lambda path: (-scores[path], historical_order.get(path, TOP_K), path))[:TOP_K]


def inputs(pilot: Path) -> tuple[dict, dict, dict]:
    graph, graph_hash = sealed(pilot / "stage02-graph-candidates")
    attention, attention_hash = sealed(pilot / "optimizer-audit/attention")
    if attention["reference_sha256"] != graph_hash:
        raise ValueError("Attention and history forecasts have different candidate pools.")
    return graph["predictions"], attention["predictions"], {"stage02": graph_hash, "attention": attention_hash}


def freeze(pilot: Path, output: Path) -> None:
    stage, attention, receipts = inputs(pilot)
    forecasts = {}
    for family, rows in stage.items():
        forecasts[family] = []
        for row, second in zip(rows, attention[family], strict=True):
            if row["id"] != second["id"]:
                raise ValueError("Unaligned ranker inputs.")
            ranking = fuse(row["rankings"]["retrieval"], second["ranking"])
            forecasts[family].append({"id": row["id"], "ranking": ranking})
    file = output / "forecasts.json"
    save(file, {"inputs": receipts, "rank_offset": RANK_OFFSET, "predictions": forecasts})
    save(output / "forecast-receipt.json", {"sha256": read(file)[1]})


def grade(pilot: Path, output: Path) -> None:
    forecasts, digest = sealed(output)
    stage, _, receipts = inputs(pilot)
    if forecasts["inputs"] != receipts:
        raise ValueError("The fusion uses a different set of source forecasts.")
    truth = grading_pairs(pilot, pilot / "optimizer-audit/attention")
    ranked, coverage = {}, {}
    for family, rows in truth.items():
        ranked[family], coverage[family] = [], []
        for row, pooled, fusion in zip(rows, stage[family], forecasts["predictions"][family], strict=True):
            if not row["id"] == pooled["id"] == fusion["id"]:
                raise ValueError("Outcomes and forecasts contain different queries.")
            rankings = {**row["rankings"], METHOD: fusion["ranking"]}
            ranked[family].append(measure(pooled | {"rankings": rankings}, row["affected"], row["other_edited_paths"]))
            affected = set(row["affected"])
            if affected:
                available = affected & set(pooled["candidates"])
                shortlisted = affected & set(pooled["pool"])
                retrieved = affected & set(rankings["retrieval"])
                coverage[family].append({"id": row["id"], "missing_inventory": sorted(affected - available),
                                         "missing_pool": sorted(available - shortlisted),
                                         "outside_history_top5": sorted(shortlisted - retrieved),
                                         "history_hits": sorted(retrieved), "affected": len(affected)})
    fields = ("missing_inventory", "missing_pool", "outside_history_top5", "history_hits")
    macro = {field: mean(mean(len(row[field]) / row["affected"] for row in rows)
                         for rows in coverage.values() if rows) for field in fields}
    methods = ("retrieval", "target_attention", METHOD)
    summary = summarize(ranked, methods=methods, focus=METHOD, controls=methods[:2])
    save(output / "report.json", {"forecast_sha256": digest, "summary": summary,
                                  "coverage_macro": macro, "coverage_cases": coverage})
    print({method: summary["metrics"][method]["recall_at_5"]["mean"] for method in methods})
    print(macro)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "grade"))
    parser.add_argument("--pilot", type=Path, default=Path(".pilot"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    (freeze if args.phase == "freeze" else grade)(args.pilot, args.output)
