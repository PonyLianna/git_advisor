"""Causal baselines on a collected ChangePredictionExample dataset; seals results via sealed_runner.

Evaluates candidate rankings from the dataset fields without any future leakage:
  - bm25_only: sort candidates by bm25_score
  - hybrid_zero_shot: frozen default HybridImpactRanker over candidate scalar fields
  - hybrid_online: per-repo temporal refit using only earlier examples in that repo

Usage:
    python benchmarks/dataset_baseline.py --dataset dataset --sealed-dir benchmarks/sealed
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from git_advisor.application.impact_ranker import HybridImpactRanker, feature_matrix


def _feature_dict(candidate: dict[str, Any]) -> dict[str, Any]:
    role = str(candidate.get("role") or "code")
    symbols = str(candidate.get("symbol_summary") or "")
    return {
        "path": candidate.get("path", ""),
        "bm25_norm": float(candidate.get("bm25_score", 0.0)),
        "history_score": float(candidate.get("history_knn_score", 0.0)),
        "history_rank": None,
        "cochange_score": float(candidate.get("cochange_score", 0.0)),
        "cochange_rank": None,
        "undirected_hops": candidate.get("graph_hop_from_top_bm25"),
        "dependent_hops": None,
        "dependency_hops": None,
        "same_package": False,
        "shared_prefix_ratio": 0.0,
        "in_degree": int(candidate.get("in_degree", 0)),
        "out_degree": int(candidate.get("out_degree", 0)),
        "symbol_count": len([item for item in symbols.split(",") if item.strip()]),
        "role": role,
        "sources": ("bm25",) if candidate.get("bm25_score", 0.0) else (),
    }


def _score(ranked: list[str], positives: set[str]) -> tuple[bool, bool, float, float]:
    top5 = ranked[:5]
    hit1 = bool(ranked) and ranked[0] in positives
    hit5 = bool(positives & set(top5))
    recall5 = len(positives & set(top5)) / len(positives) if positives else 0.0
    mrr = 0.0
    for rank, path in enumerate(ranked[:10], 1):
        if path in positives:
            mrr = 1.0 / rank
            break
    return hit1, hit5, recall5, mrr


def _aggregate(examples: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(examples)
    if not n:
        return {"examples": 0, "pass_at_1": None, "pass_at_5": None, "recall_at_5": None, "mrr": None}
    return {
        "examples": n,
        "pass_at_1": round(sum(bool(e["hit1"]) for e in examples) / n, 4),
        "pass_at_5": round(sum(bool(e["hit5"]) for e in examples) / n, 4),
        "recall_at_5": round(statistics.mean(e["recall5"] for e in examples), 4),
        "mrr": round(statistics.mean(e["mrr"] for e in examples), 4),
    }


def evaluate_dataset(dataset_dir: Path) -> dict[str, Any]:
    shards = sorted(dataset_dir.glob("*/*.jsonl"))
    by_split: dict[str, list[dict]] = defaultdict(list)
    for shard in shards:
        split = shard.parent.name
        for line in shard.read_text(encoding="utf-8").splitlines():
            if line.strip():
                by_split[split].append(json.loads(line))
    result: dict[str, Any] = {"schema": "dataset-baseline-v1", "dataset": str(dataset_dir),
                              "shards": len(shards), "splits": {}}
    for split, records in sorted(by_split.items()):
        bm25_rows: list[dict] = []
        zero_rows: list[dict] = []
        online_rows: list[dict] = []
        by_repo: dict[str, list[dict]] = defaultdict(list)
        for record in records:
            by_repo[str(record.get("repo") or "")].append(record)
        for repo, repo_records in by_repo.items():
            history_examples: list[tuple[Any, Any]] = []
            for record in repo_records:
                candidates = record.get("candidates") or []
                if split != "train":
                    candidates = [
                        item for item in candidates
                        if not (int(item.get("label", 0)) == 1 and item.get("in_retrieval_pool") is False)
                    ]
                if not candidates:
                    continue
                positives = {str(item.get("path")) for item in record.get("positives") or [] if item.get("path")}
                if not positives:
                    continue
                features = [_feature_dict(item) for item in candidates]
                labels = [1.0 if item.get("path") in positives else 0.0 for item in candidates]
                x = feature_matrix(features)
                ranked_bm25 = [
                    item["path"] for item in sorted(candidates, key=lambda c: (-float(c.get("bm25_score", 0.0)), c.get("path", "")))
                ]
                zero_probs = HybridImpactRanker.default().predict_probabilities(x)
                ranked_zero = [
                    features[i]["path"] for i in sorted(range(len(features)),
                        key=lambda i: (-float(zero_probs[i]), features[i]["path"]))
                ]
                for bucket, ranked in ((bm25_rows, ranked_bm25), (zero_rows, ranked_zero)):
                    hit1, hit5, rec5, mrr = _score(ranked, positives)
                    bucket.append({"hit1": hit1, "hit5": hit5, "recall5": rec5, "mrr": mrr})
                ranker = HybridImpactRanker.fit(history_examples) if len(history_examples) >= 6 else HybridImpactRanker.default()
                probs = ranker.predict_probabilities(x)
                ranked_online = [features[i]["path"] for i in sorted(range(len(features)), key=lambda i: (-float(probs[i]), features[i]["path"]))]
                hit1, hit5, rec5, mrr = _score(ranked_online, positives)
                online_rows.append({"hit1": hit1, "hit5": hit5, "recall5": rec5, "mrr": mrr})
                if sum(labels) > 0:
                    history_examples.append((x, __import__("numpy").asarray(labels, dtype=float)))
        result["splits"][split] = {
            "bm25_only": _aggregate(bm25_rows),
            "hybrid_zero_shot": _aggregate(zero_rows),
            "hybrid_online": _aggregate(online_rows),
            "records": len(records),
            "repos": len(by_repo),
        }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate causal baselines on a collected dataset")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--sealed-dir", type=Path, default=None)
    parser.add_argument("--no-seal", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    result = evaluate_dataset(args.dataset)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not args.no_seal:
        from benchmarks.sealed_runner import seal_single_run
        sealed = seal_single_run(
            "dataset_baseline", result, question="Strictly causal dataset baseline PASS@k / MRR",
            inputs={"dataset": str(args.dataset.resolve()), "shards": result["shards"]},
            sealed_dir=args.sealed_dir,
        )
        print(f"Sealed record: {sealed}")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
