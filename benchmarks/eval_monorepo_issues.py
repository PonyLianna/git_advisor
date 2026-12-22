"""Stage 2 (Gate 1): Causal Issue-Anchored Benchmark Evaluation & Error Bucketing.

Compares the unmodified zero-GPU `git_advisor` retrieval stack (BM25 + History-KNN +
Co-Change + frozen Python-only HybridImpactRanker + Online In-Repo refit) on the EXACT
same commits under three strictly causal input arms:
  - Arm A (`commit_subject`): sparse Git commit title only (reproduces prior baseline)
  - Arm B (`issue_title_meta`): causal issue title + components + labels
  - Arm C (`issue_full`): full causal issue title + components + labels + pre-fix body + pre-fix comments

Buckets every remaining Top-5 miss on `issue_full` into:
  1. `low_information_ticket`: sparse/empty ticket (< 12 meaningful tokens)
  2. `true_lexical_gap_miss`: detailed ticket (>= 12 tokens) whose symptom text has zero
     specific filename/stem overlap with ground-truth touched files (frozen for Stage 3!)
  3. `ranking_miss_in_pool`: ground-truth file entered the top-40 pool but ranked #6..#40

Usage:
    python benchmarks/eval_monorepo_issues.py \
        --issues .benchmark_cache/monorepo_issues.jsonl \
        --workdir .benchmark_cache/monorepo_clones \
        --output .benchmark_cache/gate1_results.json \
        --lexical-gap-out .benchmark_cache/gate1_lexical_gap_misses.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.cross_repo_transfer import (
    METHODS,
    POOL_LIMIT,
    PYTHON_TRAIN_REPOS,
    FastCausalRepoEngine,
    load_commits_from_bare_git,
    score_ranking,
    train_python_ranker,
)
from git_advisor.application.grounding import content_tokens
from git_advisor.application.impact_ranker import FEATURE_NAMES, HybridImpactRanker


REPO_DIR_MAP = {
    "openjdk/jdk": ("openjdk__jdk.git", 1200),
    "microsoft/vscode": ("microsoft__vscode.git", 2000),
}

GENERIC_PATH_TOKENS = {
    "src", "test", "tests", "main", "java", "cpp", "hpp", "ts", "js", "py", "md",
    "json", "xml", "txt", "common", "browser", "node", "base", "core", "util",
    "utils", "impl", "share", "classes", "hotspot", "jdk", "vs", "workbench",
    "contrib", "platform", "editor", "services", "parts", "index", "init",
}


def load_or_train_python_ranker(workdir: Path, cache_path: Path) -> HybridImpactRanker:
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return HybridImpactRanker(
            weights=np.asarray(data["weights"], dtype=float),
            bias=float(data["bias"]),
            center=np.asarray(data["center"], dtype=float),
            scale=np.asarray(data["scale"], dtype=float),
            penalty=float(data["penalty"]),
            mode=str(data["mode"]),
            training_queries=int(data["training_queries"]),
        )
    train_dir = workdir / "_py_train_clones"
    ranker = train_python_ranker(train_dir, list(PYTHON_TRAIN_REPOS))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({
            "weights": ranker.weights.tolist(),
            "bias": ranker.bias,
            "center": ranker.center.tolist(),
            "scale": ranker.scale.tolist(),
            "penalty": ranker.penalty,
            "mode": ranker.mode,
            "training_queries": ranker.training_queries,
            "feature_names": list(FEATURE_NAMES),
        }, indent=2),
        encoding="utf-8",
    )
    return ranker


def _specific_path_tokens(paths: list[str] | set[str]) -> set[str]:
    out: set[str] = set()
    for p in paths:
        toks = content_tokens(p.replace("/", " ").replace("_", " ").replace(".", " ").replace("-", " "))
        out.update(t for t in toks if len(t) >= 3 and t not in GENERIC_PATH_TOKENS)
    return out


def _rank_all(cands: list[dict], x: np.ndarray, py_ranker: HybridImpactRanker,
              online_ranker: HybridImpactRanker) -> dict[str, list[str]]:
    if not cands:
        return {m: [] for m in METHODS}
    p_zs = py_ranker.predict_probabilities(x)
    p_on = online_ranker.predict_probabilities(x)
    return {
        "bm25_only": [item["path"] for item in sorted(cands, key=lambda d: (-d["bm25_norm"], d["path"]))],
        "history_knn": [item["path"] for item in sorted(cands, key=lambda d: (-d["history_score"], -d["bm25_norm"], d["path"]))],
        "cochange_only": [item["path"] for item in sorted(cands, key=lambda d: (-d["cochange_score"], -d["bm25_norm"], d["path"]))],
        "zero_shot_py_transfer": [cands[i]["path"] for i in np.argsort(-p_zs, kind="stable")],
        "online_in_repo": [cands[i]["path"] for i in np.argsort(-p_on, kind="stable")],
    }


def evaluate_repo_arms(repo: str, issue_records: list[dict], git_dir: Path, max_commits: int,
                       py_ranker: HybridImpactRanker) -> tuple[dict, list[dict]]:
    commits, head_files, added_at_pos = load_commits_from_bare_git(git_dir, max_commits=max_commits)
    initial_tree = {p for p in head_files if p not in added_at_pos}
    by_sha = {rec["commit_sha"]: rec for rec in issue_records}

    matched_positions = [i for i, c in enumerate(commits) if c.sha in by_sha]
    if not matched_positions:
        raise RuntimeError(f"No issue records matched commits in {git_dir}")

    eng = FastCausalRepoEngine(initial_tree)
    online_ranker = HybridImpactRanker.default()
    in_repo_examples: list[tuple[np.ndarray, np.ndarray]] = []
    first_eval = min(matched_positions)

    arms = ("commit_subject", "issue_title_meta", "issue_full")
    agg = {
        arm: {m: {"hit1": 0, "hit5": 0, "hit10": 0, "rec5": 0.0, "mrr": 0.0} for m in METHODS}
        for arm in arms
    }
    latencies_ms = {arm: [] for arm in arms}

    buckets = {
        "hit_top5": 0,
        "low_information_ticket": 0,
        "true_lexical_gap_miss": 0,
        "ranking_miss_in_pool": 0,
        "other_miss_with_overlap": 0,
    }
    lexical_gap_cases: list[dict] = []
    eval_done = 0

    for idx, c in enumerate(commits):
        rec = by_sha.get(c.sha)
        if rec is not None:
            truth = set(c.files)
            title_meta = rec["issue_title"]
            if rec.get("issue_components"):
                title_meta += " " + " ".join(rec["issue_components"])
            if rec.get("issue_labels"):
                title_meta += " " + " ".join(rec["issue_labels"])

            queries = {
                "commit_subject": c.subject,
                "issue_title_meta": title_meta.strip(),
                "issue_full": rec["causal_text"],
            }

            arm_outputs: dict[str, tuple[list[dict], dict[str, list[str]]]] = {}
            for arm in arms:
                t0 = time.perf_counter()
                cands, x = eng.build_candidates(queries[arm], c.position, limit=POOL_LIMIT)
                ranked_map = _rank_all(cands, x, py_ranker, online_ranker)
                latencies_ms[arm].append((time.perf_counter() - t0) * 1000.0)
                arm_outputs[arm] = (cands, ranked_map)

                for m_name, ranked in ranked_map.items():
                    h1, h5, h10, rec5, mrr = score_ranking(ranked, truth)
                    agg[arm][m_name]["hit1"] += int(h1)
                    agg[arm][m_name]["hit5"] += int(h5)
                    agg[arm][m_name]["hit10"] += int(h10)
                    agg[arm][m_name]["rec5"] += rec5
                    agg[arm][m_name]["mrr"] += mrr

            # Error bucketing on `issue_full` using `zero_shot_py_transfer`
            full_cands, full_ranked = arm_outputs["issue_full"]
            zs_ranked = full_ranked["zero_shot_py_transfer"]
            pool_paths = {item["path"] for item in full_cands}
            if truth & set(zs_ranked[:5]):
                buckets["hit_top5"] += 1
            else:
                issue_toks = set(content_tokens(rec["causal_text"]))
                spec_path_toks = _specific_path_tokens(truth)
                overlap = sorted(issue_toks & spec_path_toks)
                in_pool = bool(truth & pool_paths)
                if len(issue_toks) < 12:
                    bucket = "low_information_ticket"
                elif in_pool:
                    bucket = "ranking_miss_in_pool"
                elif len(overlap) == 0:
                    bucket = "true_lexical_gap_miss"
                else:
                    bucket = "other_miss_with_overlap"
                buckets[bucket] += 1

                if bucket in {"true_lexical_gap_miss", "ranking_miss_in_pool"}:
                    lexical_gap_cases.append({
                        **rec,
                        "miss_bucket": bucket,
                        "issue_token_count": len(issue_toks),
                        "specific_path_overlap": overlap,
                        "truth_in_top40_pool": in_pool,
                        "top5_predicted_issue_full": zs_ranked[:5],
                        "top5_predicted_commit_subject": arm_outputs["commit_subject"][1]["zero_shot_py_transfer"][:5],
                    })

            eval_done += 1
            # Strictly post-evaluation online refit using commit_subject pool
            subj_cands, subj_x = eng.build_candidates(c.subject, c.position, limit=POOL_LIMIT)
            if subj_cands:
                y = np.array([1.0 if item["path"] in truth else 0.0 for item in subj_cands], dtype=float)
                if y.sum() > 0:
                    in_repo_examples.append((subj_x, y))
            if eval_done % 40 == 0 and len(in_repo_examples) >= 15:
                online_ranker = HybridImpactRanker.fit(in_repo_examples)
        else:
            if idx >= 15 and 1 <= len(c.files) <= 15 and c.subject:
                cands_w, x_w = eng.build_candidates(c.subject, c.position, limit=POOL_LIMIT)
                if cands_w:
                    truth_w = set(c.files)
                    y_w = np.array([1.0 if item["path"] in truth_w else 0.0 for item in cands_w], dtype=float)
                    if y_w.sum() > 0:
                        in_repo_examples.append((x_w, y_w))
            if idx == first_eval - 1 and len(in_repo_examples) >= 15:
                online_ranker = HybridImpactRanker.fit(in_repo_examples)

        eng.advance(c)

    n = max(1, eval_done)
    summary_arms = {}
    for arm in arms:
        summary_arms[arm] = {
            "p50_ms": round(statistics.median(latencies_ms[arm]), 1) if latencies_ms[arm] else 0.0,
            "methods": {
                m: {
                    "hit1_pct": round(100.0 * agg[arm][m]["hit1"] / n, 1),
                    "hit5_pct": round(100.0 * agg[arm][m]["hit5"] / n, 1),
                    "hit10_pct": round(100.0 * agg[arm][m]["hit10"] / n, 1),
                    "recall5_pct": round(100.0 * agg[arm][m]["rec5"] / n, 1),
                    "mrr": round(agg[arm][m]["mrr"] / n, 4),
                }
                for m in METHODS
            },
        }

    report = {
        "repo": repo,
        "evaluated_cases": eval_done,
        "tracked_files_head": len(head_files),
        "arms": summary_arms,
        "error_buckets_issue_full_zs": buckets,
    }
    return report, lexical_gap_cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate 1: Evaluate unmodified git_advisor on causal monorepo issues.")
    parser.add_argument("--issues", type=Path, default=Path(".benchmark_cache/monorepo_issues.jsonl"))
    parser.add_argument("--workdir", type=Path, default=Path(".benchmark_cache/monorepo_clones"))
    parser.add_argument("--ranker-cache", type=Path, default=Path(".benchmark_cache/py_ranker_weights.json"))
    parser.add_argument("--output", type=Path, default=Path(".benchmark_cache/gate1_results.json"))
    parser.add_argument("--lexical-gap-out", type=Path, default=Path(".benchmark_cache/gate1_lexical_gap_misses.jsonl"))
    args = parser.parse_args(argv)

    records_by_repo: dict[str, list[dict]] = {}
    for line in args.issues.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        records_by_repo.setdefault(rec["repo"], []).append(rec)

    py_ranker = load_or_train_python_ranker(args.workdir, args.ranker_cache)

    all_reports = []
    all_lex_misses = []
    for repo, recs in records_by_repo.items():
        if repo not in REPO_DIR_MAP:
            continue
        dir_name, max_commits = REPO_DIR_MAP[repo]
        git_dir = args.workdir / dir_name
        print(f"\n=== Gate 1 Evaluation: {repo} (n={len(recs)} causal issue cases) ===")
        rep, lex_misses = evaluate_repo_arms(repo, recs, git_dir, max_commits, py_ranker)
        all_reports.append(rep)
        all_lex_misses.extend(lex_misses)

        for arm_name in ("commit_subject", "issue_title_meta", "issue_full"):
            a = rep["arms"][arm_name]
            bm = a["methods"]["bm25_only"]
            zs = a["methods"]["zero_shot_py_transfer"]
            on = a["methods"]["online_in_repo"]
            print(
                f"  {arm_name:18s} (p50={a['p50_ms']:5.1f}ms) | "
                f"BM25 H@5={bm['hit5_pct']:5.1f}% (MRR={bm['mrr']:.3f}) | "
                f"ZeroShot-PY H@5={zs['hit5_pct']:5.1f}% (H@1={zs['hit1_pct']:4.1f}%, MRR={zs['mrr']:.3f}) | "
                f"Online H@5={on['hit5_pct']:5.1f}%"
            )
        print("  Error buckets (issue_full / ZeroShot-PY):", json.dumps(rep["error_buckets_issue_full_zs"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"repos": all_reports}, indent=2), encoding="utf-8")

    args.lexical_gap_out.parent.mkdir(parents=True, exist_ok=True)
    with args.lexical_gap_out.open("w", encoding="utf-8") as fp:
        for row in all_lex_misses:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nSaved Gate 1 report -> {args.output}")
    print(f"Froze {len(all_lex_misses)} Stage-3 lexical-gap / ranking-miss cases -> {args.lexical_gap_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
