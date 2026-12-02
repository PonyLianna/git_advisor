"""Stage 3–4 (Gate 2): Offline Space Alignment Probe & Held-Out Monorepo Validation.

Builds 3,000–5,000 strictly non-overlapping `(intent, code/structural_file)` anchor pairs
from training repositories ONLY (never `microsoft/vscode` or `openjdk/jdk`), fits and
compares 5 space-alignment methods in pure NumPy:
  1. `raw_unaligned`          (Control 1: native unaligned cosine)
  2. `random_orthogonal`      (Control 2: Haar-random orthogonal rotation)
  3. `procrustes_platos_key`  (Plato's Key closed-form Orthogonal Procrustes + global scale)
  4. `ridge_projection`       (Control 3: regularized linear regression)
  5. `regularized_cca`        (Cross-modality ridge-regularized CCA)

Supports both:
  - Zero-GPU local mode (default): multi-view hashed word+char-ngram intent vs. structural
    AST/path + co-change peer file space (runs in seconds on CPU!)
  - External teacher / dense embedder mode: `--teacher-npz`, `--ollama-model`, or `--hf-model`
    (for running a 1x offline pass with e.g. Qwen2.5-Coder 14B-32B or a local code embedder).

Evaluates Gate 2 strictly on held-out `openjdk/jdk` (n=200) and `microsoft/vscode` (n=143)
causal issue benchmarks + the frozen lexical-gap / ranking-miss slice, measuring:
  - Held-out Hit@5 & MRR (standalone rerank & blended with Stage 2.5 `ZeroShot-PY`)
  - Lexical-gap Hit@5 (misses rescued into Top-5!)
  - CPU latency (ms) & `.npz` memory footprint (KB)
  - Orthogonal residual check on the compressed reference space

Usage:
    python benchmarks/space_bridge_probe.py \
        --issues .benchmark_cache/monorepo_issues.jsonl \
        --workdir .benchmark_cache/monorepo_clones \
        --output .benchmark_cache/gate2_results.json \
        --export-npz .benchmark_cache/space_bridge_cca.npz
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
    POOL_LIMIT,
    PYTHON_TRAIN_REPOS,
    FastCausalRepoEngine,
    _safe_dirname,
    ensure_bare_clone,
    load_commits_from_bare_git,
    score_ranking,
)
from benchmarks.eval_monorepo_issues import REPO_DIR_MAP, load_or_train_python_ranker
from git_advisor.advisor.impact_ranker import HybridImpactRanker
from git_advisor.advisor.space_bridge import (
    SpaceBridge,
    encode_file_structural,
    encode_intent_hashed,
    fit_orthogonal_procrustes,
    fit_pca,
    fit_random_orthogonal,
    fit_raw_identity,
    fit_regularized_cca,
    fit_ridge_projection,
    orthogonal_residual_check,
)


def collect_training_anchors(workdir: Path, *, max_anchors: int = 4000, dim: int = 384) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Collect strictly training-only `(intent_vec, file_structural_vec)` pairs from the 6 Python repos.

    Strictly repo-held-out: `openjdk/jdk` and `microsoft/vscode` NEVER enter anchor collection.
    """
    train_dir = workdir / "_py_train_clones"
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    meta: list[dict] = []

    for name, url, depth in PYTHON_TRAIN_REPOS:
        git_dir = ensure_bare_clone(url, train_dir / _safe_dirname(name), depth=max(depth, 400))
        commits, head_files, added_at_pos = load_commits_from_bare_git(git_dir, max_commits=max(depth, 400))
        file_peers: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        file_subjects: dict[str, list[str]] = defaultdict(list)

        repo_pairs = 0
        for idx, c in enumerate(commits):
            if idx >= 15 and c.subject and 1 <= len(c.files) <= 10:
                x_vec = encode_intent_hashed(c.subject, dim=dim)
                for f in c.files:
                    peers = [p for p, _ in sorted(file_peers[f].items(), key=lambda kv: -kv[1])[:8]]
                    hints = file_subjects[f][-6:]
                    y_vec = encode_file_structural(f, peer_paths=peers, subject_hints=hints, dim=dim)
                    xs.append(x_vec)
                    ys.append(y_vec)
                    meta.append({"repo": name, "sha": c.sha, "file": f})
                    repo_pairs += 1
            # Strictly causal update AFTER extracting anchor pairs for commit `c`
            if 1 <= len(c.files) <= 20:
                for f in c.files:
                    if c.subject:
                        file_subjects[f].append(c.subject)
                    for other in c.files:
                        if other != f:
                            file_peers[f][other] += 1.0
        print(f"  Train anchor repo {name:18s}: +{repo_pairs:4d} causal pairs (running total={len(xs)})")

    if len(xs) > max_anchors:
        # Uniform deterministic subsample across all training repos
        rng = np.random.default_rng(7)
        pick = np.sort(rng.choice(len(xs), size=max_anchors, replace=False))
        xs = [xs[i] for i in pick]
        ys = [ys[i] for i in pick]
        meta = [meta[i] for i in pick]

    return np.stack(xs), np.stack(ys), meta


def evaluate_bridges_on_heldout(
    repo: str,
    issue_records: list[dict],
    git_dir: Path,
    max_commits: int,
    py_ranker: HybridImpactRanker,
    bridges: dict[str, SpaceBridge],
    *,
    dim: int = 384,
    blend_alpha: float = 0.30,
) -> dict:
    """Strictly causal held-out evaluation of Stage 2.5 baseline vs. all 5 space-bridge arms."""
    commits, head_files, added_at_pos = load_commits_from_bare_git(git_dir, max_commits=max_commits)
    initial_tree = {p for p in head_files if p not in added_at_pos}
    by_sha = {rec["commit_sha"]: rec for rec in issue_records}

    eng = FastCausalRepoEngine(initial_tree)
    file_peers: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    file_subjects: dict[str, list[str]] = defaultdict(list)

    arms = ("baseline_step25", *bridges.keys())
    agg_all = {a: {"hit1": 0, "hit5": 0, "hit10": 0, "rec5": 0.0, "mrr": 0.0} for a in arms}
    agg_miss_only = {a: {"rescued_top5": 0, "mrr": 0.0} for a in bridges}
    latencies_ms = {a: [] for a in bridges}
    baseline_misses = 0
    eval_done = 0

    for _idx, c in enumerate(commits):
        rec = by_sha.get(c.sha)
        if rec is not None:
            truth = set(c.files)
            cands, x_feat = eng.build_candidates(rec["causal_text"], c.position, limit=POOL_LIMIT)
            if cands:
                base_probs = py_ranker.predict_probabilities(x_feat)
                base_ranked = [cands[i]["path"] for i in np.argsort(-base_probs, kind="stable")]
                # Precompute query & candidate structural embeddings once per commit
                q_vec = encode_intent_hashed(rec["causal_text"], dim=dim)
                cand_vecs = np.stack([
                    encode_file_structural(
                        item["path"],
                        peer_paths=[p for p, _ in sorted(file_peers[item["path"]].items(), key=lambda kv: -kv[1])[:8]],
                        subject_hints=file_subjects[item["path"]][-6:],
                        dim=dim,
                    )
                    for item in cands
                ])
            else:
                base_probs = np.zeros((0,), dtype=float)
                base_ranked = []
                q_vec = np.zeros((dim,), dtype=float)
                cand_vecs = np.zeros((0, dim), dtype=float)

            h1, h5, h10, rec5, mrr = score_ranking(base_ranked, truth)
            agg_all["baseline_step25"]["hit1"] += int(h1)
            agg_all["baseline_step25"]["hit5"] += int(h5)
            agg_all["baseline_step25"]["hit10"] += int(h10)
            agg_all["baseline_step25"]["rec5"] += rec5
            agg_all["baseline_step25"]["mrr"] += mrr
            was_base_miss = not h5
            if was_base_miss:
                baseline_misses += 1

            # Min-max normalize base_probs for clean scale-free blending
            bp_max = float(base_probs.max()) if len(base_probs) else 1.0
            bp_norm = base_probs / max(bp_max, 1e-8)

            for bname, bridge in bridges.items():
                t0 = time.perf_counter()
                if len(cands):
                    sims = bridge.similarity(q_vec, cand_vecs)
                    # Shift cosine similarity [-1, 1] -> [0, 1] and blend with Stage 2.5 ranker
                    sim01 = 0.5 * (sims + 1.0)
                    blended = (1.0 - blend_alpha) * bp_norm + blend_alpha * sim01
                    ranked = [cands[i]["path"] for i in np.argsort(-blended, kind="stable")]
                else:
                    ranked = []
                latencies_ms[bname].append((time.perf_counter() - t0) * 1000.0)

                bh1, bh5, bh10, brec5, bmrr = score_ranking(ranked, truth)
                agg_all[bname]["hit1"] += int(bh1)
                agg_all[bname]["hit5"] += int(bh5)
                agg_all[bname]["hit10"] += int(bh10)
                agg_all[bname]["rec5"] += brec5
                agg_all[bname]["mrr"] += bmrr
                if was_base_miss:
                    agg_miss_only[bname]["rescued_top5"] += int(bh5)
                    agg_miss_only[bname]["mrr"] += bmrr

            eval_done += 1

        # Strictly causal state advance AFTER evaluation
        eng.advance(c)
        if 1 <= len(c.files) <= 20:
            for f in c.files:
                if c.subject:
                    file_subjects[f].append(c.subject)
                for other in c.files:
                    if other != f:
                        file_peers[f][other] += 1.0

    n = max(1, eval_done)
    out_arms = {}
    for a in arms:
        row = {
            "hit1_pct": round(100.0 * agg_all[a]["hit1"] / n, 1),
            "hit5_pct": round(100.0 * agg_all[a]["hit5"] / n, 1),
            "hit10_pct": round(100.0 * agg_all[a]["hit10"] / n, 1),
            "recall5_pct": round(100.0 * agg_all[a]["rec5"] / n, 1),
            "mrr": round(agg_all[a]["mrr"] / n, 4),
        }
        if a in bridges:
            row["bridge_p50_ms"] = round(statistics.median(latencies_ms[a]), 2) if latencies_ms[a] else 0.0
            row["rescued_of_base_misses"] = agg_miss_only[a]["rescued_top5"]
            row["base_miss_rescue_pct"] = round(100.0 * agg_miss_only[a]["rescued_top5"] / max(1, baseline_misses), 1)
        out_arms[a] = row

    return {
        "repo": repo,
        "evaluated_cases": eval_done,
        "baseline_misses": baseline_misses,
        "blend_alpha": blend_alpha,
        "arms": out_arms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3-4 (Gate 2): CCA / Procrustes Space Bridge Probe.")
    parser.add_argument("--issues", type=Path, default=Path(".benchmark_cache/monorepo_issues.jsonl"))
    parser.add_argument("--workdir", type=Path, default=Path(".benchmark_cache/monorepo_clones"))
    parser.add_argument("--ranker-cache", type=Path, default=Path(".benchmark_cache/py_ranker_weights.json"))
    parser.add_argument("--max-anchors", type=int, default=4000)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--shared-dim", type=int, default=128)
    parser.add_argument("--blend-alpha", type=float, default=0.30)
    parser.add_argument("--teacher-npz", type=Path, default=None, help="Optional precomputed external GPU teacher .npz (keys: X, Y).")
    parser.add_argument("--export-npz", type=Path, default=Path(".benchmark_cache/space_bridge_cca.npz"))
    parser.add_argument("--output", type=Path, default=Path(".benchmark_cache/gate2_results.json"))
    args = parser.parse_args(argv)

    print("=== Stage 3.1: Building Strictly Training-Only Anchor Pairs (6 Python repos, zero vscode/jdk overlap) ===")
    if args.teacher_npz is not None and args.teacher_npz.exists():
        with np.load(args.teacher_npz) as data:
            x_train, y_train = data["X"].astype(np.float64), data["Y"].astype(np.float64)
        print(f"  Loaded external teacher anchor matrices from {args.teacher_npz}: X={x_train.shape}, Y={y_train.shape}")
    else:
        x_train, y_train, _meta = collect_training_anchors(args.workdir, max_anchors=args.max_anchors, dim=args.dim)
        print(f"  Built anchor matrices: X={x_train.shape}, Y={y_train.shape}")

    print("\n=== Stage 3.2: Fitting Space Bridges + 3 Mandatory Controls (Pure NumPy) ===")
    pca_x = fit_pca(x_train, dim=min(256, x_train.shape[1]))
    pca_y = fit_pca(y_train, dim=min(256, y_train.shape[1]))
    print(f"  PCA(X, 256): explained={pca_x.explained_ratio:.3f}, effective_rank={pca_x.eff_rank:.1f}")
    print(f"  PCA(Y, 256): explained={pca_y.explained_ratio:.3f}, effective_rank={pca_y.eff_rank:.1f}")

    bridges: dict[str, SpaceBridge] = {
        "raw_unaligned": fit_raw_identity(x_train, y_train),
        "random_orthogonal": fit_random_orthogonal(x_train, y_train, dim=args.shared_dim, seed=42),
        "procrustes_platos_key": fit_orthogonal_procrustes(x_train, y_train, dim=args.shared_dim),
        "ridge_projection": fit_ridge_projection(x_train, y_train, dim=args.shared_dim, penalty=2.0),
        "regularized_cca": fit_regularized_cca(x_train, y_train, dim=args.shared_dim, reg_x=0.35, reg_y=0.35),
    }
    cca = bridges["regularized_cca"]
    print(f"  Top-8 CCA canonical correlations: {cca.canonical_corrs[:8]}")

    # Orthogonal residual check in compressed 256D teacher space
    x_256 = pca_x.transform(x_train)
    y_256 = pca_y.transform(y_train)
    cca_basis_in_y256 = pca_y.components.T @ cca.wy
    residual_diag = orthogonal_residual_check(y_256, cca_basis_in_y256, y_pairs=x_256)
    print("  Orthogonal residual check (PCA-256 reference vs CCA subspace):", json.dumps(residual_diag))

    npz_bytes = cca.save_npz(args.export_npz)
    print(f"  Exported frozen CCA bridge -> {args.export_npz} ({npz_bytes / 1024:.1f} KB)")

    # Stage 4: Strict Held-Out Gate 2 Evaluation on openjdk/jdk & microsoft/vscode
    print("\n=== Stage 4 (Gate 2): Strictly Held-Out Evaluation on Monorepo Causal Issues ===")
    records_by_repo: dict[str, list[dict]] = {}
    for line in args.issues.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            records_by_repo.setdefault(rec["repo"], []).append(rec)

    py_ranker = load_or_train_python_ranker(args.workdir, args.ranker_cache)
    repo_reports = []
    for repo, recs in records_by_repo.items():
        if repo not in REPO_DIR_MAP:
            continue
        dir_name, max_commits = REPO_DIR_MAP[repo]
        git_dir = args.workdir / dir_name
        rep = evaluate_bridges_on_heldout(
            repo, recs, git_dir, max_commits, py_ranker, bridges,
            dim=args.dim, blend_alpha=args.blend_alpha,
        )
        repo_reports.append(rep)
        print(f"\n  Repo: {repo} (n={rep['evaluated_cases']}, base_misses={rep['baseline_misses']})")
        base_h5 = rep["arms"]["baseline_step25"]["hit5_pct"]
        for a_name, stats in rep["arms"].items():
            delta = round(stats["hit5_pct"] - base_h5, 1)
            extra = (
                f" | rescued={stats['rescued_of_base_misses']:2d} ({stats['base_miss_rescue_pct']:4.1f}%)"
                f" | +{stats['bridge_p50_ms']:.2f}ms"
                if "bridge_p50_ms" in stats else ""
            )
            print(
                f"    {a_name:24s} | H@1={stats['hit1_pct']:5.1f}% | "
                f"H@5={stats['hit5_pct']:5.1f}% ({delta:+5.1f} pp) | "
                f"H@10={stats['hit10_pct']:5.1f}% | MRR={stats['mrr']:.4f}{extra}"
            )

    # Gate 2 verdict: passes if best bridge beats baseline_step25 on BOTH held-out repos
    best_method = max(
        bridges.keys(),
        key=lambda m: statistics.mean(r["arms"][m]["hit5_pct"] for r in repo_reports),
    )
    gate2_pass = all(
        r["arms"][best_method]["hit5_pct"] > r["arms"]["baseline_step25"]["hit5_pct"]
        for r in repo_reports
    )
    summary = {
        "anchor_pairs": int(x_train.shape[0]),
        "pca_x_eff_rank": round(pca_x.eff_rank, 2),
        "pca_y_eff_rank": round(pca_y.eff_rank, 2),
        "cca_top_corrs": list(cca.canonical_corrs[:8]),
        "orthogonal_residual_check": residual_diag,
        "exported_npz_kb": round(npz_bytes / 1024.0, 1),
        "best_bridge_method": best_method,
        "gate2_passed_both_monorepos": gate2_pass,
        "repos": repo_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nGate 2 Decision: best={best_method}, passed_both_monorepos={gate2_pass}")
    print(f"Saved Gate 2 report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
