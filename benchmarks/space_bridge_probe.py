"""Stage 3–4 (Gate 2): Cross-Modal Space Alignment Probe (Monorepo & 12-Language Polyglot).

Supports TWO end-to-end workflows with arbitrary embedding dimensions (384..4096+):

1. Zero-GPU local baseline (default):
   python benchmarks/space_bridge_probe.py --polyglot --eval-per-repo 100

2. External Neural Teacher / Student `.npz` workflow (HuggingFace GPU / Colab / Ollama):
   # Step 1: Dump leak-free training anchor texts & held-out eval texts (12 languages or monorepo)
   python benchmarks/space_bridge_probe.py --polyglot --eval-per-repo 100 --dump-texts .benchmark_cache/polyglot_texts

   # Step 2: Encode dumped texts into teacher_train.npz + heldout_eval.npz
   python benchmarks/extract_teacher_npz.py \
       --texts-dir .benchmark_cache/polyglot_texts \
       --backend hf --x-model BAAI/bge-small-en-v1.5 --y-model Qwen/Qwen2.5-Coder-7B \
       --out-train .benchmark_cache/teacher_train.npz \
       --out-eval .benchmark_cache/heldout_eval.npz

   # Step 3: Score Gate 2 on CPU across all 12 languages + all 5 alignment methods & controls
   python benchmarks/space_bridge_probe.py --polyglot --eval-per-repo 100 \
       --teacher-npz .benchmark_cache/teacher_train.npz \
       --eval-npz .benchmark_cache/heldout_eval.npz \
       --output .benchmark_cache/gate2_polyglot_results.json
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


# 12 completely unseen repositories spanning 12 major programming languages (zero overlap with 6 Python train repos)
POLYGLOT_12_REPOS: tuple[tuple[str, str, str, int], ...] = (
    ("pallets/werkzeug", "Python", "https://github.com/pallets/werkzeug.git", 350),
    ("BurntSushi/ripgrep", "Rust", "https://github.com/BurntSushi/ripgrep.git", 350),
    ("fmtlib/fmt", "C++", "https://github.com/fmtlib/fmt.git", 350),
    ("redis/redis", "C", "https://github.com/redis/redis.git", 350),
    ("jellyfin/jellyfin", "C#", "https://github.com/jellyfin/jellyfin.git", 350),
    ("spring-projects/spring-boot", "Java", "https://github.com/spring-projects/spring-boot.git", 350),
    ("ktorio/ktor", "Kotlin", "https://github.com/ktorio/ktor.git", 350),
    ("eclipse-theia/theia", "TypeScript", "https://github.com/eclipse-theia/theia.git", 350),
    ("mrdoob/three.js", "JavaScript", "https://github.com/mrdoob/three.js.git", 350),
    ("caddyserver/caddy", "Go", "https://github.com/caddyserver/caddy.git", 350),
    ("rubocop/rubocop", "Ruby", "https://github.com/rubocop/rubocop.git", 350),
    ("laravel/framework", "PHP", "https://github.com/laravel/framework.git", 350),
)


def format_file_context_text(path: str, peer_paths: list[str] | tuple[str, ...] = (),
                             subject_hints: list[str] | tuple[str, ...] = ()) -> str:
    """Compact deterministic text summary of a file + its causal co-change peers for neural/hashed encoding."""
    parts = [f"File: {path}"]
    if peer_paths:
        parts.append("Co-changes: " + ", ".join(peer_paths[:6]))
    if subject_hints:
        parts.append("History: " + " | ".join(h[:90] for h in subject_hints[-4:]))
    return "\n".join(parts)


def collect_training_anchors(
    workdir: Path,
    *,
    max_anchors: int = 4000,
    dim: int = 384,
    return_texts: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Collect strictly training-only `(intent, structural_file)` anchor pairs from the 6 Python train repos."""
    train_dir = workdir / "_py_train_clones"
    rows: list[dict] = []

    for name, url, depth in PYTHON_TRAIN_REPOS:
        git_dir = ensure_bare_clone(url, train_dir / _safe_dirname(name), depth=max(depth, 400))
        commits, _head_files, _added = load_commits_from_bare_git(git_dir, max_commits=max(depth, 400))
        file_peers: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        file_subjects: dict[str, list[str]] = defaultdict(list)

        repo_pairs = 0
        for idx, c in enumerate(commits):
            if idx >= 15 and c.subject and 1 <= len(c.files) <= 10:
                for f in c.files:
                    peers = [p for p, _ in sorted(file_peers[f].items(), key=lambda kv: -kv[1])[:8]]
                    hints = file_subjects[f][-6:]
                    rows.append({
                        "repo": name,
                        "language": "Python",
                        "sha": c.sha,
                        "file": f,
                        "intent_text": c.subject,
                        "peers": peers,
                        "hints": hints,
                        "file_text": format_file_context_text(f, peers, hints),
                    })
                    repo_pairs += 1
            if 1 <= len(c.files) <= 20:
                for f in c.files:
                    if c.subject:
                        file_subjects[f].append(c.subject)
                    for other in c.files:
                        if other != f:
                            file_peers[f][other] += 1.0
        print(f"  Train anchor repo {name:18s}: +{repo_pairs:4d} causal pairs (running total={len(rows)})")

    if len(rows) > max_anchors:
        rng = np.random.default_rng(7)
        pick = np.sort(rng.choice(len(rows), size=max_anchors, replace=False))
        rows = [rows[i] for i in pick]

    if return_texts:
        return np.zeros((0, dim)), np.zeros((0, dim)), rows

    xs = np.stack([encode_intent_hashed(r["intent_text"], dim=dim) for r in rows])
    ys = np.stack([
        encode_file_structural(r["file"], peer_paths=r["peers"], subject_hints=r["hints"], dim=dim)
        for r in rows
    ])
    return xs, ys, rows


class EvalEmbeddingStore:
    """Lookup table for precomputed dense neural eval embeddings (`heldout_eval.npz`)."""

    def __init__(self, query_map: dict[str, np.ndarray], file_map: dict[str, np.ndarray],
                 dim_x: int, dim_y: int):
        self.query_map = query_map
        self.file_map = file_map
        self.dim_x = dim_x
        self.dim_y = dim_y

    @classmethod
    def load_npz(cls, path: Path) -> EvalEmbeddingStore:
        with np.load(path, allow_pickle=False) as data:
            q_keys = [str(k) for k in data["query_keys"].tolist()]
            q_vecs = data["query_vecs"].astype(np.float64)
            f_keys = [str(k) for k in data["file_keys"].tolist()]
            f_vecs = data["file_vecs"].astype(np.float64)
        q_map = {k: q_vecs[i] for i, k in enumerate(q_keys)}
        f_map = {k: f_vecs[i] for i, k in enumerate(f_keys)}
        return cls(q_map, f_map, int(q_vecs.shape[1]), int(f_vecs.shape[1]))


def _prepare_target_eval_specs(
    repo: str,
    language: str,
    git_dir: Path,
    max_commits: int,
    *,
    issue_records: list[dict] | None = None,
    eval_per_repo: int = 100,
) -> tuple[list, set[str], dict[str, str]]:
    """Return `(commits, initial_tree, eval_intent_by_sha)` strictly causally."""
    commits, head_files, added_at_pos = load_commits_from_bare_git(git_dir, max_commits=max_commits)
    initial_tree = {p for p in head_files if p not in added_at_pos}
    if issue_records is not None:
        eval_intents = {rec["commit_sha"]: rec["causal_text"] for rec in issue_records}
    else:
        eligible = [c for i, c in enumerate(commits) if i >= 20 and 1 <= len(c.files) <= 20 and len(c.subject) >= 6]
        eval_intents = {c.sha: c.subject for c in eligible[-eval_per_repo:]}
    return commits, initial_tree, eval_intents


def dump_heldout_eval_texts(
    repo: str,
    language: str,
    git_dir: Path,
    max_commits: int,
    *,
    issue_records: list[dict] | None = None,
    eval_per_repo: int = 100,
) -> tuple[list[dict], dict[str, dict]]:
    """Collect exact query texts and unique Top-40 candidate file texts for offline neural encoding."""
    commits, initial_tree, eval_intents = _prepare_target_eval_specs(
        repo, language, git_dir, max_commits, issue_records=issue_records, eval_per_repo=eval_per_repo,
    )
    eng = FastCausalRepoEngine(initial_tree)
    file_peers: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    file_subjects: dict[str, list[str]] = defaultdict(list)

    queries_out: list[dict] = []
    files_out: dict[str, dict] = {}
    for c in commits:
        intent = eval_intents.get(c.sha)
        if intent is not None:
            q_key = f"{repo}::{c.sha}"
            queries_out.append({"key": q_key, "repo": repo, "language": language, "intent_text": intent})
            cands, _ = eng.build_candidates(intent, c.position, limit=POOL_LIMIT)
            for item in cands:
                p = item["path"]
                f_key = f"{repo}::{p}"
                if f_key not in files_out:
                    peers = [pp for pp, _ in sorted(file_peers[p].items(), key=lambda kv: -kv[1])[:8]]
                    hints = file_subjects[p][-6:]
                    files_out[f_key] = {
                        "key": f_key,
                        "repo": repo,
                        "language": language,
                        "path": p,
                        "peers": peers,
                        "hints": hints,
                        "file_text": format_file_context_text(p, peers, hints),
                    }
        eng.advance(c)
        if 1 <= len(c.files) <= 20:
            for f in c.files:
                if c.subject:
                    file_subjects[f].append(c.subject)
                for other in c.files:
                    if other != f:
                        file_peers[f][other] += 1.0
    return queries_out, files_out


def evaluate_bridges_on_heldout(
    repo: str,
    language: str,
    git_dir: Path,
    max_commits: int,
    py_ranker: HybridImpactRanker,
    bridges: dict[str, SpaceBridge],
    *,
    issue_records: list[dict] | None = None,
    eval_per_repo: int = 100,
    eval_store: EvalEmbeddingStore | None = None,
    dim: int = 384,
    blend_alpha: float = 0.30,
) -> dict:
    """Strictly causal held-out evaluation of Step 2.5 baseline vs. all 5 space-bridge arms."""
    commits, initial_tree, eval_intents = _prepare_target_eval_specs(
        repo, language, git_dir, max_commits, issue_records=issue_records, eval_per_repo=eval_per_repo,
    )
    eng = FastCausalRepoEngine(initial_tree)
    file_peers: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    file_subjects: dict[str, list[str]] = defaultdict(list)

    arms = ("baseline_step25", *bridges.keys())
    agg_all = {a: {"hit1": 0, "hit5": 0, "hit10": 0, "rec5": 0.0, "mrr": 0.0} for a in arms}
    agg_miss_only = {a: {"rescued_top5": 0, "mrr": 0.0} for a in bridges}
    latencies_ms = {a: [] for a in bridges}
    baseline_misses = 0
    eval_done = 0

    for c in commits:
        intent = eval_intents.get(c.sha)
        if intent is not None:
            truth = set(c.files)
            cands, x_feat = eng.build_candidates(intent, c.position, limit=POOL_LIMIT)
            if cands:
                base_probs = py_ranker.predict_probabilities(x_feat)
                base_ranked = [cands[i]["path"] for i in np.argsort(-base_probs, kind="stable")]

                if eval_store is not None:
                    q_vec = eval_store.query_map.get(f"{repo}::{c.sha}", np.zeros(eval_store.dim_x, dtype=np.float64))
                    cand_vecs = np.stack([
                        eval_store.file_map.get(f"{repo}::{item['path']}", np.zeros(eval_store.dim_y, dtype=np.float64))
                        for item in cands
                    ])
                else:
                    q_vec = encode_intent_hashed(intent, dim=dim)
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
                q_vec = np.zeros((eval_store.dim_x if eval_store else dim,), dtype=float)
                cand_vecs = np.zeros((0, eval_store.dim_y if eval_store else dim), dtype=float)

            h1, h5, h10, rec5, mrr = score_ranking(base_ranked, truth)
            agg_all["baseline_step25"]["hit1"] += int(h1)
            agg_all["baseline_step25"]["hit5"] += int(h5)
            agg_all["baseline_step25"]["hit10"] += int(h10)
            agg_all["baseline_step25"]["rec5"] += rec5
            agg_all["baseline_step25"]["mrr"] += mrr
            was_base_miss = not h5
            if was_base_miss:
                baseline_misses += 1

            bp_max = float(base_probs.max()) if len(base_probs) else 1.0
            bp_norm = base_probs / max(bp_max, 1e-8)

            for bname, bridge in bridges.items():
                t0 = time.perf_counter()
                if len(cands):
                    sims = bridge.similarity(q_vec, cand_vecs)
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
        "language": language,
        "evaluated_cases": eval_done,
        "baseline_misses": baseline_misses,
        "blend_alpha": blend_alpha,
        "arms": out_arms,
    }


def _resolve_targets(args: argparse.Namespace) -> list[tuple[str, str, Path, int, list[dict] | None]]:
    if args.polyglot:
        wanted_langs = {x.strip().lower() for x in args.languages.split(",") if x.strip()} if args.languages else None
        out = []
        poly_dir = args.workdir / "_polyglot_clones"
        for repo, lang, url, depth in POLYGLOT_12_REPOS:
            if wanted_langs and lang.lower() not in wanted_langs:
                continue
            git_dir = ensure_bare_clone(url, poly_dir / _safe_dirname(repo), depth=depth)
            out.append((repo, lang, git_dir, depth, None))
        return out

    records_by_repo: dict[str, list[dict]] = {}
    for line in args.issues.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            records_by_repo.setdefault(rec["repo"], []).append(rec)
    lang_map = {"openjdk/jdk": "Java / C++", "microsoft/vscode": "TypeScript"}
    out = []
    for repo, recs in records_by_repo.items():
        if repo in REPO_DIR_MAP:
            dir_name, max_c = REPO_DIR_MAP[repo]
            out.append((repo, lang_map.get(repo, "Unknown"), args.workdir / dir_name, max_c, recs))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3-4 (Gate 2): CCA / Procrustes Space Bridge Probe.")
    parser.add_argument("--polyglot", action="store_true", help="Evaluate across the 12-language polyglot suite.")
    parser.add_argument("--languages", type=str, default="", help="Optional comma-separated subset of languages (e.g. Rust,C++,Go).")
    parser.add_argument("--eval-per-repo", type=int, default=100, help="Causal commits per repo in --polyglot mode (default: 100).")
    parser.add_argument("--issues", type=Path, default=Path(".benchmark_cache/monorepo_issues.jsonl"))
    parser.add_argument("--workdir", type=Path, default=Path(".benchmark_cache/monorepo_clones"))
    parser.add_argument("--ranker-cache", type=Path, default=Path(".benchmark_cache/py_ranker_weights.json"))
    parser.add_argument("--max-anchors", type=int, default=4000)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--shared-dim", type=int, default=128)
    parser.add_argument("--blend-alpha", type=float, default=0.30)
    parser.add_argument("--dump-texts", type=Path, default=None, help="Export train/eval JSONL texts for offline GPU/Ollama encoding and exit.")
    parser.add_argument("--teacher-npz", type=Path, default=None, help="Precomputed train anchor .npz (keys: X, Y).")
    parser.add_argument("--eval-npz", type=Path, default=None, help="Precomputed held-out eval .npz (keys: query_keys, query_vecs, file_keys, file_vecs).")
    parser.add_argument("--export-npz", type=Path, default=Path(".benchmark_cache/space_bridge_cca.npz"))
    parser.add_argument("--output", type=Path, default=Path(".benchmark_cache/gate2_results.json"))
    args = parser.parse_args(argv)

    targets = _resolve_targets(args)
    if not targets:
        raise SystemExit("No target repositories selected.")

    # Mode 1: Dump exact texts for external GPU / HuggingFace / Ollama embedding extraction
    if args.dump_texts is not None:
        args.dump_texts.mkdir(parents=True, exist_ok=True)
        print(f"=== Dumping strictly leak-free train & held-out texts -> {args.dump_texts} ===")
        _, _, train_rows = collect_training_anchors(args.workdir, max_anchors=args.max_anchors, return_texts=True)
        train_path = args.dump_texts / "train_anchors.jsonl"
        with train_path.open("w", encoding="utf-8") as fp:
            for r in train_rows:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")

        all_queries: list[dict] = []
        all_files: dict[str, dict] = {}
        for repo, lang, git_dir, max_c, recs in targets:
            qs, fs = dump_heldout_eval_texts(
                repo, lang, git_dir, max_c, issue_records=recs, eval_per_repo=args.eval_per_repo,
            )
            all_queries.extend(qs)
            all_files.update(fs)
            print(f"  Held-out {repo:28s} ({lang:10s}): {len(qs):3d} queries, {len(fs):4d} unique candidate files")

        q_path = args.dump_texts / "eval_queries.jsonl"
        with q_path.open("w", encoding="utf-8") as fp:
            for q in all_queries:
                fp.write(json.dumps(q, ensure_ascii=False) + "\n")
        f_path = args.dump_texts / "eval_files.jsonl"
        with f_path.open("w", encoding="utf-8") as fp:
            for f in all_files.values():
                fp.write(json.dumps(f, ensure_ascii=False) + "\n")

        print(f"\nDumped {len(train_rows)} train pairs, {len(all_queries)} eval queries, {len(all_files)} unique eval files.")
        return 0

    # Mode 2: Fit bridges & evaluate Gate 2 (either hashed or external .npz embeddings!)
    eval_store: EvalEmbeddingStore | None = None
    if args.teacher_npz is not None:
        if args.eval_npz is None:
            raise SystemExit("When passing --teacher-npz, also pass matching --eval-npz so Stage 4 uses the same vector space.")
        with np.load(args.teacher_npz, allow_pickle=False) as data:
            x_train, y_train = data["X"].astype(np.float64), data["Y"].astype(np.float64)
        eval_store = EvalEmbeddingStore.load_npz(args.eval_npz)
        if eval_store.dim_x != x_train.shape[1] or eval_store.dim_y != y_train.shape[1]:
            raise SystemExit(
                f"Dimension mismatch: teacher_npz has ({x_train.shape[1]}, {y_train.shape[1]}) "
                f"but eval_npz has ({eval_store.dim_x}, {eval_store.dim_y})."
            )
        print(f"=== Loaded External Embeddings: train X={x_train.shape}, Y={y_train.shape}; eval queries={len(eval_store.query_map)}, files={len(eval_store.file_map)} ===")
    else:
        print("=== Stage 3.1: Building Strictly Training-Only Anchor Pairs (6 Python repos) ===")
        x_train, y_train, _ = collect_training_anchors(args.workdir, max_anchors=args.max_anchors, dim=args.dim)
        print(f"  Built anchor matrices: X={x_train.shape}, Y={y_train.shape}")

    print("\n=== Stage 3.2: Fitting Space Bridges + 3 Mandatory Controls (Pure NumPy) ===")
    pca_x = fit_pca(x_train, dim=min(256, x_train.shape[1]))
    pca_y = fit_pca(y_train, dim=min(256, y_train.shape[1]))
    print(f"  PCA(X, {pca_x.components.shape[1]}): explained={pca_x.explained_ratio:.3f}, effective_rank={pca_x.eff_rank:.1f}")
    print(f"  PCA(Y, {pca_y.components.shape[1]}): explained={pca_y.explained_ratio:.3f}, effective_rank={pca_y.eff_rank:.1f}")

    shared_d = min(args.shared_dim, x_train.shape[1], y_train.shape[1])
    bridges: dict[str, SpaceBridge] = {
        "raw_unaligned": fit_raw_identity(x_train, y_train),
        "random_orthogonal": fit_random_orthogonal(x_train, y_train, dim=shared_d, seed=42),
        "procrustes_platos_key": fit_orthogonal_procrustes(x_train, y_train, dim=shared_d),
        "ridge_projection": fit_ridge_projection(x_train, y_train, dim=shared_d, penalty=2.0),
        "regularized_cca": fit_regularized_cca(x_train, y_train, dim=shared_d, reg_x=0.35, reg_y=0.35),
    }
    cca = bridges["regularized_cca"]
    print(f"  Top-8 CCA canonical correlations: {cca.canonical_corrs[:8]}")

    x_p = pca_x.transform(x_train)
    y_p = pca_y.transform(y_train)
    cca_basis_in_yp = pca_y.components.T @ cca.wy
    y_pairs = x_p if x_p.shape == y_p.shape else None
    residual_diag = orthogonal_residual_check(y_p, cca_basis_in_yp, y_pairs=y_pairs)
    print("  Orthogonal residual check:", json.dumps(residual_diag))

    npz_bytes = cca.save_npz(args.export_npz)
    print(f"  Exported frozen CCA bridge -> {args.export_npz} ({npz_bytes / 1024:.1f} KB)")

    print(f"\n=== Stage 4 (Gate 2): Strictly Held-Out Evaluation ({len(targets)} unseen repos) ===")
    py_ranker = load_or_train_python_ranker(args.workdir, args.ranker_cache)
    repo_reports = []
    for repo, lang, git_dir, max_c, recs in targets:
        rep = evaluate_bridges_on_heldout(
            repo, lang, git_dir, max_c, py_ranker, bridges,
            issue_records=recs, eval_per_repo=args.eval_per_repo,
            eval_store=eval_store, dim=args.dim, blend_alpha=args.blend_alpha,
        )
        repo_reports.append(rep)
        b_h5 = rep["arms"]["baseline_step25"]["hit5_pct"]
        cca_h5 = rep["arms"]["regularized_cca"]["hit5_pct"]
        raw_h5 = rep["arms"]["raw_unaligned"]["hit5_pct"]
        proc_h5 = rep["arms"]["procrustes_platos_key"]["hit5_pct"]
        rand_h5 = rep["arms"]["random_orthogonal"]["hit5_pct"]
        print(
            f"  {lang:11s} | {repo:27s} (n={rep['evaluated_cases']:3d}) | "
            f"Base={b_h5:5.1f}% | Raw={raw_h5:5.1f}% | Rand={rand_h5:5.1f}% | "
            f"Proc={proc_h5:5.1f}% | CCA={cca_h5:5.1f}% ({cca_h5 - b_h5:+5.1f} pp) | "
            f"MRR={rep['arms']['regularized_cca']['mrr']:.3f}"
        )

    all_arms = ("baseline_step25", *bridges.keys())
    macro = {
        a: {
            "hit1_pct": round(statistics.mean(r["arms"][a]["hit1_pct"] for r in repo_reports), 2),
            "hit5_pct": round(statistics.mean(r["arms"][a]["hit5_pct"] for r in repo_reports), 2),
            "hit10_pct": round(statistics.mean(r["arms"][a]["hit10_pct"] for r in repo_reports), 2),
            "mrr": round(statistics.mean(r["arms"][a]["mrr"] for r in repo_reports), 4),
        }
        for a in all_arms
    }
    total_eval = sum(r["evaluated_cases"] for r in repo_reports)
    print(f"\n=== Macro Average Across {len(repo_reports)} Unseen Repos / Languages ({total_eval} strictly causal commits) ===")
    base_macro = macro["baseline_step25"]["hit5_pct"]
    for a, s in macro.items():
        print(
            f"  {a:24s} | Hit@1={s['hit1_pct']:5.1f}% | Hit@5={s['hit5_pct']:5.1f}% "
            f"({s['hit5_pct'] - base_macro:+5.2f} pp) | Hit@10={s['hit10_pct']:5.1f}% | MRR={s['mrr']:.4f}"
        )

    best_method = max(bridges.keys(), key=lambda m: macro[m]["hit5_pct"])
    wins = sum(1 for r in repo_reports if r["arms"][best_method]["hit5_pct"] >= r["arms"]["baseline_step25"]["hit5_pct"])
    gate2_pass = macro[best_method]["hit5_pct"] > base_macro and wins >= max(1, int(0.7 * len(repo_reports)))

    summary = {
        "mode": "polyglot_12" if args.polyglot else "monorepo_issues",
        "embedding_source": str(args.teacher_npz) if args.teacher_npz else f"hashed_{args.dim}d",
        "total_eval_cases": total_eval,
        "anchor_pairs": int(x_train.shape[0]),
        "pca_x_eff_rank": round(pca_x.eff_rank, 2),
        "pca_y_eff_rank": round(pca_y.eff_rank, 2),
        "cca_top_corrs": list(cca.canonical_corrs[:8]),
        "orthogonal_residual_check": residual_diag,
        "exported_npz_kb": round(npz_bytes / 1024.0, 1),
        "best_bridge_method": best_method,
        "repos_beating_or_tying_baseline": f"{wins}/{len(repo_reports)}",
        "gate2_passed": gate2_pass,
        "macro_average": macro,
        "repos": repo_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nGate 2 Decision: best={best_method}, wins={wins}/{len(repo_reports)}, gate2_passed={gate2_pass}")
    print(f"Saved Gate 2 report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
