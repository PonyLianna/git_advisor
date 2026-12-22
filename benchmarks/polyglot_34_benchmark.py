"""34-Language Mega-Polyglot Causal Transfer & Space-Bridge Benchmark for git_advisor.

Evaluates the frozen Python-only `HybridImpactRanker` (trained strictly on 6 small Python repos:
pytest, flask, httpx, click, packaging, fastapi-template — zero overlap with any target),
the frozen pure-NumPy `Regularized CCA` bridge, online in-repo adaptation, and online conformal
`LogCQRHurdle + ACI` calibration across 34 distinct programming languages spanning 5 categories:
  1. Mainstream Web, Backend & General-Purpose (5): Python, TypeScript, JavaScript, PHP, Ruby
  2. Systems, Compilers & Low-Level (8): C, C++, Rust, Go, Zig, Nim, Crystal, V
  3. Enterprise JVM, .NET & Mobile (6): Java, C#, Kotlin, Swift, Dart, Scala
  4. Functional, Concurrent & Formal Verification (6): Elixir, Erlang, Haskell, OCaml, Clojure, Lean
  5. Scientific, Scripting, Infrastructure & Specialized (9): Julia, R, Fortran, Lua, Nix, Shell,
     Solidity, CoffeeScript, WebAssembly/AssemblyScript

Design guarantees:
  - Strictly causal at every commit t (commits < t, files existing before t via `--no-renames`).
  - Disk-safe streaming: clones one `--bare --filter=blob:none` repo at a time, evaluates,
    checkpoints to JSONL immediately, and deletes the temporary clone before moving on.
  - Resumable: re-running skips already-checkpointed languages automatically.

Usage:
    python benchmarks/polyglot_34_benchmark.py --eval-per-repo 50 \
        --output .benchmark_cache/polyglot_34_results.jsonl \
        --summary-out .benchmark_cache/polyglot_34_summary.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.cross_repo_transfer import (
    POOL_LIMIT,
    FastCausalRepoEngine,
    load_commits_from_bare_git,
    score_ranking,
)
from benchmarks.eval_monorepo_issues import load_or_train_python_ranker
from git_advisor.application.calibration import LogCQRHurdle, fit_log_cqr_hurdle
from git_advisor.application.impact_ranker import HybridImpactRanker
from benchmarks.space_bridge import SpaceBridge, encode_file_structural, encode_intent_hashed


# (category, language, repo_slug, git_url, clone_depth)
POLYGLOT_34_CATALOG: tuple[tuple[str, str, str, str, int], ...] = (
    # 1. Mainstream Web, Backend & General-Purpose
    ("Web/Backend", "Python", "python/cpython", "https://github.com/python/cpython.git", 250),
    ("Web/Backend", "TypeScript", "microsoft/vscode", "https://github.com/microsoft/vscode.git", 250),
    ("Web/Backend", "JavaScript", "facebook/react", "https://github.com/facebook/react.git", 250),
    ("Web/Backend", "PHP", "symfony/symfony", "https://github.com/symfony/symfony.git", 250),
    ("Web/Backend", "Ruby", "rails/rails", "https://github.com/rails/rails.git", 250),
    # 2. Systems, Compilers & Low-Level
    ("Systems/Compilers", "C", "torvalds/linux", "https://github.com/torvalds/linux.git", 250),
    ("Systems/Compilers", "C++", "ggml-org/llama.cpp", "https://github.com/ggml-org/llama.cpp.git", 250),
    ("Systems/Compilers", "Rust", "rust-lang/rust", "https://github.com/rust-lang/rust.git", 250),
    ("Systems/Compilers", "Go", "golang/go", "https://github.com/golang/go.git", 250),
    ("Systems/Compilers", "Zig", "oven-sh/bun", "https://github.com/oven-sh/bun.git", 250),
    ("Systems/Compilers", "Nim", "nim-lang/Nim", "https://github.com/nim-lang/Nim.git", 250),
    ("Systems/Compilers", "Crystal", "crystal-lang/crystal", "https://github.com/crystal-lang/crystal.git", 250),
    ("Systems/Compilers", "V", "vlang/v", "https://github.com/vlang/v.git", 250),
    # 3. Enterprise JVM, .NET & Mobile
    ("Enterprise/Mobile", "Java", "openjdk/jdk", "https://github.com/openjdk/jdk.git", 250),
    ("Enterprise/Mobile", "C#", "dotnet/runtime", "https://github.com/dotnet/runtime.git", 250),
    ("Enterprise/Mobile", "Kotlin", "JetBrains/kotlin", "https://github.com/JetBrains/kotlin.git", 250),
    ("Enterprise/Mobile", "Swift", "signalapp/Signal-iOS", "https://github.com/signalapp/Signal-iOS.git", 250),
    ("Enterprise/Mobile", "Dart", "flutter/flutter", "https://github.com/flutter/flutter.git", 250),
    ("Enterprise/Mobile", "Scala", "apache/spark", "https://github.com/apache/spark.git", 250),
    # 4. Functional, Concurrent & Formal Verification
    ("Functional/Formal", "Elixir", "elixir-lang/elixir", "https://github.com/elixir-lang/elixir.git", 250),
    ("Functional/Formal", "Erlang", "erlang/otp", "https://github.com/erlang/otp.git", 250),
    ("Functional/Formal", "Haskell", "jgm/pandoc", "https://github.com/jgm/pandoc.git", 250),
    ("Functional/Formal", "OCaml", "ocaml/ocaml", "https://github.com/ocaml/ocaml.git", 250),
    ("Functional/Formal", "Clojure", "metabase/metabase", "https://github.com/metabase/metabase.git", 250),
    ("Functional/Formal", "Lean", "leanprover/lean4", "https://github.com/leanprover/lean4.git", 250),
    # 5. Scientific, Scripting, Infrastructure & Specialized
    ("Scientific/Infra", "Julia", "JuliaLang/julia", "https://github.com/JuliaLang/julia.git", 250),
    ("Scientific/Infra", "R", "tidyverse/ggplot2", "https://github.com/tidyverse/ggplot2.git", 250),
    ("Scientific/Infra", "Fortran", "cp2k/cp2k", "https://github.com/cp2k/cp2k.git", 250),
    ("Scientific/Infra", "Lua", "Kong/kong", "https://github.com/Kong/kong.git", 250),
    ("Scientific/Infra", "Nix", "nix-community/home-manager", "https://github.com/nix-community/home-manager.git", 250),  # NixOS/nixpkgs >140k trees timed out at 180s
    ("Scientific/Infra", "Shell", "ohmyzsh/ohmyzsh", "https://github.com/ohmyzsh/ohmyzsh.git", 250),
    ("Scientific/Infra", "Solidity", "OpenZeppelin/openzeppelin-contracts", "https://github.com/OpenZeppelin/openzeppelin-contracts.git", 250),
    ("Scientific/Infra", "CoffeeScript", "jashkenas/coffeescript", "https://github.com/jashkenas/coffeescript.git", 250),
    ("Scientific/Infra", "AssemblyScript", "AssemblyScript/assemblyscript", "https://github.com/AssemblyScript/assemblyscript.git", 250),
)

METHODS = ("bm25_only", "history_knn", "cochange_only", "zero_shot_py", "zero_shot_py_cca", "online_in_repo")


def _rmtree_force(path: Path) -> None:
    def _onerror(func, p, _exc):
        try:
            Path(p).chmod(0o700)
            func(p)
        except OSError:
            pass

    if path.exists():
        shutil.rmtree(path, onerror=_onerror)


def clone_shallow_bare(url: str, dest: Path, depth: int, timeout_s: int = 180) -> None:
    subprocess.run(
        [
            "git", "clone", "--bare", "--filter=blob:none", "--single-branch",
            f"--depth={depth}", url, str(dest),
        ],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_s,
    )


def evaluate_language_repo(
    category: str,
    language: str,
    repo: str,
    git_dir: Path,
    max_commits: int,
    eval_per_repo: int,
    py_ranker: HybridImpactRanker,
    cca_bridge: SpaceBridge | None,
    *,
    blend_alpha: float = 0.25,
) -> dict:
    t0 = time.perf_counter()
    commits, head_files, added_at_pos = load_commits_from_bare_git(git_dir, max_commits=max_commits)
    initial_tree = {p for p in head_files if p not in added_at_pos}

    eligible = [i for i, c in enumerate(commits) if i >= 20 and 1 <= len(c.files) <= 20 and len(c.subject) >= 6]
    eval_set = set(eligible[-eval_per_repo:])
    if not eval_set:
        raise RuntimeError(f"No eligible commits in {repo} (loaded {len(commits)} commits)")

    eng = FastCausalRepoEngine(initial_tree)
    online_ranker = HybridImpactRanker.default()
    in_repo_examples: list[tuple[np.ndarray, np.ndarray]] = []
    file_peers: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    file_subjects: dict[str, list[str]] = defaultdict(list)

    agg = {m: {"hit1": 0, "hit5": 0, "hit10": 0, "rec5": 0.0, "mrr": 0.0} for m in METHODS}
    latencies_ms: list[float] = []
    cqr_covered = 0
    cqr_checked = 0
    cqr_hurdle: LogCQRHurdle | None = None
    first_eval = min(eval_set)
    eval_done = 0
    dim = cca_bridge.wx.shape[0] if cca_bridge is not None else 384

    for idx, c in enumerate(commits):
        if idx in eval_set:
            tc0 = time.perf_counter()
            cands, x = eng.build_candidates(c.subject, c.position, limit=POOL_LIMIT)
            truth = set(c.files)
            if cands:
                r_bm25 = [item["path"] for item in sorted(cands, key=lambda d: (-d["bm25_norm"], d["path"]))]
                r_hist = [item["path"] for item in sorted(cands, key=lambda d: (-d["history_score"], -d["bm25_norm"], d["path"]))]
                r_co = [item["path"] for item in sorted(cands, key=lambda d: (-d["cochange_score"], -d["bm25_norm"], d["path"]))]
                p_zs = py_ranker.predict_probabilities(x)
                r_zs = [cands[i]["path"] for i in np.argsort(-p_zs, kind="stable")]
                p_on = online_ranker.predict_probabilities(x)
                r_on = [cands[i]["path"] for i in np.argsort(-p_on, kind="stable")]

                if cca_bridge is not None:
                    q_vec = encode_intent_hashed(c.subject, dim=dim)
                    cand_vecs = np.stack([
                        encode_file_structural(
                            item["path"],
                            peer_paths=[p for p, _ in sorted(file_peers[item["path"]].items(), key=lambda kv: -kv[1])[:8]],
                            subject_hints=file_subjects[item["path"]][-6:],
                            dim=dim,
                        )
                        for item in cands
                    ])
                    sims = cca_bridge.similarity(q_vec, cand_vecs)
                    sim01 = 0.5 * (sims + 1.0)
                    bp_norm = p_zs / max(float(p_zs.max()), 1e-8)
                    blended = (1.0 - blend_alpha) * bp_norm + blend_alpha * sim01
                    r_cca = [cands[i]["path"] for i in np.argsort(-blended, kind="stable")]
                else:
                    r_cca = r_zs
            else:
                r_bm25 = r_hist = r_co = r_zs = r_cca = r_on = []

            for m_name, ranked in (
                ("bm25_only", r_bm25),
                ("history_knn", r_hist),
                ("cochange_only", r_co),
                ("zero_shot_py", r_zs),
                ("zero_shot_py_cca", r_cca),
                ("online_in_repo", r_on),
            ):
                h1, h5, h10, rec5, mrr = score_ranking(ranked, truth)
                agg[m_name]["hit1"] += int(h1)
                agg[m_name]["hit5"] += int(h5)
                agg[m_name]["hit10"] += int(h10)
                agg[m_name]["rec5"] += rec5
                agg[m_name]["mrr"] += mrr

            if cqr_hurdle is not None:
                upd = cqr_hurdle.update_online(c.subject, float(len(c.files)))
                cqr_checked += 1
                if upd["covered"]:
                    cqr_covered += 1

            latencies_ms.append((time.perf_counter() - tc0) * 1000.0)
            eval_done += 1

            if cands:
                y = np.array([1.0 if item["path"] in truth else 0.0 for item in cands], dtype=float)
                if y.sum() > 0:
                    in_repo_examples.append((x, y))
            if eval_done % 25 == 0:
                if len(in_repo_examples) >= 15:
                    online_ranker = HybridImpactRanker.fit(in_repo_examples)
                if len(eng.subjects) >= 25:
                    cqr_hurdle = fit_log_cqr_hurdle(eng.subjects, np.array(eng.change_counts, dtype=float))
        else:
            if idx >= 15 and 1 <= len(c.files) <= 15 and c.subject:
                cands_w, x_w = eng.build_candidates(c.subject, c.position, limit=POOL_LIMIT)
                if cands_w:
                    truth_w = set(c.files)
                    y_w = np.array([1.0 if item["path"] in truth_w else 0.0 for item in cands_w], dtype=float)
                    if y_w.sum() > 0:
                        in_repo_examples.append((x_w, y_w))
            if idx == first_eval - 1:
                if len(in_repo_examples) >= 15:
                    online_ranker = HybridImpactRanker.fit(in_repo_examples)
                if len(eng.subjects) >= 25:
                    cqr_hurdle = fit_log_cqr_hurdle(eng.subjects, np.array(eng.change_counts, dtype=float))

        eng.advance(c)
        if 1 <= len(c.files) <= 20:
            for f in c.files:
                if c.subject:
                    file_subjects[f].append(c.subject)
                for other in c.files:
                    if other != f:
                        file_peers[f][other] += 1.0

    elapsed = round(time.perf_counter() - t0, 1)
    n = max(1, eval_done)
    methods_out = {
        m: {
            "hit1_pct": round(100.0 * agg[m]["hit1"] / n, 1),
            "hit5_pct": round(100.0 * agg[m]["hit5"] / n, 1),
            "hit10_pct": round(100.0 * agg[m]["hit10"] / n, 1),
            "recall5_pct": round(100.0 * agg[m]["rec5"] / n, 1),
            "mrr": round(agg[m]["mrr"] / n, 4),
        }
        for m in METHODS
    }
    p50_ms = round(statistics.median(latencies_ms), 1) if latencies_ms else 0.0
    cqr_cov = round(100.0 * cqr_covered / cqr_checked, 1) if cqr_checked else None

    return {
        "category": category,
        "language": language,
        "repo": repo,
        "status": "ok",
        "tracked_files_head": len(head_files),
        "commits_loaded": len(commits),
        "evaluated_examples": eval_done,
        "elapsed_seconds": elapsed,
        "p50_ms": p50_ms,
        "cqr90_coverage_pct": cqr_cov,
        "methods": methods_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="34-Language Mega-Polyglot Causal Benchmark for git_advisor.")
    parser.add_argument("--eval-per-repo", type=int, default=50, help="Causal commits per language (default: 50).")
    parser.add_argument("--languages", type=str, default="", help="Optional comma-separated language filter.")
    parser.add_argument("--workdir", type=Path, default=Path(".benchmark_cache/monorepo_clones"))
    parser.add_argument("--ranker-cache", type=Path, default=Path(".benchmark_cache/py_ranker_weights.json"))
    parser.add_argument("--bridge-npz", type=Path, default=Path(".benchmark_cache/space_bridge_cca.npz"))
    parser.add_argument("--output", type=Path, default=Path(".benchmark_cache/polyglot_34_results.jsonl"))
    parser.add_argument("--summary-out", type=Path, default=Path(".benchmark_cache/polyglot_34_summary.json"))
    parser.add_argument("--clone-timeout", type=int, default=300, help="Per-repo shallow clone timeout in seconds (default: 300).")
    args = parser.parse_args(argv)

    py_ranker = load_or_train_python_ranker(args.workdir, args.ranker_cache)
    cca_bridge = SpaceBridge.load_npz(args.bridge_npz) if args.bridge_npz.exists() else None
    print(f"Loaded Python-only ranker (queries={py_ranker.training_queries}) & CCA bridge ({cca_bridge.method if cca_bridge else 'none'})")

    wanted = {x.strip().lower() for x in args.languages.split(",") if x.strip()} if args.languages else None
    catalog = [row for row in POLYGLOT_34_CATALOG if not wanted or row[1].lower() in wanted]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict] = {}
    if args.output.exists():
        for ln in args.output.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("status") == "ok":
                    completed[rec["language"]] = rec
    print(f"Resuming with {len(completed)}/{len(catalog)} languages already checkpointed.\n")

    # Reuse already-cached monorepo clones if present (vscode / jdk), otherwise clone to temp & delete right away!
    cached_clones = {
        "openjdk/jdk": args.workdir / "openjdk__jdk.git",
        "microsoft/vscode": args.workdir / "microsoft__vscode.git",
    }

    with args.output.open("a", encoding="utf-8") as fp:
        for idx, (cat, lang, repo, url, depth) in enumerate(catalog, 1):
            if lang in completed:
                r = completed[lang]
                print(f"[{idx:2d}/{len(catalog)}] {lang:15s} ({repo:34s}) [CACHED] | ZS={r['methods']['zero_shot_py']['hit5_pct']:5.1f}% | CCA={r['methods']['zero_shot_py_cca']['hit5_pct']:5.1f}%")
                continue

            existing_git = cached_clones.get(repo)
            temp_dir: Path | None = None
            try:
                if existing_git is not None and (existing_git / "HEAD").exists():
                    git_dir = existing_git
                else:
                    temp_dir = Path(tempfile.mkdtemp(prefix=f"ga34_{lang.lower()}_"))
                    git_dir = temp_dir / "repo.git"
                    clone_shallow_bare(url, git_dir, depth=max(depth, args.eval_per_repo + 150),
                                       timeout_s=args.clone_timeout)

                res = evaluate_language_repo(
                    cat, lang, repo, git_dir, max(depth, args.eval_per_repo + 150),
                    args.eval_per_repo, py_ranker, cca_bridge,
                )
                completed[lang] = res
                fp.write(json.dumps(res) + "\n")
                fp.flush()
                bm = res["methods"]["bm25_only"]["hit5_pct"]
                zs = res["methods"]["zero_shot_py"]["hit5_pct"]
                cca = res["methods"]["zero_shot_py_cca"]["hit5_pct"]
                on = res["methods"]["online_in_repo"]["hit5_pct"]
                print(
                    f"[{idx:2d}/{len(catalog)}] {lang:15s} | {repo:34s} | files={res['tracked_files_head']:6d} | "
                    f"n={res['evaluated_examples']:2d} | BM25={bm:5.1f}% | ZS={zs:5.1f}% ({zs - bm:+5.1f}) | "
                    f"CCA={cca:5.1f}% | Onl={on:5.1f}% | CQR={res['cqr90_coverage_pct']}% | {res['p50_ms']:4.1f}ms"
                )
            except Exception as exc:
                print(f"[{idx:2d}/{len(catalog)}] {lang:15s} | {repo:34s} | ERROR: {exc}")
            finally:
                if temp_dir is not None:
                    _rmtree_force(temp_dir)

    rows = [completed[row[1]] for row in catalog if row[1] in completed]
    total_ex = sum(r["evaluated_examples"] for r in rows)
    macro = {
        m: {
            metric: round(statistics.mean(r["methods"][m][metric] for r in rows), 2)
            for metric in ("hit1_pct", "hit5_pct", "hit10_pct", "recall5_pct", "mrr")
        }
        for m in METHODS
    }
    by_cat: dict[str, dict] = {}
    for cat in dict.fromkeys(r["category"] for r in rows):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {
            "languages": len(sub),
            "examples": sum(r["evaluated_examples"] for r in sub),
            "bm25_hit5": round(statistics.mean(r["methods"]["bm25_only"]["hit5_pct"] for r in sub), 1),
            "zero_shot_py_hit5": round(statistics.mean(r["methods"]["zero_shot_py"]["hit5_pct"] for r in sub), 1),
            "zero_shot_cca_hit5": round(statistics.mean(r["methods"]["zero_shot_py_cca"]["hit5_pct"] for r in sub), 1),
            "online_hit5": round(statistics.mean(r["methods"]["online_in_repo"]["hit5_pct"] for r in sub), 1),
            "mean_cqr90": round(statistics.mean(r["cqr90_coverage_pct"] for r in sub if r["cqr90_coverage_pct"] is not None), 1),
        }

    zs_beats_bm25 = sum(1 for r in rows if r["methods"]["zero_shot_py"]["hit5_pct"] >= r["methods"]["bm25_only"]["hit5_pct"])
    cca_beats_bm25 = sum(1 for r in rows if r["methods"]["zero_shot_py_cca"]["hit5_pct"] >= r["methods"]["bm25_only"]["hit5_pct"])
    cqr_vals = [r["cqr90_coverage_pct"] for r in rows if r["cqr90_coverage_pct"] is not None]

    print(f"\n{'=' * 95}")
    print(f"=== 34-LANGUAGE MEGA-POLYGLOT MACRO SUMMARY ({len(rows)}/{len(catalog)} languages, {total_ex} strictly causal commits) ===")
    print(f"{'=' * 95}")
    for m in METHODS:
        s = macro[m]
        print(f"  {m:20s} | Hit@1={s['hit1_pct']:5.1f}% | Hit@5={s['hit5_pct']:5.1f}% | Hit@10={s['hit10_pct']:5.1f}% | Recall@5={s['recall5_pct']:5.1f}% | MRR={s['mrr']:.4f}")
    print(f"\n  ZeroShot-PY >= BM25: {zs_beats_bm25}/{len(rows)} languages | CCA >= BM25: {cca_beats_bm25}/{len(rows)} languages")
    if cqr_vals:
        print(f"  LogCQR + ACI 90% coverage across {len(cqr_vals)} languages: mean={statistics.mean(cqr_vals):.1f}%, min={min(cqr_vals):.1f}%, max={max(cqr_vals):.1f}%")
    print("\n=== By Category ===")
    for cat, stats in by_cat.items():
        print(f"  {cat:20s} ({stats['languages']:2d} langs, n={stats['examples']:4d}) | BM25={stats['bm25_hit5']:5.1f}% | ZS={stats['zero_shot_py_hit5']:5.1f}% | CCA={stats['zero_shot_cca_hit5']:5.1f}% | Online={stats['online_hit5']:5.1f}% | CQR={stats['mean_cqr90']}%")

    summary = {
        "languages_completed": len(rows),
        "languages_targeted": len(catalog),
        "total_examples": total_ex,
        "zs_beats_or_ties_bm25": f"{zs_beats_bm25}/{len(rows)}",
        "cca_beats_or_ties_bm25": f"{cca_beats_bm25}/{len(rows)}",
        "cqr90_mean_pct": round(statistics.mean(cqr_vals), 1) if cqr_vals else None,
        "macro_average": macro,
        "by_category": by_cat,
        "languages": rows,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full summary -> {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
