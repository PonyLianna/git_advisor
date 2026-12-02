"""Build a clean, self-contained, Kaggle-ready testing dataset bundle for git_advisor.

Packages strictly causal, repo-held-out multi-language software-change impact benchmarks
into CSV + JSONL + `dataset-metadata.json` + `README.md` (and optional `.zip` archive)
ready for `kaggle datasets create -p <out-dir>` or direct web upload to Kaggle.

Splits produced:
  1. `monorepo_causal_issues.{csv,jsonl}`         (n=343: openjdk/jdk JBS + microsoft/vscode GitHub Issues,
                                                   strictly created_at < commit_timestamp, PRs excluded)
  2. `monorepo_lexical_gap_challenge.{csv,jsonl}` (n=115: frozen hard misses for neural/CCA/JEPA evaluation)
  3. `polyglot12_train_anchors.{csv,jsonl}`       (n=4,000: Python-only training pairs, zero repo overlap)
  4. `polyglot12_eval_queries.{csv,jsonl}`        (n=1,200: 12 unseen languages with ground-truth touched_files)
  5. `polyglot12_eval_candidate_files.{csv,jsonl}`(n=7,791: causal candidate file contexts + co-change peers)
  6. `polyglot34_leaderboard.csv`                 (34 distinct programming languages / 1,700 commits reference)
  7. `gate3_subsystem_jepa_ablation.csv`          (Stage 5 SZZ risk & shock-stratification reference)
  8. `dataset-metadata.json` & `README.md`        (Official Kaggle metadata + dataset card)

Usage:
    python benchmarks/build_kaggle_dataset.py \
        --kaggle-user ponylianna \
        --out-dir .benchmark_cache/kaggle_dataset \
        --zip
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.cross_repo_transfer import _safe_dirname
from benchmarks.space_bridge_probe import POLYGLOT_12_REPOS


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat = {}
            for k in fieldnames:
                v = row.get(k)
                if isinstance(v, (list, dict)):
                    flat[k] = json.dumps(v, ensure_ascii=False)
                elif v is None:
                    flat[k] = ""
                else:
                    flat[k] = v
            writer.writerow(flat)


def _load_commit_truth_from_git(git_dir: Path, max_commits: int = 400) -> dict[str, dict]:
    """Read `{sha: {parent_sha, commit_timestamp, touched_files}}` without touching file blobs."""
    fmt = "%x1e%H%x1f%P%x1f%ct%x1d"
    raw = subprocess.run(
        [
            "git", "--git-dir", str(git_dir), "log", "--first-parent", "--reverse", "--no-renames",
            f"-n{max_commits}", f"--pretty=format:{fmt}", "--name-status", "HEAD",
        ],
        capture_output=True, text=True, errors="replace", check=True, timeout=120,
    ).stdout
    out: dict[str, dict] = {}
    for block in raw.split("\x1e"):
        if "\x1d" not in block:
            continue
        meta, files_part = block.split("\x1d", 1)
        parts = meta.split("\x1f")
        if len(parts) < 3:
            continue
        sha = parts[0].strip()
        parents = [p.strip() for p in parts[1].strip().split() if p.strip()]
        ts = int(parts[2].strip()) if parts[2].strip().isdigit() else 0
        touched = sorted({
            ln.strip().split("\t")[-1].strip()
            for ln in files_part.splitlines()
            if "\t" in ln and ln.strip().split("\t")[-1].strip()
        })
        out[sha] = {
            "parent_sha": parents[0] if parents else "",
            "commit_timestamp": ts,
            "touched_files": touched,
            "touched_file_count": len(touched),
        }
    return out


def build_dataset_card(counts: dict) -> str:
    return f"""# git_advisor Polyglot Software-Change Impact Benchmark

**Strictly causal, repository-held-out multi-language testing dataset for predicting which files will be modified given a natural-language software issue or change intent.**

Built from real open-source Git histories and issue trackers using the open-source [git_advisor](https://github.com/PonyLianna/git_advisor) benchmark suite.

---

## Anti-Leakage & Causality Guarantees

Every test instance in this dataset is constructed to prevent retrospective data leakage:
1. **Strict Repository-Level Holdouts:** All training anchor pairs (`polyglot12_train_anchors`) come exclusively from 6 Python repositories (`pytest`, `flask`, `httpx`, `click`, `packaging`, `fastapi-template`). None of the held-out target repositories ever appear in the training split.
2. **Strict Pre-Commit Timestamp Cutoff (`monorepo_causal_issues`):** Every ticket satisfies `issue_created_at < first_fix_commit_timestamp`.
3. **OpenJDK JBS Changelog Rollback:** For `openjdk/jdk` tickets whose descriptions or summaries were edited after the fix commit landed, the Jira changelog was rolled back to the exact pre-commit `fromString` text.
4. **Pull-Request Exclusion:** GitHub Pull Requests (`"pull_request" in item`) are strictly excluded from `microsoft/vscode` so PR diff summaries and review discussions never leak into pre-change intent `a_t`.

---

## Files Included

| File(s) | Rows | Description |
|---|---:|---|
| `monorepo_causal_issues.csv` / `.jsonl` | `{counts['monorepo_issues']}` | Strictly causal pre-commit bug reports (`openjdk/jdk` JBS + `microsoft/vscode` GitHub Issues) paired with `parent_sha` and ground-truth `touched_files` |
| `monorepo_lexical_gap_challenge.csv` / `.jsonl` | `{counts['lexical_gap']}` | Hard challenge subset of monorepo cases where zero-GPU lexical BM25 + ranker missed at Top-5 (`ranking_miss_in_pool` + zero-overlap `true_lexical_gap_miss`) |
| `polyglot12_train_anchors.csv` / `.jsonl` | `{counts['train_anchors']}` | Python-only `(intent_text, file_text)` training pairs for fitting cross-modal alignment (CCA / Procrustes) or neural rerankers without target leakage |
| `polyglot12_eval_queries.csv` / `.jsonl` | `{counts['eval_queries']}` | `12` unseen languages (`Python`, `Rust`, `C++`, `C`, `C#`, `Java`, `Kotlin`, `TypeScript`, `JavaScript`, `Go`, `Ruby`, `PHP` × `100` commits each) with `parent_sha` and ground-truth `touched_files` |
| `polyglot12_eval_candidate_files.csv` / `.jsonl` | `{counts['eval_files']}` | Causal candidate file contexts (file path, co-change peers, prior commit history hints) for scoring retrieval/reranking models over `polyglot12_eval_queries` |
| `polyglot34_leaderboard.csv` | `{counts['polyglot34']}` | Reference zero-GPU benchmark results across **34 distinct programming languages** (`1,700` commits, including `torvalds/linux`, `JetBrains/kotlin`, `oven-sh/bun`, `rust-lang/rust`, `leanprover/lean4`, `cp2k/cp2k`, etc.) |
| `gate3_subsystem_jepa_ablation.csv` | `{counts['gate3']}` | Stage 5 chronological SZZ revert/follow-up-fix risk ablation comparing non-JEPA baseline, repo-wide Global JEPA control, and Subsystem-Scoped JEPA shock |

---

## Quick Start (Python / Pandas)

```python
import json
import pandas as pd

# 1. Load strictly causal monorepo bug-report test set
issues = pd.read_csv("monorepo_causal_issues.csv")
issues["touched_files"] = issues["touched_files"].apply(json.loads)
print(issues.groupby("repo").size())

# 2. Load 12-language polyglot held-out test queries + candidate file contexts
queries = pd.read_csv("polyglot12_eval_queries.csv")
queries["touched_files"] = queries["touched_files"].apply(json.loads)
candidates = pd.read_csv("polyglot12_eval_candidate_files.csv")
print(queries.groupby("language").size())

# 3. Inspect 34-language zero-GPU reference baselines
board = pd.read_csv("polyglot34_leaderboard.csv")
print(board[["language", "repo", "bm25_hit5_pct", "zero_shot_py_hit5_pct", "cqr90_coverage_pct"]].head(10))
```

---

## Reference Zero-GPU Baselines (`git_advisor`)

- **Monorepo Causal Issues (`n = {counts['monorepo_issues']}`):**
  - `openjdk/jdk` (`n = 200`): `BM25` Hit@5 `38.0%`, `ZeroShot-PY` `43.0%`, `Online` `51.0%` (`p50 = 31.0 ms`)
  - `microsoft/vscode` (`n = 143`): `BM25` Hit@5 `25.2%`, `ZeroShot-PY` `24.5%`, `Online` `25.9%` (`p50 = 14.4 ms`)
- **12-Language Polyglot (`n = {counts['eval_queries']}`):** `ZeroShot-PY` `59.2%` Hit@5 → `+ Regularized CCA` `60.0%` Hit@5 (`11/12` languages won or tied)
- **34-Language Mega-Polyglot (`n = 1,700`):** `BM25` `34.9%` → `ZeroShot-PY + CCA` `49.1%` Hit@5 (`32/34` languages won/tied), `LogCQR + ACI` 90% coverage **`93.7%` mean (`90.0%–100.0%`)**

---

## License & Provenance

Dataset compilation & benchmark scripts are released under the **MIT License**. Underlying commit metadata and public issue text originate from the respective open-source repositories listed in each row's `repo` column.
Code & full reproduction scripts: https://github.com/PonyLianna/git_advisor
"""


def validate_bundle(out_dir: Path) -> None:
    """Run strict schema, causality, anti-leakage, and privacy checks on the built Kaggle bundle."""
    private_re = re.compile(r"(C:\\Users\\Lina|C:/Users/Lina|knocker767|dev\.vniias\.ru|\.benchmark_cache)", re.IGNORECASE)
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.suffix in {".csv", ".jsonl", ".json", ".md"}:
            txt = p.read_text(encoding="utf-8")
            if private_re.search(txt):
                raise RuntimeError(f"Private path/string leaked into {p.name}")

    # 1. Verify strict causality on every monorepo issue row
    monorepo_rows = _read_jsonl(out_dir / "monorepo_causal_issues.jsonl")
    assert len(monorepo_rows) > 0
    for r in monorepo_rows:
        assert r["issue_created_at"] < r["commit_timestamp"], f"Causality violation in {r['key']}"
        assert len(r["touched_files"]) >= 1, f"Empty ground truth in {r['key']}"

    # 2. Verify zero repository overlap between train anchors and held-out polyglot eval queries
    train_rows = _read_jsonl(out_dir / "polyglot12_train_anchors.jsonl")
    eval_rows = _read_jsonl(out_dir / "polyglot12_eval_queries.jsonl")
    train_repos = {r["repo"] for r in train_rows}
    eval_repos = {r["repo"] for r in eval_rows}
    assert not (train_repos & eval_repos), f"Train/eval repo overlap: {train_repos & eval_repos}"
    for r in eval_rows:
        assert len(r["touched_files"]) >= 1, f"Missing touched_files in {r['key']}"

    # 3. Verify Kaggle metadata JSON is valid
    meta = json.loads((out_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] and meta["title"] and meta["licenses"]
    print("  Validation PASSED: 0 private leaks, 100% causal timestamps, 0 train/eval repo overlap, 100% non-empty ground truth.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a Kaggle-ready testing dataset bundle for git_advisor.")
    parser.add_argument("--cache-dir", type=Path, default=Path(".benchmark_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path(".benchmark_cache/kaggle_dataset"))
    parser.add_argument("--kaggle-user", type=str, default="ponylianna", help="Kaggle username for dataset-metadata.json id.")
    parser.add_argument("--slug", type=str, default="git-advisor-polyglot-impact-benchmark")
    parser.add_argument("--zip", action="store_true", help="Also create a ready-to-upload .zip archive beside --out-dir.")
    args = parser.parse_args(argv)

    cache = args.cache_dir
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # 1. Monorepo causal issues (openjdk/jdk + microsoft/vscode)
    monorepo_raw = _read_jsonl(cache / "monorepo_issues.jsonl")
    monorepo_clean = []
    for r in monorepo_raw:
        checks = r.get("causal_checks") or {}
        monorepo_clean.append({
            "key": r["key"],
            "repo": r["repo"],
            "tracker": r["tracker"],
            "issue_id": r["issue_id"],
            "commit_sha": r["commit_sha"],
            "parent_sha": r["parent_sha"],
            "commit_timestamp": r["commit_timestamp"],
            "issue_created_at": r["issue_created_at"],
            "lead_time_seconds": checks.get("lead_time_seconds", r["commit_timestamp"] - r["issue_created_at"]),
            "commit_subject": r["commit_subject"],
            "issue_title": r["issue_title"],
            "issue_body": r["issue_body"],
            "issue_labels": r.get("issue_labels", []),
            "issue_components": r.get("issue_components", []),
            "pre_fix_comments_count": r.get("pre_fix_comments_count", 0),
            "causal_text": r["causal_text"],
            "touched_files": r["touched_files"],
            "touched_file_count": r["touched_file_count"],
            "title_rolled_back": bool(checks.get("title_rolled_back", False)),
            "description_rolled_back": bool(checks.get("description_rolled_back", False)),
        })
    monorepo_cols = list(monorepo_clean[0].keys())
    _write_jsonl(out / "monorepo_causal_issues.jsonl", monorepo_clean)
    _write_csv(out / "monorepo_causal_issues.csv", monorepo_cols, monorepo_clean)
    print(f"Wrote monorepo_causal_issues: {len(monorepo_clean)} rows")

    # 2. Frozen lexical-gap & ranking-miss challenge subset (Step 2.5)
    lex_path = cache / "gate1_step25_lexical_gap_misses.jsonl"
    if not lex_path.exists():
        lex_path = cache / "gate1_lexical_gap_misses.jsonl"
    lex_raw = _read_jsonl(lex_path)
    lex_clean = [
        {
            "key": r["key"],
            "repo": r["repo"],
            "issue_id": r["issue_id"],
            "commit_sha": r["commit_sha"],
            "parent_sha": r["parent_sha"],
            "miss_bucket": r["miss_bucket"],
            "issue_token_count": r["issue_token_count"],
            "truth_in_top40_pool": r["truth_in_top40_pool"],
            "specific_path_overlap": r.get("specific_path_overlap", []),
            "issue_title": r["issue_title"],
            "causal_text": r["causal_text"],
            "touched_files": r["touched_files"],
            "top5_predicted_baseline": r.get("top5_predicted_issue_full", []),
        }
        for r in lex_raw
    ]
    _write_jsonl(out / "monorepo_lexical_gap_challenge.jsonl", lex_clean)
    _write_csv(out / "monorepo_lexical_gap_challenge.csv", list(lex_clean[0].keys()), lex_clean)
    print(f"Wrote monorepo_lexical_gap_challenge: {len(lex_clean)} rows")

    # 3. 12-Language Polyglot Train Anchors (Python-only, zero overlap)
    train_raw = _read_jsonl(cache / "polyglot_texts" / "train_anchors.jsonl")
    train_clean = [
        {
            "repo": r["repo"],
            "language": r["language"],
            "commit_sha": r["sha"],
            "target_file": r["file"],
            "intent_text": r["intent_text"],
            "file_text": r["file_text"],
            "cochange_peers": r.get("peers", []),
        }
        for r in train_raw
    ]
    _write_jsonl(out / "polyglot12_train_anchors.jsonl", train_clean)
    _write_csv(out / "polyglot12_train_anchors.csv", list(train_clean[0].keys()), train_clean)
    print(f"Wrote polyglot12_train_anchors: {len(train_clean)} rows")

    # 4. 12-Language Polyglot Held-Out Eval Queries (enriched with exact ground-truth touched_files & parent_sha!)
    poly_clones_dir = cache / "monorepo_clones" / "_polyglot_clones"
    truth_by_repo_sha: dict[tuple[str, str], dict] = {}
    for repo, _lang, _url, depth in POLYGLOT_12_REPOS:
        gdir = poly_clones_dir / _safe_dirname(repo)
        if (gdir / "HEAD").exists():
            tmap = _load_commit_truth_from_git(gdir, max_commits=depth)
            for sha, info in tmap.items():
                truth_by_repo_sha[(repo, sha)] = info

    eval_q_raw = _read_jsonl(cache / "polyglot_texts" / "eval_queries.jsonl")
    eval_q_clean = []
    for q in eval_q_raw:
        repo = q["repo"]
        sha = q["key"].split("::", 1)[1]
        truth = truth_by_repo_sha.get((repo, sha))
        if not truth or not truth["touched_files"]:
            raise RuntimeError(f"Could not resolve ground-truth touched_files for {q['key']} from {poly_clones_dir}")
        eval_q_clean.append({
            "key": q["key"],
            "repo": repo,
            "language": q["language"],
            "commit_sha": sha,
            "parent_sha": truth["parent_sha"],
            "commit_timestamp": truth["commit_timestamp"],
            "intent_text": q["intent_text"],
            "touched_files": truth["touched_files"],
            "touched_file_count": truth["touched_file_count"],
        })
    _write_jsonl(out / "polyglot12_eval_queries.jsonl", eval_q_clean)
    _write_csv(out / "polyglot12_eval_queries.csv", list(eval_q_clean[0].keys()), eval_q_clean)
    print(f"Wrote polyglot12_eval_queries: {len(eval_q_clean)} rows (100% ground-truth enriched)")

    # 5. 12-Language Polyglot Eval Candidate Files
    eval_f_raw = _read_jsonl(cache / "polyglot_texts" / "eval_files.jsonl")
    eval_f_clean = [
        {
            "key": f["key"],
            "repo": f["repo"],
            "language": f["language"],
            "path": f["path"],
            "file_text": f["file_text"],
            "cochange_peers": f.get("peers", []),
            "history_hints": f.get("hints", []),
        }
        for f in eval_f_raw
    ]
    _write_jsonl(out / "polyglot12_eval_candidate_files.jsonl", eval_f_clean)
    _write_csv(out / "polyglot12_eval_candidate_files.csv", list(eval_f_clean[0].keys()), eval_f_clean)
    print(f"Wrote polyglot12_eval_candidate_files: {len(eval_f_clean)} rows")

    # 6. 34-Language Mega-Polyglot Reference Leaderboard CSV
    p34 = json.loads((cache / "polyglot_34_summary.json").read_text(encoding="utf-8"))
    p34_rows = []
    for r in p34["languages"]:
        m = r["methods"]
        p34_rows.append({
            "category": r["category"],
            "language": r["language"],
            "repo": r["repo"],
            "tracked_files_head": r["tracked_files_head"],
            "evaluated_examples": r["evaluated_examples"],
            "bm25_hit5_pct": m["bm25_only"]["hit5_pct"],
            "bm25_mrr": m["bm25_only"]["mrr"],
            "history_knn_hit5_pct": m["history_knn"]["hit5_pct"],
            "cochange_hit5_pct": m["cochange_only"]["hit5_pct"],
            "zero_shot_py_hit1_pct": m["zero_shot_py"]["hit1_pct"],
            "zero_shot_py_hit5_pct": m["zero_shot_py"]["hit5_pct"],
            "zero_shot_py_hit10_pct": m["zero_shot_py"]["hit10_pct"],
            "zero_shot_py_mrr": m["zero_shot_py"]["mrr"],
            "zero_shot_cca_hit5_pct": m["zero_shot_py_cca"]["hit5_pct"],
            "online_hit5_pct": m["online_in_repo"]["hit5_pct"],
            "cqr90_coverage_pct": r["cqr90_coverage_pct"],
            "p50_ms": r["p50_ms"],
        })
    _write_csv(out / "polyglot34_leaderboard.csv", list(p34_rows[0].keys()), p34_rows)
    print(f"Wrote polyglot34_leaderboard.csv: {len(p34_rows)} languages")

    # 7. Stage 5 Gate 3 Subsystem JEPA Ablation CSV
    g3 = json.loads((cache / "gate3_results.json").read_text(encoding="utf-8"))
    g3_rows = []
    for r in g3["repos"]:
        for arm_name, stats in r["szz_arms"].items():
            g3_rows.append({
                "repo": r["repo"],
                "tuned_alpha": r["tuned_alpha"],
                "test_cases": r["test_cases"],
                "test_positives": r["test_positives"],
                "arm": arm_name,
                "auroc": stats["auroc"],
                "auprc": stats["auprc"],
                "brier": stats["brier"],
                "top20_lift": stats["top20_lift"],
                "high_shock_problem_rate": r["shock_stratification"]["high_shock_problem_rate"],
                "low_shock_problem_rate": r["shock_stratification"]["low_shock_problem_rate"],
            })
    _write_csv(out / "gate3_subsystem_jepa_ablation.csv", list(g3_rows[0].keys()), g3_rows)
    print(f"Wrote gate3_subsystem_jepa_ablation.csv: {len(g3_rows)} rows")

    # 8. Official Kaggle dataset-metadata.json & README.md
    counts = {
        "monorepo_issues": len(monorepo_clean),
        "lexical_gap": len(lex_clean),
        "train_anchors": len(train_clean),
        "eval_queries": len(eval_q_clean),
        "eval_files": len(eval_f_clean),
        "polyglot34": len(p34_rows),
        "gate3": len(g3_rows),
    }
    metadata = {
        "title": "git_advisor Polyglot Software-Change Impact Benchmark",
        "id": f"{args.kaggle_user}/{args.slug}",
        "subtitle": "Strictly causal multi-language Git commit & bug-report benchmark across 34 programming languages and monorepos",
        "description": (
            "Strictly causal, repository-held-out benchmark for software change impact prediction, "
            "issue-to-file localization, cross-modal space alignment (CCA / Procrustes), and "
            "subsystem-scoped architectural shock tracking across 34 programming languages and "
            "monorepos (openjdk/jdk, microsoft/vscode)."
        ),
        "isPrivate": False,
        "licenses": [{"name": "MIT"}],
        "keywords": [
            "software-engineering",
            "git",
            "code-intelligence",
            "information-retrieval",
            "benchmark",
            "nlp",
            "polyglot",
            "jepa",
        ],
    }
    (out / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out / "README.md").write_text(build_dataset_card(counts), encoding="utf-8")

    validate_bundle(out)

    total_kb = sum(p.stat().st_size for p in out.iterdir() if p.is_file()) / 1024.0
    print(f"\nKaggle bundle ready in {out} ({total_kb / 1024.0:.2f} MB across {len(list(out.iterdir()))} files)")

    if args.zip:
        zip_path = out.parent / f"{args.slug}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out.iterdir()):
                if p.is_file():
                    zf.write(p, arcname=p.name)
        print(f"Created upload-ready archive -> {zip_path} ({zip_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
