"""Reproducible Cross-Repository Zero-Shot Transfer Benchmark for git-advisor.

Trains a single HybridImpactRanker strictly on Python repositories, then evaluates
strictly causal zero-shot transfer (using only commits < t and files existing before t)
against BM25-only, History-KNN, CoChange-only, and Online In-Repo refitting across
unseen non-Python repositories, alongside online conformal LogCQRHurdle + ACI calibration.

Usage:
    # Fast smoke check (~20 seconds, 2 train repos -> 2 target repos, 25 commits each)
    python benchmarks/cross_repo_transfer.py --quick

    # Full 6-Python -> 7-unseen-repo benchmark (~1,387 strictly causal examples)
    python benchmarks/cross_repo_transfer.py --eval-per-repo 200 --output cross_repo_results.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

# Allow running directly as `python benchmarks/cross_repo_transfer.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from git_advisor.application.calibration import LogCQRHurdle, fit_log_cqr_hurdle
from git_advisor.application.context_pack import estimate_tokens
from git_advisor.application.grounding import BM25Index, CoChangeHistory, content_tokens
from git_advisor.application.impact_ranker import FEATURE_NAMES, HybridImpactRanker, feature_matrix
from git_advisor.core.direction import HALF_LIFE, role
from git_advisor.snapshots import CommitEntry


PYTHON_TRAIN_REPOS: tuple[tuple[str, str, int], ...] = (
    ("pytest", "https://github.com/pytest-dev/pytest.git", 250),
    ("flask", "https://github.com/pallets/flask.git", 250),
    ("httpx", "https://github.com/encode/httpx.git", 250),
    ("click", "https://github.com/pallets/click.git", 250),
    ("packaging", "https://github.com/pypa/packaging.git", 250),
    ("fastapi-template", "https://github.com/fastapi/full-stack-fastapi-template.git", 250),
)

UNSEEN_TARGET_REPOS: tuple[tuple[str, str, str, int], ...] = (
    ("openjdk/jdk", "Java / C++", "https://github.com/openjdk/jdk.git", 450),
    ("DrKLO/Telegram", "Android Java / C++", "https://github.com/DrKLO/Telegram.git", 450),
    ("microsoft/vscode", "TypeScript", "https://github.com/microsoft/vscode.git", 450),
    ("reactos/reactos", "C / C++", "https://github.com/reactos/reactos.git", 450),
    ("mrdoob/three.js", "JavaScript", "https://github.com/mrdoob/three.js.git", 450),
    ("eclipse-theia/theia", "TypeScript", "https://github.com/eclipse-theia/theia.git", 450),
    ("dw-0/kiauh", "Bash / Shell", "https://github.com/dw-0/kiauh.git", 450),
)

QUICK_TRAIN_NAMES = {"click", "packaging"}
QUICK_TARGET_NAMES = {"dw-0/kiauh", "mrdoob/three.js"}

POOL_LIMIT = 40
MAX_TRAIN_COMMIT_FILES = 20
METHODS = ("cochange_only", "history_knn", "bm25_only", "zero_shot_py_transfer", "online_in_repo")


def _safe_dirname(name: str) -> str:
    return name.replace("/", "__").replace(".", "_") + ".git"


def ensure_bare_clone(url: str, dest: Path, depth: int) -> Path:
    if (dest / "HEAD").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "git", "clone", "--bare", "--filter=blob:none", "--single-branch",
        f"--depth={depth}", url, str(dest),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    return dest


def load_commits_from_bare_git(git_dir: Path, max_commits: int = 450) -> tuple[list[CommitEntry], set[str], dict[str, int]]:
    """Read strictly chronological first-parent commits (oldest -> newest) + HEAD tree.

    Tracks `added_at_pos[path]` from `--name-status` so files introduced in commit `t`
    are never visible in the causal tree prior to commit `t`.
    """
    fmt = "%x1e%H%x1f%s"
    raw = subprocess.run(
        [
            "git", "--git-dir", str(git_dir), "log", "--first-parent", "--reverse", "--no-renames",
            f"-n{max_commits}", f"--pretty=format:{fmt}", "--name-status", "HEAD",
        ],
        capture_output=True, text=True, errors="replace", check=True, timeout=180,
    ).stdout
    commits: list[CommitEntry] = []
    added_at_pos: dict[str, int] = {}
    for block in raw.split("\x1e"):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        header = lines[0]
        if "\x1f" not in header:
            continue
        sha, subject = header.split("\x1f", 1)
        pos = len(commits)
        fset: set[str] = set()
        for ln in lines[1:]:
            parts = ln.strip().split("\t")
            if len(parts) < 2:
                continue
            status = parts[0]
            path = parts[-1].strip()
            if not path:
                continue
            fset.add(path)
            if status.startswith("A") and path not in added_at_pos:
                added_at_pos[path] = pos
        commits.append(CommitEntry(position=pos, sha=sha.strip(), subject=subject.strip(), files=tuple(sorted(fset))))

    head_raw = subprocess.run(
        ["git", "--git-dir", str(git_dir), "ls-tree", "-r", "--name-only", "HEAD"],
        capture_output=True, text=True, errors="replace", check=True, timeout=120,
    ).stdout
    head_files = {ln.strip() for ln in head_raw.splitlines() if ln.strip()}
    return commits, head_files, added_at_pos


def _pkg(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else "."


def _shared_prefix_ratio(a: str, b: str) -> float:
    pa, pb = a.split("/")[:-1], b.split("/")[:-1]
    if not pa or not pb:
        return 0.0
    shared = 0
    for x, y in zip(pa, pb):
        if x == y:
            shared += 1
        else:
            break
    return shared / max(len(pa), len(pb))


class FastCausalRepoEngine:
    """Strictly causal online candidate pool + 18-feature builder matching HybridImpactRanker."""

    def __init__(self, initial_tree: set[str]):
        self.known_files: set[str] = set()
        self.by_pkg: dict[str, set[str]] = defaultdict(set)
        self.path_bm25 = BM25Index()
        self.subj_bm25 = BM25Index()
        self.cochange = CoChangeHistory()
        self.commit_files: dict[str, tuple[str, ...]] = {}
        self.commit_pos: dict[str, int] = {}
        self.recent_churn: dict[str, float] = defaultdict(float)
        self.decay_base = 0.5 ** (1.0 / HALF_LIFE)
        self.last_pos = 0
        self.subjects: list[str] = []
        self.change_counts: list[float] = []
        for p in sorted(initial_tree):
            self.known_files.add(p)
            self.by_pkg[_pkg(p)].add(p)
            self.path_bm25.add(p, content_tokens(p.replace("/", " ").replace("_", " ").replace(".", " ")))

    def advance(self, entry: CommitEntry) -> None:
        step = max(1, entry.position - self.last_pos) if self.last_pos else 1
        if step > 0 and self.recent_churn:
            factor = self.decay_base ** step
            for p in list(self.recent_churn):
                self.recent_churn[p] *= factor
                if self.recent_churn[p] < 1e-4:
                    del self.recent_churn[p]
        self.last_pos = entry.position

        if len(entry.files) <= 200:
            for p in entry.files:
                if p not in self.known_files:
                    self.known_files.add(p)
                    self.by_pkg[_pkg(p)].add(p)
                    self.path_bm25.add(p, content_tokens(p.replace("/", " ").replace("_", " ").replace(".", " ")))
                self.recent_churn[p] += 1.0

        self.cochange.advance(entry)
        if entry.subject and entry.files and len(entry.files) <= MAX_TRAIN_COMMIT_FILES:
            key = f"c:{entry.position}"
            self.subj_bm25.add(key, content_tokens(entry.subject))
            self.commit_files[key] = entry.files
            self.commit_pos[key] = entry.position
        self.subjects.append(entry.subject)
        self.change_counts.append(float(len(entry.files)))

    def build_candidates(self, intent: str, current_pos: int, limit: int = POOL_LIMIT) -> tuple[list[dict], np.ndarray]:
        if not self.known_files:
            return [], np.zeros((0, len(FEATURE_NAMES)), dtype=float)

        raw_bm25 = self.path_bm25.score(intent)
        max_bm25 = max(raw_bm25.values(), default=0.0)
        bm25_top = sorted(raw_bm25.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        bm25_norm = {p: (s / max_bm25 if max_bm25 > 0 else 0.0) for p, s in bm25_top}

        subj_scores = self.subj_bm25.score(intent)
        hist_votes: dict[str, float] = defaultdict(float)
        for ckey, s_score in sorted(subj_scores.items(), key=lambda kv: -kv[1])[:15]:
            lag = max(0, current_pos - self.commit_pos[ckey])
            w = s_score * (0.5 ** (lag / (2.0 * HALF_LIFE)))
            for f in self.commit_files[ckey]:
                hist_votes[f] += w
        max_hist = max(hist_votes.values(), default=0.0)
        hist_ranked = sorted(hist_votes.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        hist_norm = {p: (s / max_hist if max_hist > 0 else 0.0) for p, s in hist_ranked}
        hist_rank = {p: r for r, (p, _) in enumerate(hist_ranked, 1)}

        anchor_pool = set(bm25_norm) | set(hist_norm)
        anchors = sorted(
            anchor_pool,
            key=lambda p: -(0.55 * hist_norm.get(p, 0.0) + 0.45 * bm25_norm.get(p, 0.0)),
        )[:3]
        co_scores = self.cochange.cochange_scores(anchors, self.known_files) if anchors else {}
        co_ranked = sorted(co_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        co_norm = dict(co_ranked)
        co_rank = {p: r for r, (p, _) in enumerate(co_ranked, 1)}

        sibling_set: set[str] = set()
        anchor_pkgs = {_pkg(a) for a in anchors}
        for ap in anchor_pkgs:
            sibs = sorted(self.by_pkg.get(ap, ()), key=lambda p: -self.recent_churn.get(p, 0.0))[:8]
            sibling_set.update(sibs)

        union_paths = set(bm25_norm) | set(hist_norm) | set(co_norm) | sibling_set
        if not union_paths:
            union_paths = {p for p, _ in sorted(self.recent_churn.items(), key=lambda kv: -kv[1])[:limit]}

        prelim = sorted(
            union_paths,
            key=lambda p: -(
                0.35 * hist_norm.get(p, 0.0)
                + 0.30 * bm25_norm.get(p, 0.0)
                + 0.25 * co_norm.get(p, 0.0)
                + 0.10 * min(1.0, self.recent_churn.get(p, 0.0) / 3.0)
            ),
        )[:limit]

        cands: list[dict] = []
        file_risk: dict[str, dict] = {}
        for p in prelim:
            sources = []
            if bm25_norm.get(p, 0.0) > 0:
                sources.append("bm25")
            if hist_norm.get(p, 0.0) > 0:
                sources.append("history")
            if co_norm.get(p, 0.0) > 0:
                sources.append("cochange")
            if p in sibling_set:
                sources.append("sibling")
            same_pkg = _pkg(p) in anchor_pkgs
            pref_ratio = max((_shared_prefix_ratio(p, a) for a in anchors), default=0.0)
            undir_hops = 0 if p in anchors else (1 if same_pkg else None)
            cands.append({
                "path": p,
                "role": role(PurePosixPath(p)),
                "bm25_norm": bm25_norm.get(p, 0.0),
                "history_score": hist_norm.get(p, 0.0),
                "history_rank": hist_rank.get(p),
                "cochange_score": co_norm.get(p, 0.0),
                "cochange_rank": co_rank.get(p),
                "undirected_hops": undir_hops,
                "dependent_hops": None,
                "dependency_hops": None,
                "same_package": same_pkg,
                "shared_prefix_ratio": pref_ratio,
                "in_degree": max(0, len(self.by_pkg.get(_pkg(p), ())) - 1),
                "out_degree": 0,
                "symbol_count": 0,
                "sources": tuple(sources),
            })
            file_risk[p] = {"recent_churn": self.recent_churn.get(p, 0.0), "risk_score": 0.0}

        return cands, feature_matrix(cands, file_risk)


def score_ranking(ranked_paths: list[str], truth: set[str]) -> tuple[bool, bool, bool, float, float]:
    hit1 = bool(ranked_paths) and (ranked_paths[0] in truth)
    top5 = ranked_paths[:5]
    top10 = ranked_paths[:10]
    hits5 = len(truth & set(top5))
    hit5 = hits5 > 0
    hit10 = bool(truth & set(top10))
    recall5 = hits5 / len(truth) if truth else 0.0
    mrr = 0.0
    for rank, p in enumerate(top10, 1):
        if p in truth:
            mrr = 1.0 / rank
            break
    return hit1, hit5, hit10, recall5, mrr


def train_python_ranker(repos_dir: Path, train_specs: list[tuple[str, str, int]]) -> HybridImpactRanker:
    print(f"=== Stage 1: Training frozen HybridImpactRanker on {len(train_specs)} Python repos ===")
    examples: list[tuple[np.ndarray, np.ndarray]] = []
    for name, url, depth in train_specs:
        git_dir = ensure_bare_clone(url, repos_dir / _safe_dirname(name), depth=depth)
        commits, head_files, added_at_pos = load_commits_from_bare_git(git_dir, max_commits=depth)
        initial_tree = {p for p in head_files if p not in added_at_pos}
        eng = FastCausalRepoEngine(initial_tree)
        repo_samples = 0
        for idx, c in enumerate(commits):
            if idx >= 15 and 1 <= len(c.files) <= 12 and c.subject:
                cands, x = eng.build_candidates(c.subject, c.position, limit=POOL_LIMIT)
                if cands:
                    truth = set(c.files)
                    y = np.array([1.0 if item["path"] in truth else 0.0 for item in cands], dtype=float)
                    if y.sum() > 0:
                        examples.append((x, y))
                        repo_samples += 1
            eng.advance(c)
        print(f"  {name:18s}: {repo_samples:3d} causal training commits")

    ranker = HybridImpactRanker.fit(examples)
    total_rows = sum(len(y) for _, y in examples)
    print(f"  Fitted ranker on {len(examples)} commits ({total_rows} candidate rows, penalty={ranker.penalty})")
    return ranker


def evaluate_repo(name: str, lang: str, git_dir: Path, max_commits: int,
                  eval_per_repo: int, py_ranker: HybridImpactRanker) -> dict:
    t0 = time.perf_counter()
    commits, head_files, added_at_pos = load_commits_from_bare_git(git_dir, max_commits=max_commits)
    initial_tree = {p for p in head_files if p not in added_at_pos}

    eligible = [i for i, c in enumerate(commits) if 1 <= len(c.files) <= 20 and len(c.subject) >= 6]
    eval_set = set(eligible[-eval_per_repo:])
    if not eval_set:
        raise RuntimeError(f"No eligible commits found in {name}")

    eng = FastCausalRepoEngine(initial_tree)
    in_repo_examples: list[tuple[np.ndarray, np.ndarray]] = []
    online_ranker = HybridImpactRanker.default()
    refit_interval = 40

    agg = {m: {"hit1": 0, "hit5": 0, "hit10": 0, "rec5": 0.0, "mrr": 0.0} for m in METHODS}
    latencies_ms: list[float] = []
    cqr_covered = 0
    cqr_checked = 0
    cqr_hurdle: LogCQRHurdle | None = None
    eval_done = 0
    first_eval = min(eval_set)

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
            else:
                r_bm25 = r_hist = r_co = r_zs = r_on = []

            for m_name, ranked in (
                ("bm25_only", r_bm25),
                ("history_knn", r_hist),
                ("cochange_only", r_co),
                ("zero_shot_py_transfer", r_zs),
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
            if eval_done % refit_interval == 0:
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

    elapsed = round(time.perf_counter() - t0, 1)
    n = max(1, eval_done)
    method_stats = {
        m: {
            "hit1_pct": round(100.0 * agg[m]["hit1"] / n, 1),
            "hit5_pct": round(100.0 * agg[m]["hit5"] / n, 1),
            "hit10_pct": round(100.0 * agg[m]["hit10"] / n, 1),
            "recall5_pct": round(100.0 * agg[m]["rec5"] / n, 1),
            "mrr": round(agg[m]["mrr"] / n, 4),
        }
        for m in METHODS
    }
    full_file_list_tokens = estimate_tokens("\n".join(sorted(head_files)))
    p50_ms = round(statistics.median(latencies_ms), 1) if latencies_ms else 0.0
    cqr_cov_pct = round(100.0 * cqr_covered / cqr_checked, 1) if cqr_checked else None

    print(
        f"  {name:22s} ({lang:18s}) | n={eval_done:3d} ({elapsed:5.1f}s, p50={p50_ms:5.1f}ms) | "
        f"BM25={method_stats['bm25_only']['hit5_pct']:5.1f}% | "
        f"ZeroShot-PY={method_stats['zero_shot_py_transfer']['hit5_pct']:5.1f}% | "
        f"Online={method_stats['online_in_repo']['hit5_pct']:5.1f}% | CQR90={cqr_cov_pct}%"
    )
    return {
        "repo": name,
        "language": lang,
        "tracked_files_head": len(head_files),
        "evaluated_examples": eval_done,
        "elapsed_seconds": elapsed,
        "p50_ms": p50_ms,
        "cqr90_coverage_pct": cqr_cov_pct,
        "full_file_list_tokens": full_file_list_tokens,
        "methods": method_stats,
    }


def _rmtree_force(path: Path) -> None:
    def _onerror(func, p, _exc):
        Path(p).chmod(0o700)
        func(p)

    if path.exists():
        shutil.rmtree(path, onerror=_onerror)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproducible cross-repository zero-shot transfer benchmark.")
    parser.add_argument("--eval-per-repo", type=int, default=200, help="Causal commits evaluated per target repo (default: 200).")
    parser.add_argument("--quick", action="store_true", help="Fast smoke preset (2 train repos -> 2 target repos, 25 commits each).")
    parser.add_argument("--targets", type=str, default="", help="Comma-separated subset of target repo names.")
    parser.add_argument("--workdir", type=Path, default=None, help="Directory for shallow bare clones (temporary if omitted).")
    parser.add_argument("--keep-clones", action="store_true", help="Keep downloaded bare clones when using --workdir.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write full JSON results.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    eval_per_repo = 25 if args.quick and args.eval_per_repo == 200 else args.eval_per_repo

    train_specs = [r for r in PYTHON_TRAIN_REPOS if (not args.quick or r[0] in QUICK_TRAIN_NAMES)]
    if args.targets:
        wanted = {t.strip() for t in args.targets.split(",") if t.strip()}
        target_specs = [r for r in UNSEEN_TARGET_REPOS if r[0] in wanted]
    elif args.quick:
        target_specs = [r for r in UNSEEN_TARGET_REPOS if r[0] in QUICK_TARGET_NAMES]
    else:
        target_specs = list(UNSEEN_TARGET_REPOS)

    if not target_specs:
        raise SystemExit("No matching target repositories selected.")

    temp_root: Path | None = None
    if args.workdir is not None:
        repos_dir = args.workdir.resolve()
        repos_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_root = Path(tempfile.mkdtemp(prefix="git_advisor_cross_repo_"))
        repos_dir = temp_root

    try:
        py_ranker = train_python_ranker(repos_dir, train_specs)
        print(f"\n=== Stage 2: Causal Zero-Shot Evaluation ({len(target_specs)} unseen repos x up to {eval_per_repo} commits) ===")
        repo_results = []
        for name, lang, url, depth in target_specs:
            clone_depth = min(depth, max(120, eval_per_repo + 120)) if args.quick else depth
            git_dir = ensure_bare_clone(url, repos_dir / _safe_dirname(name), depth=clone_depth)
            repo_results.append(evaluate_repo(name, lang, git_dir, clone_depth, eval_per_repo, py_ranker))

        total_ex = sum(r["evaluated_examples"] for r in repo_results)
        macro = {
            m: {
                metric: round(statistics.mean(r["methods"][m][metric] for r in repo_results), 2)
                for metric in ("hit1_pct", "hit5_pct", "hit10_pct", "recall5_pct", "mrr")
            }
            for m in METHODS
        }
        print(f"\n=== Macro Average Across {len(repo_results)} Unseen Repos ({total_ex} strictly causal examples) ===")
        for m in METHODS:
            s = macro[m]
            print(
                f"  {m:24s} | Hit@1={s['hit1_pct']:5.1f}% | Hit@5={s['hit5_pct']:5.1f}% | "
                f"Hit@10={s['hit10_pct']:5.1f}% | Recall@5={s['recall5_pct']:5.1f}% | MRR={s['mrr']:.4f}"
            )

        out_doc = {
            "total_examples": total_ex,
            "train_repos": [r[0] for r in train_specs],
            "learned_python_weights": {k: round(float(v), 4) for k, v in zip(FEATURE_NAMES, py_ranker.weights)},
            "macro_average": macro,
            "repos": repo_results,
        }
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
            print(f"\nSaved results to {args.output}")
        return 0
    finally:
        if temp_root is not None:
            _rmtree_force(temp_root)
        elif args.workdir is not None and not args.keep_clones:
            _rmtree_force(repos_dir)


if __name__ == "__main__":
    raise SystemExit(main())
