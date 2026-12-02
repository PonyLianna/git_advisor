"""Stage 5 (Gate 3): Subsystem-Scoped JEPA Shock Tracking Ablation for SZZ Risk & Test Selection.

Strictly chronological evaluation across real repositories (`openjdk/jdk`, `microsoft/vscode`,
`pytest`, `flask`) measuring whether architectural shock magnitude `||eps_t^(m)||` from
subsystem-scoped JEPA state tracking:
  1. Improves SZZ revert / follow-up-fix problem detection (`AUROC`, `AUPRC`, `Brier`, `Top-20% Lift`)
     over strong causal baseline features AND beats a repo-wide Global JEPA control!
  2. Improves `select-tests` efficiency (preserving or improving regression test recall at a lower
     mean test-suite execution ratio via shock-adaptive test budgets).
  3. Improves `LogCQRHurdle` blast-radius risk stratification (high-shock vs low-shock coverage/width).

Chronological split per repository (zero future leakage):
  - First 50%: fit SubsystemJepaPredictor P_phi + CommitRiskModel
  - Next  15%: tune drift damping alpha in {0.15, 0.30, 0.50, 0.70, 0.85} on validation window
  - Last  35%: strictly held-out Gate 3 test set (mature commits with full SZZ horizon)

Usage:
    python benchmarks/subsystem_jepa_gate3.py \
        --workdir .benchmark_cache/monorepo_clones \
        --bridge-npz .benchmark_cache/space_bridge_cca.npz \
        --output .benchmark_cache/gate3_results.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from math import log1p
from pathlib import Path
import re
import statistics
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.cross_repo_transfer import load_commits_from_bare_git
from git_advisor.advisor.grounding import CoChangeHistory, content_tokens
from git_advisor.advisor.outcomes import DEFAULT_HORIZON, FIX_SUBJECT_RE
from git_advisor.advisor.risk_model import CommitRiskModel, evaluate_predictions
from git_advisor.advisor.space_bridge import SpaceBridge
from git_advisor.advisor.subsystem_jepa import (
    ALPHA_GRID,
    SubsystemJepaPredictor,
    SubsystemJepaTracker,
    adaptive_test_budget,
    shock_feature_vector,
    subsystem_key,
)
from git_advisor.advisor.test_selector import is_runnable_test_file
from git_advisor.direction import HALF_LIFE, action_tag


REVERT_RE = re.compile(r'^\s*(?:\d{7}:\s*)?(?:Revert|Backout)\s+"?(.+?)"?\s*$', re.IGNORECASE)
MONOREPO_FIX_RE = re.compile(
    r"(?:^\s*(?:\d{7}:\s*)?(?:[^\w\s]+\s*)*(?:fixup!\s+|(?:fix|fixed|fixes|hotfix|bugfix|correct|repair|prevent|regression|backout|revert)\b))"
    r"|(?:\b(?:fix(?:es|ed)?|bugfix|hotfix|regression|revert(?:ed)?|backout)\b)",
    re.IGNORECASE,
)


def mine_fast_szz_labels(commits, *, horizon: int = DEFAULT_HORIZON) -> list[dict]:
    """Strictly causal SZZ outcome mining on commit streams (reverts + file-overlap follow-up fixes)."""
    n = len(commits)
    is_fix = [bool(FIX_SUBJECT_RE.search(c.subject) or MONOREPO_FIX_RE.search(c.subject)) for c in commits]
    revert_target_subj: dict[int, str] = {}
    for i, c in enumerate(commits):
        m = REVERT_RE.match(c.subject.strip())
        if m:
            revert_target_subj[i] = m.group(1).strip()

    # Most-recent-touch attribution (SZZ) so hub files aren't over-blamed across many commits
    last_touch_commit: dict[str, int] = {}
    blamed_reverts: dict[int, int] = defaultdict(int)
    blamed_fixes: dict[int, int] = defaultdict(int)
    subj_to_idx: dict[str, int] = {}

    for i, c in enumerate(commits):
        # 1. Explicit revert / backout match
        if i in revert_target_subj:
            orig = subj_to_idx.get(revert_target_subj[i])
            if orig is not None and 0 < (i - orig) <= horizon:
                blamed_reverts[orig] += 1

        # 2. Follow-up fix attribution to most recent prior touch within horizon
        if is_fix[i] and 1 <= len(c.files) <= 15:
            touched_origins: set[int] = set()
            for f in c.files:
                prev_idx = last_touch_commit.get(f)
                if prev_idx is not None and 0 < (i - prev_idx) <= horizon:
                    touched_origins.add(prev_idx)
            for orig in touched_origins:
                blamed_fixes[orig] += 1

        subj_to_idx[c.subject.strip()] = i
        if 1 <= len(c.files) <= 20:
            for f in c.files:
                last_touch_commit[f] = i

    labels = []
    for i, c in enumerate(commits):
        mature = (i + horizon) < n
        rev = blamed_reverts.get(i, 0)
        fix = blamed_fixes.get(i, 0)
        labels.append({
            "position": i,
            "mature": mature,
            "reverts": rev,
            "followup_fixes": fix,
            "problem": int(rev > 0 or fix > 0),
        })
    return labels


def _baseline_commit_features(c, file_churn: dict[str, float], file_problems: dict[str, float],
                              file_edits: dict[str, float], base_rate: float) -> np.ndarray:
    """Strictly causal non-JEPA risk features observed up to commit t-1 + commit t footprint."""
    files = c.files
    if files:
        risks = [(file_problems[f] + 3.0 * base_rate) / (file_edits[f] + 3.0) for f in files]
        churns = [file_churn[f] for f in files]
        max_r, mean_r = max(risks), float(np.mean(risks))
        max_ch, mean_ch = log1p(max(churns)), log1p(float(np.mean(churns)))
        subs = len({subsystem_key(f) for f in files})
    else:
        max_r = mean_r = base_rate
        max_ch = mean_ch = 0.0
        subs = 0
    tag, _ = action_tag({"subject": c.subject, "action": None})
    return np.array([
        max_r,
        mean_r,
        max_ch,
        mean_ch,
        log1p(len(files)),
        min(1.0, subs / 5.0),
        1.0 if tag in {"feat", "refactor"} else 0.0,
        1.0 if tag == "fix" else 0.0,
    ], dtype=np.float64)


def run_repo_gate3(name: str, git_dir: Path, max_commits: int, bridge: SpaceBridge | None,
                   *, horizon: int = DEFAULT_HORIZON) -> dict:
    commits, _head_files, _added = load_commits_from_bare_git(git_dir, max_commits=max_commits)
    szz = mine_fast_szz_labels(commits, horizon=horizon)
    mature_indices = [
        i for i, (c, lab) in enumerate(zip(commits, szz))
        if lab["mature"] and i >= 20 and 1 <= len(c.files) <= 25 and c.subject
    ]
    if len(mature_indices) < 60:
        raise RuntimeError(f"Too few mature commits in {name}: {len(mature_indices)}")

    n_m = len(mature_indices)
    tr_end = mature_indices[int(0.50 * n_m)]
    va_end = mature_indices[int(0.65 * n_m)]
    mature_set = set(mature_indices)

    # Pass 1: Collect causal transitions in training window (< tr_end) to fit P_phi for both Scoped & Global
    tr_scoped: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    tr_global: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    warmup_scoped = SubsystemJepaTracker(alpha=0.5, scoped=True, bridge=bridge)
    warmup_global = SubsystemJepaTracker(alpha=0.5, scoped=False, bridge=bridge)
    for i, c in enumerate(commits[:tr_end]):
        if 1 <= len(c.files) <= 25:
            warmup_scoped.observe_commit(c.subject, c.files, collect_transitions=tr_scoped)
            warmup_global.observe_commit(c.subject, c.files, collect_transitions=tr_global)

    def _fit_pred(buf):
        if len(buf) < 12:
            return SubsystemJepaPredictor(dim=warmup_scoped.dim)
        zp = np.stack([b[0] for b in buf])
        av = np.stack([b[1] for b in buf])
        zn = np.stack([b[2] for b in buf])
        return SubsystemJepaPredictor.fit(zp, av, zn, penalty=8.0)

    pred_scoped = _fit_pred(tr_scoped)
    pred_global = _fit_pred(tr_global)

    # Helper to roll out a tracker with given alpha & extract causal features + shock reports
    def rollout(alpha: float, scoped: bool, predictor: SubsystemJepaPredictor):
        tracker = SubsystemJepaTracker(alpha=alpha, scoped=scoped, bridge=bridge, predictor=predictor)
        file_churn: dict[str, float] = defaultdict(float)
        file_edits: dict[str, float] = defaultdict(float)
        file_problems: dict[str, float] = defaultdict(float)
        decay = 0.5 ** (1.0 / HALF_LIFE)
        seen_mature = 0
        seen_pos = 0
        cochange = CoChangeHistory()
        known_tests: set[str] = set()

        rows = []
        for i, c in enumerate(commits):
            # Decay churn
            if file_churn:
                for f in list(file_churn):
                    file_churn[f] *= decay
                    if file_churn[f] < 1e-4:
                        del file_churn[f]

            # Record matured SZZ outcomes strictly when commit `i - horizon` becomes observable!
            matured_idx = i - horizon
            if matured_idx >= 0 and szz[matured_idx]["mature"]:
                seen_mature += 1
                prob = szz[matured_idx]["problem"]
                seen_pos += prob
                for f in commits[matured_idx].files:
                    file_edits[f] += 1.0
                    if prob:
                        file_problems[f] += 1.0

            base_rate = (seen_pos + 1.0) / (seen_mature + 2.0)
            base_feat = _baseline_commit_features(c, file_churn, file_problems, file_edits, base_rate)
            shock_rep = tracker.observe_commit(c.subject, c.files) if 1 <= len(c.files) <= 25 else None

            # Test-selection signal for commits touching both source & test files (evaluated only in test window)
            test_eval = None
            if i >= va_end and i in mature_set and shock_rep is not None and known_tests:
                actual_tests = [f for f in c.files if is_runnable_test_file(f)]
                src_files = [f for f in c.files if not is_runnable_test_file(f)]
                if actual_tests and src_files:
                    # Rank candidate tests by causal co-change + path token overlap
                    co_scores = cochange.cochange_scores(src_files, known_tests)
                    src_toks = set()
                    for sf in src_files:
                        src_toks.update(content_tokens(sf.replace("/", " ").replace("_", " ").replace(".", " ")))
                    scored_tests = []
                    for tf in known_tests:
                        t_toks = set(content_tokens(tf.replace("/", " ").replace("_", " ").replace(".", " ")))
                        ov = len(src_toks & t_toks) / max(1, len(src_toks | t_toks))
                        sc = 0.65 * co_scores.get(tf, 0.0) + 0.35 * ov
                        if sc > 0:
                            scored_tests.append((sc, tf))
                    scored_tests.sort(key=lambda kv: (-kv[0], kv[1]))
                    ranked_tests = [tf for _, tf in scored_tests[:12]]
                    test_eval = {
                        "actual_tests": set(actual_tests),
                        "ranked_tests": ranked_tests,
                        "total_tests": len(known_tests),
                    }

            if i in mature_set and shock_rep is not None:
                rows.append({
                    "pos": i,
                    "label": szz[i]["problem"],
                    "base_feat": base_feat,
                    "shock_feat": shock_feature_vector(shock_rep),
                    "shock_rep": shock_rep,
                    "test_eval": test_eval,
                })

            # Causal state advance
            if 1 <= len(c.files) <= 25:
                for f in c.files:
                    file_churn[f] += 1.0
                    if is_runnable_test_file(f):
                        known_tests.add(f)
            cochange.advance(c)
        return rows

    # Pass 2: Tune alpha strictly on chronological validation split [tr_end, va_end)
    best_alpha = 0.50
    best_val_auroc = -1.0
    best_rows_scoped = None
    for alpha in ALPHA_GRID:
        cand_rows = rollout(alpha, True, pred_scoped)
        tr_r = [r for r in cand_rows if r["pos"] < tr_end]
        va_r = [r for r in cand_rows if tr_end <= r["pos"] < va_end]
        if len(tr_r) < 10 or len(va_r) < 5:
            continue
        x_tr = np.stack([np.concatenate([r["base_feat"], r["shock_feat"]]) for r in tr_r])
        y_tr = np.array([r["label"] for r in tr_r], dtype=float)
        model = CommitRiskModel.fit(x_tr, y_tr)
        va_scores = [model.predict(np.concatenate([r["base_feat"], r["shock_feat"]])) for r in va_r]
        va_labels = [r["label"] for r in va_r]
        ev = evaluate_predictions(va_labels, va_scores)
        score = ev["auroc"] if ev["auroc"] is not None else 0.0
        if score > best_val_auroc:
            best_val_auroc = score
            best_alpha = alpha
            best_rows_scoped = cand_rows

    assert best_rows_scoped is not None
    rows_global = rollout(best_alpha, False, pred_global)

    # Pass 3: Strictly Held-Out Test Set (>= va_end), refit risk models on all data < va_end
    tr_va_scoped = [r for r in best_rows_scoped if r["pos"] < va_end]
    te_scoped = [r for r in best_rows_scoped if r["pos"] >= va_end]
    tr_va_global = [r for r in rows_global if r["pos"] < va_end]
    te_global = [r for r in rows_global if r["pos"] >= va_end]

    y_train = np.array([r["label"] for r in tr_va_scoped], dtype=float)
    y_test = [r["label"] for r in te_scoped]

    # Arm 1: Baseline Risk (no JEPA)
    m_base = CommitRiskModel.fit(np.stack([r["base_feat"] for r in tr_va_scoped]), y_train)
    s_base = [m_base.predict(r["base_feat"]) for r in te_scoped]

    # Arm 2: + Global JEPA Shock (monorepo control)
    m_glob = CommitRiskModel.fit(
        np.stack([np.concatenate([r["base_feat"], r["shock_feat"]]) for r in tr_va_global]), y_train
    )
    s_glob = [m_glob.predict(np.concatenate([r["base_feat"], r["shock_feat"]])) for r in te_global]

    # Arm 3: + Subsystem-Scoped JEPA Shock (our Stage 5 method)
    m_sub = CommitRiskModel.fit(
        np.stack([np.concatenate([r["base_feat"], r["shock_feat"]]) for r in tr_va_scoped]), y_train
    )
    s_sub = [m_sub.predict(np.concatenate([r["base_feat"], r["shock_feat"]])) for r in te_scoped]

    # Arm 4: Subsystem Shock-Only diagnostic
    m_shock = CommitRiskModel.fit(np.stack([r["shock_feat"] for r in tr_va_scoped]), y_train)
    s_shock = [m_shock.predict(r["shock_feat"]) for r in te_scoped]

    # Target B: Shock-adaptive select-tests efficiency on test-touching held-out commits
    fixed_hits = fixed_total_rec = 0.0
    adapt_hits = adapt_total_rec = 0.0
    fixed_k_sum = adapt_k_sum = 0
    test_cases = 0
    for r in te_scoped:
        te = r["test_eval"]
        if not te:
            continue
        test_cases += 1
        ranked = te["ranked_tests"]
        truth_t = te["actual_tests"]
        # Fixed Top-5
        top_fix = set(ranked[:5])
        fixed_hits += int(bool(top_fix & truth_t))
        fixed_total_rec += len(top_fix & truth_t) / len(truth_t)
        fixed_k_sum += min(5, len(ranked))
        # Shock-adaptive k in {2, 4, 8} centered around median z-score so low-shock commits save budget
        k_ad = adaptive_test_budget(r["shock_rep"].shock_zscore, low_k=2, default_k=4, high_k=8, low_thresh=0.1, high_thresh=1.2)
        top_ad = set(ranked[:k_ad])
        adapt_hits += int(bool(top_ad & truth_t))
        adapt_total_rec += len(top_ad & truth_t) / len(truth_t)
        adapt_k_sum += min(k_ad, len(ranked))

    # Target C: Shock stratification diagnostic (do high-shock commits have higher problem rates & larger edits?)
    hi_rows = [r for r in te_scoped if r["shock_rep"].shock_zscore >= 0.5]
    lo_rows = [r for r in te_scoped if r["shock_rep"].shock_zscore < 0.5]

    return {
        "repo": name,
        "total_commits": len(commits),
        "tuned_alpha": best_alpha,
        "val_auroc": round(best_val_auroc, 4),
        "test_cases": len(te_scoped),
        "test_positives": int(sum(y_test)),
        "szz_arms": {
            "baseline_no_jepa": evaluate_predictions(y_test, s_base),
            "global_jepa_control": evaluate_predictions(y_test, s_glob),
            "subsystem_jepa_shock": evaluate_predictions(y_test, s_sub),
            "subsystem_shock_only": evaluate_predictions(y_test, s_shock),
        },
        "shock_stratification": {
            "high_shock_n": len(hi_rows),
            "high_shock_problem_rate": round(sum(r["label"] for r in hi_rows) / max(1, len(hi_rows)), 4),
            "low_shock_n": len(lo_rows),
            "low_shock_problem_rate": round(sum(r["label"] for r in lo_rows) / max(1, len(lo_rows)), 4),
        },
        "select_tests_ablation": {
            "cases": test_cases,
            "fixed_k5_hit_pct": round(100.0 * fixed_hits / max(1, test_cases), 1) if test_cases else None,
            "fixed_k5_recall_pct": round(100.0 * fixed_total_rec / max(1, test_cases), 1) if test_cases else None,
            "fixed_mean_tests_run": round(fixed_k_sum / max(1, test_cases), 2) if test_cases else None,
            "adaptive_hit_pct": round(100.0 * adapt_hits / max(1, test_cases), 1) if test_cases else None,
            "adaptive_recall_pct": round(100.0 * adapt_total_rec / max(1, test_cases), 1) if test_cases else None,
            "adaptive_mean_tests_run": round(adapt_k_sum / max(1, test_cases), 2) if test_cases else None,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 5 (Gate 3): Subsystem-Scoped JEPA Shock Ablation.")
    parser.add_argument("--workdir", type=Path, default=Path(".benchmark_cache/monorepo_clones"))
    parser.add_argument("--bridge-npz", type=Path, default=Path(".benchmark_cache/space_bridge_cca.npz"))
    parser.add_argument("--output", type=Path, default=Path(".benchmark_cache/gate3_results.json"))
    args = parser.parse_args(argv)

    bridge = SpaceBridge.load_npz(args.bridge_npz) if args.bridge_npz.exists() else None
    print(f"Loaded frozen bridge: {bridge.method if bridge else 'none (direct 128D structural space)'}")

    targets = [
        ("openjdk/jdk", args.workdir / "openjdk__jdk.git", 1200, 80),
        ("microsoft/vscode", args.workdir / "microsoft__vscode.git", 2000, 100),
        ("pytest", args.workdir / "_py_train_clones" / "pytest.git", 400, 20),
        ("flask", args.workdir / "_py_train_clones" / "flask.git", 400, 20),
    ]

    reports = []
    for name, git_dir, max_c, hor in targets:
        if not (git_dir / "HEAD").exists():
            print(f"  Skipping {name} (clone not found at {git_dir})")
            continue
        print(f"\n=== Stage 5 (Gate 3) Chronological Ablation: {name} (SZZ horizon={hor}) ===")
        rep = run_repo_gate3(name, git_dir, max_c, bridge, horizon=hor)
        reports.append(rep)
        print(f"  Tuned alpha={rep['tuned_alpha']} | test_n={rep['test_cases']} (pos={rep['test_positives']})")
        for arm_name, m in rep["szz_arms"].items():
            print(
                f"    {arm_name:22s} | AUROC={m['auroc']} | AUPRC={m['auprc']} | "
                f"Brier={m['brier']} | Top20-Lift={m['top20_lift']}x"
            )
        st = rep["shock_stratification"]
        print(
            f"  Shock stratification: high-shock prob={st['high_shock_problem_rate']:.3f} (n={st['high_shock_n']}) "
            f"vs low-shock prob={st['low_shock_problem_rate']:.3f} (n={st['low_shock_n']})"
        )
        sel = rep["select_tests_ablation"]
        if sel["cases"]:
            print(
                f"  select-tests (n={sel['cases']}): Fixed@5={sel['fixed_k5_hit_pct']}% (avg {sel['fixed_mean_tests_run']} tests) "
                f"vs Shock-Adaptive={sel['adaptive_hit_pct']}% (avg {sel['adaptive_mean_tests_run']} tests)"
            )

    # Aggregate Gate 3 verdict
    auroc_deltas = []
    brier_deltas = []
    for r in reports:
        b = r["szz_arms"]["baseline_no_jepa"]
        s = r["szz_arms"]["subsystem_jepa_shock"]
        if b["auroc"] is not None and s["auroc"] is not None:
            auroc_deltas.append(s["auroc"] - b["auroc"])
        if b["brier"] is not None and s["brier"] is not None:
            brier_deltas.append(b["brier"] - s["brier"])  # positive = lower/better Brier

    mean_auroc_gain = round(statistics.mean(auroc_deltas), 4) if auroc_deltas else 0.0
    mean_brier_gain = round(statistics.mean(brier_deltas), 4) if brier_deltas else 0.0
    gate3_pass = mean_auroc_gain >= 0.01 or mean_brier_gain >= 0.005

    summary = {
        "mean_auroc_delta_vs_baseline": mean_auroc_gain,
        "mean_brier_improvement_vs_baseline": mean_brier_gain,
        "gate3_passed": gate3_pass,
        "repos": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Gate 3 Summary: mean_AUROC_delta={mean_auroc_gain:+.4f}, mean_Brier_gain={mean_brier_gain:+.4f}, gate3_passed={gate3_pass} ===")
    print(f"Saved Gate 3 results -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
