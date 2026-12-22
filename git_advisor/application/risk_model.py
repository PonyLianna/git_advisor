"""Strictly causal commit problem-risk prediction, distribution-shift-aware blending, and evaluation."""

from dataclasses import dataclass
from math import exp, log1p
from pathlib import Path
from statistics import mean, median

import numpy as np

from git_advisor.core.direction import action_tag
from git_advisor.core.index import Index
from git_advisor.domain.normalization import repo_path
from git_advisor.core.snapshots import load_commit_history
from git_advisor.application.grounding import CoChangeHistory, build_candidate_pool
from git_advisor.application.impact_ranker import HybridImpactRanker, _fit_logistic_irls, _weighted_log_loss, sigmoid
from git_advisor.application.outcomes import DEFAULT_HORIZON, PROBLEM_DIAGNOSTICS, causal_file_risk, mine


VERSION = "commit-risk-v2"
RISK_FEATURE_NAMES = (
    "max_file_risk",
    "weighted_file_risk",
    "anchor_risk",
    "max_recent_churn",
    "mean_recent_churn",
    "prior_reverts",
    "prior_cycles",
    "max_fan_in",
    "max_fan_out",
    "subsystem_spread",
    "is_feature_or_refactor",
    "parser_gap_flag",
)
PENALTY_GRID = (0.1, 0.5, 2.0, 10.0, 50.0)
MATURITY_HALF_TRUST = 2.0


def extract_risk_features(intent: str, grounded: dict, ranked_files: list[dict],
                          risk_report: dict, *, parser_gaps: int = 0) -> np.ndarray:
    """Extract 12 strictly causal features for pre-change problem risk estimation."""
    files_risk = risk_report["files"]
    base_rate = float(risk_report["base_problem_rate"])

    anchor_paths = [row["path"] for row in grounded.get("anchors", ())]
    anchor_risk = max((files_risk[p]["risk_score"] if p in files_risk else base_rate for p in anchor_paths), default=base_rate)

    if ranked_files:
        risks = [files_risk[r["path"]]["risk_score"] if r["path"] in files_risk else base_rate for r in ranked_files]
        weights = [max(0.05, float(r.get("probability", 0.5))) for r in ranked_files]
        max_file_risk = max(risks)
        weighted_file_risk = sum(r * w for r, w in zip(risks, weights, strict=True)) / sum(weights)
        churns = [files_risk[r["path"]]["recent_churn"] if r["path"] in files_risk else 0.0 for r in ranked_files]
        max_churn = log1p(max(churns))
        mean_churn = log1p(mean(churns))
        prior_reverts = log1p(sum(files_risk[r["path"]]["reverts"] if r["path"] in files_risk else 0 for r in ranked_files))
        prior_cycles = log1p(sum(files_risk[r["path"]]["call_cycles"] if r["path"] in files_risk else 0 for r in ranked_files))
        max_fan_in = log1p(max(int(r.get("in_degree", 0)) for r in ranked_files))
        max_fan_out = log1p(max(int(r.get("out_degree", 0)) for r in ranked_files))
        subsystems = len({r.get("subsystem", ".") for r in ranked_files})
    else:
        max_file_risk = weighted_file_risk = base_rate
        max_churn = mean_churn = prior_reverts = prior_cycles = max_fan_in = max_fan_out = 0.0
        subsystems = 0

    tag, _ = action_tag({"subject": intent, "action": None})
    return np.array([
        max_file_risk, weighted_file_risk, anchor_risk, max_churn, mean_churn,
        prior_reverts, prior_cycles, max_fan_in, max_fan_out,
        min(1.0, subsystems / 5.0),
        1.0 if tag in {"feat", "refactor"} else 0.0,
        1.0 if parser_gaps > 0 else 0.0,
    ], dtype=float)


def bayesian_risk_estimate(ranked_files: list[dict], risk_report: dict) -> float:
    """Zero-training calibrated risk estimate via impact-weighted mean of per-file Bayesian priors."""
    files_risk = risk_report["files"]
    base_rate = float(risk_report["base_problem_rate"])
    if not ranked_files:
        return base_rate
    total_w = weighted_sum = 0.0
    for item in ranked_files:
        info = files_risk.get(item["path"])
        score = info["risk_score"] if info else base_rate
        impact_w = max(0.05, float(item.get("probability", 0.5)))
        weighted_sum += score * impact_w
        total_w += impact_w
    return float(np.clip(weighted_sum / total_w, 0.0, 1.0)) if total_w > 0 else base_rate


def churn_risk_estimate(ranked_files: list[dict], risk_report: dict) -> float:
    """Calibrated immediate-churn risk estimate requiring zero mature lookahead."""
    files_risk = risk_report["files"]
    base_rate = float(risk_report["base_problem_rate"])
    if not ranked_files or not files_risk:
        return base_rate
    all_churns = [log1p(max(0.0, float(info.get("recent_churn", 0.0)))) for info in files_risk.values()
                  if info.get("recent_churn", 0.0) > 0]
    med_churn = median(all_churns) if all_churns else 0.5
    scale = max(0.35, med_churn)
    file_churns = [log1p(max(0.0, float(files_risk.get(item["path"], {}).get("recent_churn", 0.0))))
                   for item in ranked_files]
    peak_churn = max(file_churns, default=0.0)
    # Center smoothly around repository base_rate so Brier calibration stays tight
    ratio = exp(0.25 * float(np.clip((peak_churn - med_churn) / scale, -1.5, 1.5)))
    return float(np.clip(base_rate * ratio, 0.01, 0.90))


def shift_aware_risk(ranked_files: list[dict], risk_report: dict, *,
                     half_trust: float = MATURITY_HALF_TRUST) -> dict:
    """Distribution-shift-aware blend of mature file problem history and immediate recent churn.

    Computes maturity trust alpha = alpha_support * alpha_fresh in [0, 1]:
    - Steady established files (high mature edits, no surge of brand-new edits): alpha -> 1.
    - Brand-new / rewrite files (low mature edits, excess recent churn): alpha -> 0.
    """
    files_risk = risk_report["files"]
    hist_risk = bayesian_risk_estimate(ranked_files, risk_report)
    churn_risk = churn_risk_estimate(ranked_files, risk_report)
    if not ranked_files:
        return {
            "blended_risk": round(hist_risk, 4),
            "history_risk": round(hist_risk, 4),
            "churn_risk": round(churn_risk, 4),
            "maturity_trust": 0.0,
            "weighted_mature_edits": 0.0,
            "weighted_recent_churn": 0.0,
            "shift_regime": "novel_rewrite",
        }

    total_w = mature_sum = recent_sum = 0.0
    for item in ranked_files:
        info = files_risk.get(item["path"], {})
        w = max(0.05, float(item.get("probability", 0.5)))
        mature_sum += w * float(info.get("decayed_edits", 0.0))
        recent_sum += w * float(info.get("recent_churn", 0.0))
        total_w += w

    m = mature_sum / total_w
    r = recent_sum / total_w
    alpha_support = m / (m + half_trust) if (m + half_trust) > 0 else 0.0
    # Penalize freshness only when recent churn exceeds mature edits (active creation/rewrite surge)
    excess_recent = max(0.0, r - m)
    alpha_fresh = (m + 0.5) / (m + excess_recent + 0.5)
    alpha = float(np.clip(alpha_support * alpha_fresh, 0.0, 1.0))

    blended = float(np.clip(alpha * hist_risk + (1.0 - alpha) * churn_risk, 0.0, 1.0))
    if alpha >= 0.45:
        regime = "steady"
    elif alpha >= 0.15:
        regime = "transitioning"
    else:
        regime = "novel_rewrite"

    return {
        "blended_risk": round(blended, 4),
        "history_risk": round(hist_risk, 4),
        "churn_risk": round(churn_risk, 4),
        "maturity_trust": round(alpha, 4),
        "weighted_mature_edits": round(m, 4),
        "weighted_recent_churn": round(r, 4),
        "shift_regime": regime,
    }


@dataclass(frozen=True)
class CommitRiskModel:
    weights: np.ndarray
    bias: float
    center: np.ndarray
    scale: np.ndarray
    penalty: float
    base_rate: float
    mode: str
    training_commits: int
    training_positives: int

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, *,
            penalties: tuple[float, ...] = PENALTY_GRID,
            min_positives: int = 5) -> "CommitRiskModel":
        y_arr = (np.asarray(y, dtype=float) > 0).astype(float)
        n, pos = len(y_arr), int(y_arr.sum())
        base_rate = float((pos + 0.5) / (n + 1.0)) if n else 0.15
        if n < 12 or pos < min_positives or pos == n:
            return cls(
                weights=np.zeros(len(RISK_FEATURE_NAMES), dtype=float), bias=0.0,
                center=np.zeros(len(RISK_FEATURE_NAMES), dtype=float),
                scale=np.ones(len(RISK_FEATURE_NAMES), dtype=float),
                penalty=1.0, base_rate=base_rate, mode="bayesian_prior",
                training_commits=n, training_positives=pos,
            )

        x_arr = np.asarray(x, dtype=float)
        w_unit = np.ones(n, dtype=float)
        split = max(6, int(n * 0.75))
        best_penalty = 2.0
        if split < n - 1 and 0 < y_arr[split:].sum() < len(y_arr[split:]):
            center, scale = x_arr[:split].mean(axis=0), np.maximum(x_arr[:split].std(axis=0), 0.1)
            z_tr, z_va = (x_arr[:split] - center) / scale, (x_arr[split:] - center) / scale
            best_loss = float("inf")
            for pen in penalties:
                coef, bias = _fit_logistic_irls(z_tr, y_arr[:split], w_unit[:split], pen)
                loss = _weighted_log_loss(z_va, y_arr[split:], w_unit[split:], coef, bias)
                if loss < best_loss:
                    best_loss, best_penalty = loss, pen

        center, scale = x_arr.mean(axis=0), np.maximum(x_arr.std(axis=0), 0.1)
        coef, bias = _fit_logistic_irls((x_arr - center) / scale, y_arr, w_unit, best_penalty)
        return cls(weights=coef, bias=bias, center=center, scale=scale, penalty=best_penalty,
                   base_rate=base_rate, mode="learned_logistic", training_commits=n, training_positives=pos)

    def predict(self, features: np.ndarray, *, fallback_prob: float | None = None) -> float:
        if self.mode != "learned_logistic":
            return float(self.base_rate if fallback_prob is None else fallback_prob)
        z = (np.asarray(features, dtype=float) - self.center) / self.scale
        return float(sigmoid(np.array([float(z @ self.weights + self.bias)]))[0])


def auroc(labels: list[int], scores: list[float]) -> float | None:
    pos = [s for y, s in zip(labels, scores, strict=True) if y]
    neg = [s for y, s in zip(labels, scores, strict=True) if not y]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def auprc(labels: list[int], scores: list[float]) -> float | None:
    total_pos = sum(labels)
    if not total_pos or total_pos == len(labels):
        return None
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
    hits, precisions = 0, []
    for rank, idx in enumerate(order, 1):
        if labels[idx]:
            hits += 1
            precisions.append(hits / rank)
    return sum(precisions) / total_pos


def evaluate_predictions(labels: list[int], scores: list[float]) -> dict:
    n = len(labels)
    if not n:
        return {"cases": 0, "positives": 0, "brier": None, "auroc": None, "auprc": None, "top20_precision": None, "top20_lift": None}
    brier = mean((s - y) ** 2 for y, s in zip(labels, scores, strict=True))
    base = sum(labels) / n
    top_n = max(1, int(round(n * 0.2)))
    order = sorted(range(n), key=lambda i: (-scores[i], i))[:top_n]
    top_prec = sum(labels[i] for i in order) / top_n
    return {
        "cases": n,
        "positives": int(sum(labels)),
        "base_rate": round(base, 4),
        "brier": round(float(brier), 4),
        "auroc": round(val, 4) if (val := auroc(labels, scores)) is not None else None,
        "auprc": round(val, 4) if (val := auprc(labels, scores)) is not None else None,
        "top20_precision": round(top_prec, 4),
        "top20_lift": round(top_prec / base, 2) if base > 0 else None,
    }


def benchmark_outcomes(index: Index, scope: str = ".", *, through: str | None = None,
                       horizon: int = DEFAULT_HORIZON, train_fraction: float = 0.6,
                       max_cases: int = 200) -> dict:
    """Chronologically benchmark causal problem-risk predictors with strict maturity gap."""
    if not 0.2 <= train_fraction <= 0.85:
        raise ValueError("train_fraction must lie in [0.2, 0.85].")
    scope = repo_path(scope)
    mined = mine(index, scope, through, horizon=horizon)
    mature = [row for row in mined["outcomes"] if row["mature"] and row["position"] > 0 and row["touched_files"]]
    if len(mature) < 10:
        raise ValueError("Need at least 10 mature non-empty commits to benchmark problem prediction.")
    if len(mature) > max_cases:
        mature = mature[-max_cases:]

    split = max(4, min(len(mature) - 2, int(len(mature) * train_fraction)))
    test_start_pos = mature[split]["position"]
    train_rows = [row for row in mature[:split] if row["position"] + horizon <= test_start_pos]
    test_rows = mature[split:]
    if not train_rows or not test_rows:
        raise ValueError("Not enough commits across the maturity gap to split train and test.")

    tip = index.find(through)
    snap_rows = index.connection.execute(
        "SELECT position, sha, commit_record, changes, graph FROM git_advisor_snapshots "
        "WHERE position <= ? ORDER BY position",
        (tip["position"],),
    ).fetchall()
    row_by_pos = {r["position"]: r for r in snap_rows}
    all_commits = load_commit_history(index, tip["position"], scope)
    commit_cursor = 0
    history = CoChangeHistory(cutoff_position=0)
    default_ranker = HybridImpactRanker.default()

    def build_features_for(rows: list[dict]) -> tuple[np.ndarray, list[int], list[float], list[float], list[float], list[float]]:
        nonlocal commit_cursor
        xs, ys, bayes_p, churn_p, blend_p, trusts = [], [], [], [], [], []
        for item in rows:
            parent_pos = item["position"] - 1
            parent_row = row_by_pos.get(parent_pos)
            if parent_row is None:
                continue
            while commit_cursor < len(all_commits) and all_commits[commit_cursor].position <= parent_pos:
                history.advance(all_commits[commit_cursor])
                commit_cursor += 1
            graph = index.graph(parent_row, scope)
            grounded = build_candidate_pool(graph, item["subject"], history, scope=scope, pool_limit=24)
            risk_rep = causal_file_risk(mined, parent_pos)
            ranked = default_ranker.rank(grounded["candidates"], risk_rep["files"], top_k=5)
            focus = {a["path"] for a in grounded["anchors"]} | {f["path"] for f in ranked}
            gaps = sum(1 for d in graph.diagnostics if d.get("kind") in PROBLEM_DIAGNOSTICS and d.get("path") in focus)
            feat = extract_risk_features(item["subject"], grounded, ranked, risk_rep, parser_gaps=gaps)
            blended = shift_aware_risk(ranked, risk_rep)
            xs.append(feat)
            ys.append(1 if item["problem_detected"] else 0)
            bayes_p.append(blended["history_risk"])
            churn_p.append(blended["churn_risk"])
            blend_p.append(blended["blended_risk"])
            trusts.append(blended["maturity_trust"])
        return (np.stack(xs) if xs else np.zeros((0, len(RISK_FEATURE_NAMES))), ys, bayes_p, churn_p, blend_p, trusts)

    x_train, y_train, _, _, _, _ = build_features_for(train_rows)
    x_test, y_test, test_bayes, test_churn, test_blend, test_trusts = build_features_for(test_rows)

    train_base = (sum(y_train) + 0.5) / (len(y_train) + 1.0)
    risk_model = CommitRiskModel.fit(x_train, np.asarray(y_train, dtype=float))
    learned_probs = [risk_model.predict(feat, fallback_prob=b) for feat, b in zip(x_test, test_blend, strict=True)]

    return {
        "schema": VERSION,
        "scope": scope,
        "through": mined["through"],
        "horizon": horizon,
        "training_commits": len(y_train),
        "training_positives": int(sum(y_train)),
        "test_commits": len(y_test),
        "test_positives": int(sum(y_test)),
        "mean_test_maturity_trust": round(mean(test_trusts), 4) if test_trusts else None,
        "model_mode": risk_model.mode,
        "model_penalty": risk_model.penalty,
        "methods": {
            "base_rate": evaluate_predictions(y_test, [train_base] * len(y_test)),
            "churn_only": evaluate_predictions(y_test, test_churn),
            "bayesian_file_risk": evaluate_predictions(y_test, test_bayes),
            "shift_aware_blend": evaluate_predictions(y_test, test_blend),
            "learned_risk_model": evaluate_predictions(y_test, learned_probs),
        },
    }


STRUCTURAL_AXES_SCHEMA = "structural-risk-axes-v1"
SUPPORTED_AST_SUFFIXES = (".py", ".pyi", ".ipynb")
NON_CODE_SUFFIXES = frozenset({
    ".md", ".rst", ".txt", ".json", ".jsonl", ".yml", ".yaml", ".toml", ".ini",
    ".cfg", ".lock", ".csv", ".html", ".css", ".svg", ".png", ".jpg", ".jpeg",
    ".gif", ".webp", ".ico",
})


def _bounded_structural_walk(graph, frontier: set[str], outgoing: bool, *, max_hops: int,
                             node_limit: int, reverse_allowed: bool = False):
    """BFS over non-CONTAINS edges with explicit max-hops / node-limit truncation accounting."""
    adjacency: dict[str, list[str]] = {}
    for edge in graph.edges.values():
        if edge.relation == "CONTAINS":
            continue
        if edge.source not in graph.nodes or edge.target not in graph.nodes:
            continue
        if outgoing:
            adjacency.setdefault(edge.source, []).append(edge.target)
        else:
            adjacency.setdefault(edge.target, []).append(edge.source)
    visited: set[str] = set(frontier)
    frontier_now = set(frontier)
    reason: str | None = None
    depth = 0
    while frontier_now and depth < max_hops:
        next_frontier: set[str] = set()
        for key in sorted(frontier_now):
            for other in sorted(adjacency.get(key, ())):
                if other not in visited:
                    next_frontier.add(other)
        depth += 1
        if len(visited) + len(next_frontier) > node_limit:
            reason = "node_limit"
            next_frontier = {key for key in sorted(next_frontier)[: max(0, node_limit - len(visited))]}
            visited.update(next_frontier)
            break
        visited.update(next_frontier)
        frontier_now = next_frontier
    if reason is None and frontier_now and depth >= max_hops:
        reason = "max_hops"
    return visited, depth, reason


def structural_risk_axes(index: Index, changed_files: tuple[str, ...] | list[str], *, revision: str | None = None,
                         scope: str = ".", max_hops: int = 3, node_limit: int = 2000) -> dict:
    """Compute upstream/downstream structural risk axes, recording unused/incomplete axes explicitly."""
    from git_advisor.core.index import Index as _Index  # noqa: F401

    changed = tuple(sorted({str(path).replace("\\", "/").strip("/") for path in changed_files if str(path).strip()}))
    base = index.find(revision)
    scope_norm = repo_path(scope)
    graph = index.graph(base, None if scope_norm == "." else scope_norm)
    changed_set = set(changed)
    changed_nodes = {key for key, node in graph.nodes.items() if node.path in changed_set}
    unsupported = sorted(
        path for path in changed
        if Path(path).suffix.lower() not in SUPPORTED_AST_SUFFIXES
        and Path(path).suffix.lower() not in NON_CODE_SUFFIXES
    )
    unused_axes: list[dict] = []
    if unsupported:
        for axis in ("upstream", "downstream"):
            unused_axes.append({
                "axis": axis, "reason": "unsupported_language",
                "files": unsupported, "detail": "No AST extractor for this file extension; structural risk may be understated.",
            })
    axes: dict[str, dict] = {}
    for axis, outgoing in (("upstream", False), ("downstream", True)):
        if changed_nodes:
            visited, depth, reason = _bounded_structural_walk(
                graph, changed_nodes, outgoing, max_hops=max_hops, node_limit=node_limit,
            )
            files = sorted({graph.nodes[key].path for key in visited
                            if key in graph.nodes and graph.nodes[key].path not in changed_set})
        else:
            depth = 0
            reason = "unsupported_language" if unsupported else None
            files = []
        if reason and reason != "unsupported_language":
            unused_axes.append({"axis": axis, "reason": reason,
                                "detail": f"Walk stopped early ({reason}); structural risk is a lower bound."})
        denominator = max(1.0, 5.0 * max(1, len(changed)))
        risk_value = round(min(1.0, len(files) / denominator), 4)
        axes[axis] = {
            "risk": risk_value,
            "affected_files": files,
            "file_count": len(files),
            "hops": depth,
            "truncated": reason in {"max_hops", "node_limit"},
            "reason": reason,
        }
    valid_risks = [axes[axis]["risk"] for axis in ("upstream", "downstream")
                   if axes[axis]["reason"] != "unsupported_language"]
    overall = round(sum(valid_risks) / len(valid_risks), 4) if valid_risks else 0.0
    incomplete = bool(unused_axes) or any(axes[axis]["truncated"] for axis in ("upstream", "downstream"))
    return {
        "schema": STRUCTURAL_AXES_SCHEMA,
        "base_sha": base["sha"],
        "changed_files": list(changed),
        "upstream": axes["upstream"],
        "downstream": axes["downstream"],
        "overall_risk": overall,
        "incomplete_walk": incomplete,
        "unused_axes": unused_axes,
    }
