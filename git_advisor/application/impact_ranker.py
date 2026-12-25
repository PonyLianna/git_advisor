"""Portable pure-NumPy hybrid reranker for affected/collateral files."""

from dataclasses import dataclass
from math import log1p

import numpy as np


FEATURE_NAMES = (
    "bm25_norm",
    "history_score",
    "history_rrf",
    "cochange_score",
    "cochange_rrf",
    "inv_undirected_hops",
    "inv_dependent_hops",
    "inv_dependency_hops",
    "same_package",
    "shared_prefix_ratio",
    "log_in_degree",
    "log_out_degree",
    "log_symbol_count",
    "is_test",
    "is_doc_or_config",
    "log_recent_churn",
    "causal_risk_score",
    "source_count_norm",
)

DEFAULT_WEIGHTS = np.array([
    1.6, 2.4, 1.2, 2.0, 1.0, 0.8, 1.1, 0.9, 0.5, 0.4,
    0.1, 0.1, 0.05, 0.15, -0.25, 0.35, 0.2, 0.9,
], dtype=float)
DEFAULT_BIAS = -2.2
PENALTY_GRID = (0.05, 0.25, 1.0, 5.0, 25.0)


def _inv_hops(value: int | None) -> float:
    return 1.0 / (1.0 + value) if value is not None else 0.0


def _rrf(rank: int | None) -> float:
    return 1.0 / (1.0 + rank) if rank is not None else 0.0


def candidate_features(candidate: dict, file_risk: dict[str, dict] | None = None) -> np.ndarray:
    risk_info = (file_risk or {}).get(candidate["path"], {})
    role = candidate.get("role", "file")
    return np.array([
        float(candidate.get("bm25_norm", 0.0)),
        float(candidate.get("history_score", 0.0)),
        _rrf(candidate.get("history_rank")),
        float(candidate.get("cochange_score", 0.0)),
        _rrf(candidate.get("cochange_rank")),
        _inv_hops(candidate.get("undirected_hops")),
        _inv_hops(candidate.get("dependent_hops")),
        _inv_hops(candidate.get("dependency_hops")),
        1.0 if candidate.get("same_package") else 0.0,
        float(candidate.get("shared_prefix_ratio", 0.0)),
        log1p(max(0, int(candidate.get("in_degree", 0)))) / 4.0,
        log1p(max(0, int(candidate.get("out_degree", 0)))) / 4.0,
        log1p(max(0, int(candidate.get("symbol_count", 0)))) / 5.0,
        1.0 if role == "test" else 0.0,
        1.0 if role in {"documentation", "configuration"} else 0.0,
        log1p(max(0.0, float(risk_info.get("recent_churn", 0.0)))) / 4.0,
        float(risk_info.get("risk_score", 0.0)),
        min(1.0, len(candidate.get("sources", ())) / 5.0),
    ], dtype=float)


def feature_matrix(candidates: list[dict], file_risk: dict[str, dict] | None = None) -> np.ndarray:
    if not candidates:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=float)
    return np.stack([candidate_features(item, file_risk) for item in candidates])


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def _fit_logistic_irls(x: np.ndarray, y: np.ndarray, sample_weights: np.ndarray,
                       penalty: float, *, max_iter: int = 25) -> tuple[np.ndarray, float]:
    n, d = x.shape
    design = np.column_stack((np.ones(n, dtype=float), x))
    theta = np.zeros(d + 1, dtype=float)
    reg = np.eye(d + 1, dtype=float) * penalty
    reg[0, 0] = 1e-6

    w = sample_weights / max(float(sample_weights.sum()), 1e-12) * n
    for _ in range(max_iter):
        probs = sigmoid(design @ theta)
        grad = design.T @ (w * (probs - y)) + reg @ theta
        hess_diag = np.maximum(probs * (1.0 - probs), 1e-6) * w
        hess = (design.T * hess_diag) @ design + reg
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        theta -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return theta[1:], float(theta[0])


def _weighted_log_loss(x: np.ndarray, y: np.ndarray, sample_weights: np.ndarray,
                       weights: np.ndarray, bias: float) -> float:
    probs = np.clip(sigmoid(x @ weights + bias), 1e-7, 1.0 - 1e-7)
    losses = -(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs))
    return float(np.sum(losses * sample_weights) / max(float(sample_weights.sum()), 1e-12))


@dataclass(frozen=True)
class HybridImpactRanker:
    weights: np.ndarray
    bias: float
    center: np.ndarray
    scale: np.ndarray
    penalty: float
    mode: str
    training_queries: int

    @classmethod
    def default(cls) -> "HybridImpactRanker":
        return cls(
            weights=DEFAULT_WEIGHTS.copy(), bias=DEFAULT_BIAS,
            center=np.zeros(len(FEATURE_NAMES), dtype=float),
            scale=np.ones(len(FEATURE_NAMES), dtype=float),
            penalty=1.0, mode="heuristic_prior", training_queries=0,
        )

    @classmethod
    def fit(cls, query_examples: list[tuple[np.ndarray, np.ndarray]], *,
            penalties: tuple[float, ...] = PENALTY_GRID,
            min_positive_queries: int = 4) -> "HybridImpactRanker":
        valid = [(x, y) for x, y in query_examples if len(x) and len(x) == len(y)]
        if sum(bool(np.any(y > 0)) for _, y in valid) < min_positive_queries or len(valid) < 6:
            return cls.default()

        def assemble(rows: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xs, ys, ws = [], [], []
            for x, y in rows:
                y_bin = (np.asarray(y, dtype=float) > 0).astype(float)
                pos, neg = float(y_bin.sum()), float(len(y_bin) - y_bin.sum())
                w = np.where(y_bin > 0, 0.5 / pos, 0.5 / neg) if pos > 0 and neg > 0 else np.full(len(y_bin), 1.0 / len(y_bin))
                xs.append(np.asarray(x, dtype=float))
                ys.append(y_bin)
                ws.append(w)
            return np.vstack(xs), np.concatenate(ys), np.concatenate(ws)

        split = max(1, int(len(valid) * 0.75))
        train_rows, val_rows = valid[:split], valid[split:]
        best_penalty = 1.0
        if any(np.any(y > 0) for _, y in val_rows) and len(val_rows) >= 2:
            x_tr, y_tr, w_tr = assemble(train_rows)
            x_va, y_va, w_va = assemble(val_rows)
            center, scale = x_tr.mean(axis=0), np.maximum(x_tr.std(axis=0), 0.1)
            z_tr, z_va = (x_tr - center) / scale, (x_va - center) / scale
            best_loss = float("inf")
            for pen in penalties:
                coef, bias = _fit_logistic_irls(z_tr, y_tr, w_tr, pen)
                loss = _weighted_log_loss(z_va, y_va, w_va, coef, bias)
                if loss < best_loss:
                    best_loss, best_penalty = loss, pen

        x_all, y_all, w_all = assemble(valid)
        center, scale = x_all.mean(axis=0), np.maximum(x_all.std(axis=0), 0.1)
        coef, bias = _fit_logistic_irls((x_all - center) / scale, y_all, w_all, best_penalty)
        return cls(weights=coef, bias=bias, center=center, scale=scale, penalty=best_penalty,
                   mode="learned_logistic", training_queries=len(valid))

    @classmethod
    def fit_guarded(cls, query_examples: list[tuple[np.ndarray, np.ndarray]], *,
                    previous: "HybridImpactRanker | None" = None,
                    anchor_queries: list[tuple[np.ndarray, np.ndarray]] | None = None,
                    top_k: int = 5, max_recall_drop: float = 0.0,
                    residual_slack: float = 0.05) -> tuple["HybridImpactRanker", dict]:
        """Fit a candidate ranker and promote it only if it passes ``retention_gate`` on anchors."""
        from git_advisor.application.ood_geometry import retention_gate

        candidate = cls.fit(query_examples)
        if previous is None:
            return candidate, {"accepted": True, "reason": "initial_fit"}
        anchors = anchor_queries if anchor_queries is not None else query_examples[: max(4, len(query_examples) // 3)]
        gate = retention_gate(
            previous, candidate, anchors,
            top_k=top_k, max_recall_drop=max_recall_drop, residual_slack=residual_slack,
        )
        return (candidate if gate["accepted"] else previous), gate

    def predict_probabilities(self, x: np.ndarray) -> np.ndarray:
        if not len(x):
            return np.zeros(0, dtype=float)
        return sigmoid(((x - self.center) / self.scale) @ self.weights + self.bias)

    def rank(self, candidates: list[dict], file_risk: dict[str, dict] | None = None, *,
             top_k: int = 5) -> list[dict]:
        if not candidates:
            return []
        probs = self.predict_probabilities(feature_matrix(candidates, file_risk))
        scored = [
            item | {"probability": round(prob, 4), "score": round(prob, 4),
                    "historical_risk": (file_risk or {}).get(item["path"])}
            for item, prob in zip(candidates, probs.tolist(), strict=True)
        ]
        scored.sort(key=lambda row: (-row["probability"], -row["history_score"], -row["bm25_norm"], row["path"]))
        return scored[:top_k]


def fit_optional_gbdt(query_examples: list[tuple[np.ndarray, np.ndarray]]):
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ModuleNotFoundError:
        return None
    valid = [(x, y) for x, y in query_examples if len(x) and len(x) == len(y)]
    if sum(bool(np.any(y > 0)) for _, y in valid) < 4:
        return None
    xs, ys, ws = [], [], []
    for x, y in valid:
        y_bin = (np.asarray(y, dtype=float) > 0).astype(int)
        pos, neg = int(y_bin.sum()), len(y_bin) - int(y_bin.sum())
        w = np.where(y_bin > 0, 0.5 / pos, 0.5 / neg) if pos and neg else np.full(len(y_bin), 1.0 / len(y_bin))
        xs.append(np.asarray(x, dtype=float))
        ys.append(y_bin)
        ws.append(w)
    model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=80, random_state=11)
    model.fit(np.vstack(xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
    return model
