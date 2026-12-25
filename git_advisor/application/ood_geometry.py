"""Pure-NumPy epistemic novelty (OnlineRidge EIG), conformal OOD abstention, and retention gate.

All math runs in float64 on CPU with zero GPU or extra dependencies:
- ``OnlineRidge`` — incremental Sherman-Morrison covariance inverse and closed-form
  epistemic information gain ``EIG(x) = 0.5 * log1p(x^T Sigma x / sigma2)`` plus exact
  leave-one-out anchor downdates (``loo_anchor_eigs``);
- ``GeometryConformalAbstain`` — shrinkage-regularized Mahalanobis distance with a
  finite-sample conformal quantile for OOD abstention;
- ``retention_gate`` — protects online ranker updates against anchor-set regression.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class OnlineRidge:
    """Incremental float64 Sherman-Morrison precision covariance for epistemic novelty."""

    def __init__(self, dim: int, *, lam: float = 1.0, sigma2: float = 1.0):
        if dim < 1:
            raise ValueError("dim must be >= 1")
        if lam <= 0.0 or sigma2 <= 0.0:
            raise ValueError("lam and sigma2 must be > 0")
        self.dim = int(dim)
        self.lam = float(lam)
        self.sigma2 = float(sigma2)
        self.sigma = np.eye(self.dim, dtype=np.float64) / self.lam
        self.count = 0

    def update(self, x: np.ndarray) -> float:
        """Rank-1 Sherman-Morrison update: Sigma <- Sigma - (S x x^T S) / (1 + x^T S x)."""
        v = np.asarray(x, dtype=np.float64).ravel()
        if v.shape[0] != self.dim:
            raise ValueError(f"Expected vector of length {self.dim}, got {v.shape[0]}")
        sv = self.sigma @ v
        quad = float(v @ sv)
        denom = 1.0 + max(quad, 0.0)
        self.sigma = self.sigma - np.outer(sv, sv) / denom
        self.count += 1
        return self.eig(v)

    def fit(self, matrix: np.ndarray) -> "OnlineRidge":
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        for row in arr:
            self.update(row)
        return self

    def eig(self, x: np.ndarray) -> float:
        """Closed-form epistemic information gain 0.5 * log(1 + x^T Sigma x / sigma2)."""
        v = np.asarray(x, dtype=np.float64).ravel()
        quad = max(0.0, float(v @ (self.sigma @ v)))
        return 0.5 * math.log1p(quad / self.sigma2)

    def loo_anchor_eigs(self, anchors: np.ndarray) -> np.ndarray:
        """Out-of-sample EIG for each anchor via exact rank-1 Sherman-Morrison downdate.

        If ``Sigma = (lam I + X^T X)^{-1}``, removing row ``x_i`` gives
        ``Sigma_{-i} = Sigma + (S x_i x_i^T S) / (1 - x_i^T S x_i)``,
        so ``x_i^T Sigma_{-i} x_i = q / (1 - q)`` where ``q = x_i^T Sigma x_i``.
        """
        arr = np.asarray(anchors, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        out = np.zeros(arr.shape[0], dtype=np.float64)
        for i, row in enumerate(arr):
            q = float(row @ (self.sigma @ row))
            q_clamped = min(max(q, 0.0), 1.0 - 1e-9)
            loo_quad = q_clamped / (1.0 - q_clamped)
            out[i] = 0.5 * math.log1p(loo_quad / self.sigma2)
        return out


class GeometryConformalAbstain:
    """Regularized Mahalanobis + finite-sample conformal quantile OOD detector."""

    def __init__(self, *, alpha: float = 0.10, shrinkage: float = 0.15, ridge_lam: float = 1.0):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.shrinkage = float(np.clip(shrinkage, 1e-4, 1.0))
        self.ridge_lam = float(ridge_lam)
        self.mean: np.ndarray | None = None
        self.inv_cov: np.ndarray | None = None
        self.ridge: OnlineRidge | None = None
        self.threshold: float = float("inf")
        self.eig_threshold: float = float("inf")
        self.n_fit: int = 0

    @property
    def calibrated(self) -> bool:
        return self.n_fit >= max(6, math.ceil(1.0 / self.alpha))

    def fit(self, matrix: np.ndarray) -> "GeometryConformalAbstain":
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 3:
            return self
        n, d = arr.shape
        self.n_fit = n
        self.mean = arr.mean(axis=0)
        centered = arr - self.mean
        cov = (centered.T @ centered) / max(1, n - 1)
        avg_var = max(float(np.trace(cov)) / d, 1e-4)
        reg = (1.0 - self.shrinkage) * cov + self.shrinkage * avg_var * np.eye(d, dtype=np.float64)
        self.inv_cov = np.linalg.pinv(reg)

        self.ridge = OnlineRidge(d, lam=self.ridge_lam).fit(centered)
        loo_eigs = self.ridge.loo_anchor_eigs(centered)

        # Finite-sample conformal quantile over LOO-scaled Mahalanobis distances
        dists = np.array([self._mahalanobis(row) for row in arr], dtype=np.float64)
        k = min(n - 1, max(0, math.ceil((n + 1) * (1.0 - self.alpha)) - 1))
        self.threshold = float(np.sort(dists)[k])
        self.eig_threshold = float(np.sort(loo_eigs)[k])
        return self

    def _mahalanobis(self, x: np.ndarray) -> float:
        assert self.mean is not None and self.inv_cov is not None
        diff = np.asarray(x, dtype=np.float64).ravel() - self.mean
        quad = max(0.0, float(diff @ (self.inv_cov @ diff)))
        return math.sqrt(quad)

    def score(self, x: np.ndarray) -> dict[str, Any]:
        if self.mean is None or self.inv_cov is None or self.ridge is None:
            return {
                "calibrated": False,
                "is_ood": False,
                "distance": 0.0,
                "threshold": None,
                "eig": 0.0,
                "eig_threshold": None,
                "alpha": self.alpha,
            }
        v = np.asarray(x, dtype=np.float64).ravel()
        dist = self._mahalanobis(v)
        eig_val = self.ridge.eig(v - self.mean)
        is_ood = bool(
            self.calibrated
            and (dist > self.threshold + 1e-9 or eig_val > self.eig_threshold + 1e-9)
        )
        return {
            "calibrated": self.calibrated,
            "is_ood": is_ood,
            "distance": round(dist, 4),
            "threshold": round(self.threshold, 4),
            "eig": round(eig_val, 4),
            "eig_threshold": round(self.eig_threshold, 4),
            "alpha": self.alpha,
        }


def _anchor_metrics(ranker: Any, anchor_queries: list[tuple[np.ndarray, np.ndarray]], *, top_k: int) -> tuple[float, float]:
    recalls: list[float] = []
    losses: list[float] = []
    for x, y in anchor_queries:
        y_bin = (np.asarray(y, dtype=float) > 0).astype(float)
        if not len(y_bin) or not np.any(y_bin > 0):
            continue
        probs = np.clip(np.asarray(ranker.predict_probabilities(x), dtype=float), 1e-7, 1.0 - 1e-7)
        order = np.argsort(-probs)[:top_k]
        recalls.append(float(y_bin[order].sum()) / float(y_bin.sum()))
        losses.append(float(-np.mean(y_bin * np.log(probs) + (1.0 - y_bin) * np.log(1.0 - probs))))
    if not recalls:
        return 0.0, 0.0
    return float(np.mean(recalls)), float(np.mean(losses))


def retention_gate(
    old_ranker: Any,
    new_ranker: Any,
    anchor_queries: list[tuple[np.ndarray, np.ndarray]],
    *,
    top_k: int = 5,
    max_recall_drop: float = 0.0,
    residual_slack: float = 0.05,
) -> dict[str, Any]:
    """Accept an updated ranker only if anchor recall@k does not drop and log-loss stays bounded."""
    if not anchor_queries:
        return {
            "accepted": True,
            "reason": "no_anchors",
            "old_recall": None,
            "new_recall": None,
            "old_loss": None,
            "new_loss": None,
        }
    old_rec, old_loss = _anchor_metrics(old_ranker, anchor_queries, top_k=top_k)
    new_rec, new_loss = _anchor_metrics(new_ranker, anchor_queries, top_k=top_k)
    reasons: list[str] = []
    if new_rec + 1e-9 < old_rec - max_recall_drop:
        reasons.append(f"recall_drop:{old_rec:.4f}->{new_rec:.4f}")
    if new_loss > old_loss + residual_slack:
        reasons.append(f"loss_regression:{old_loss:.4f}->{new_loss:.4f}")
    accepted = not reasons
    return {
        "accepted": accepted,
        "reason": "ok" if accepted else "; ".join(reasons),
        "old_recall": round(old_rec, 4),
        "new_recall": round(new_rec, 4),
        "old_loss": round(old_loss, 4),
        "new_loss": round(new_loss, 4),
    }
