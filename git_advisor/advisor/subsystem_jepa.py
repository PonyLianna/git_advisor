"""Stage 5: Subsystem-Scoped JEPA Architectural Shock Tracker for Risk Calibration & Test Selection.

Maintains per-subsystem latent state vectors `z_t^(m)` in a frozen 128-256D aligned space
so parallel development across unrelated directories in large monorepos does not wash out
a single global state vector.

Dynamics per subsystem `m`:
  1. Predict next subsystem state from prior state + action/intent:
       z_hat_t^(m) = normalize(z_{t-1}^(m) + W_z z_{t-1}^(m) + W_a a_t)
  2. Measure architectural shock after observing the commit:
       ||eps_t^(m)|| = ||z_obs_t^(m) - z_hat_t^(m)||_2
  3. Apply drift-controlled state update (with tuned damping alpha in (0, 1]):
       z_t^(m) = normalize((1 - alpha) * z_hat_t^(m) + alpha * z_obs_t^(m))
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from math import log1p
from pathlib import Path

import numpy as np

from git_advisor.advisor.space_bridge import SpaceBridge, _l2_normalize, encode_file_structural, encode_intent_hashed


SCHEMA = "subsystem-jepa-shock-v1"
ALPHA_GRID = (0.15, 0.30, 0.50, 0.70, 0.85)


def subsystem_key(path: str, *, depth: int = 3) -> str:
    """Partition repository paths into coherent module/directory clusters."""
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    if len(parts) <= 1:
        return "."
    dirs = parts[:-1]
    return "/".join(dirs[:depth])


@dataclass(frozen=True)
class SubsystemShockReport:
    subsystems: tuple[str, ...]
    max_shock: float
    mean_shock: float
    shock_zscore: float
    novel_subsystems: int
    subsystem_count: int
    pre_change_displacement: float


class SubsystemJepaPredictor:
    """Lightweight regularized residual predictor P_phi(z_{t-1}^(m), a_t) -> z_hat_t^(m)."""

    def __init__(self, dim: int = 128, *, wz: np.ndarray | None = None, wa: np.ndarray | None = None):
        self.dim = dim
        self.wz = wz if wz is not None else np.zeros((dim, dim), dtype=np.float64)
        self.wa = wa if wa is not None else np.zeros((dim, dim), dtype=np.float64)

    def predict(self, z_prev: np.ndarray, a_vec: np.ndarray) -> np.ndarray:
        delta = z_prev @ self.wz + a_vec @ self.wa
        return _l2_normalize(z_prev + delta)

    @classmethod
    def fit(cls, z_prevs: np.ndarray, a_vecs: np.ndarray, z_nexts: np.ndarray,
            *, penalty: float = 5.0) -> SubsystemJepaPredictor:
        """Fit residual dynamics (z_next - z_prev) ~ [z_prev, a_vec] W via closed-form ridge."""
        if len(z_prevs) < 8:
            dim = z_prevs.shape[1] if z_prevs.ndim == 2 and z_prevs.shape[1] else 128
            return cls(dim=dim)
        d = z_prevs.shape[1]
        x = np.hstack([z_prevs, a_vecs])  # (N, 2d)
        target_delta = z_nexts - z_prevs   # (N, d)
        gram = x.T @ x + penalty * np.eye(2 * d, dtype=np.float64)
        w = np.linalg.solve(gram, x.T @ target_delta)
        return cls(dim=d, wz=w[:d, :].copy(), wa=w[d:, :].copy())


class SubsystemJepaTracker:
    """Online drift-controlled state tracker scoped by subsystem (or global control when scoped=False)."""

    def __init__(self, *, dim: int = 128, alpha: float = 0.50, subsystem_depth: int = 3,
                 scoped: bool = True, bridge: SpaceBridge | None = None,
                 predictor: SubsystemJepaPredictor | None = None,
                 raw_dim: int = 384, shock_window: int = 40):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1].")
        self.bridge = bridge
        self.raw_dim = bridge.wx.shape[0] if bridge is not None else raw_dim
        self.dim = bridge.wx.shape[1] if bridge is not None else dim
        self.alpha = float(alpha)
        self.subsystem_depth = subsystem_depth
        self.scoped = scoped
        self.predictor = predictor or SubsystemJepaPredictor(dim=self.dim)
        self.states: dict[str, np.ndarray] = {}
        self.counts: dict[str, int] = defaultdict(int)
        self.shock_history: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=shock_window))
        self.global_shocks: deque[float] = deque(maxlen=200)

    def _encode_action(self, intent: str) -> np.ndarray:
        raw = encode_intent_hashed(intent, dim=self.raw_dim)
        if self.bridge is not None:
            return self.bridge.project_x(raw.reshape(1, -1))[0]
        return _l2_normalize(raw[:self.dim])

    def _encode_subsystem_obs(self, files: list[str] | tuple[str, ...]) -> np.ndarray:
        if not files:
            return np.zeros(self.dim, dtype=np.float64)
        vecs = np.stack([encode_file_structural(f, dim=self.raw_dim) for f in files])
        if self.bridge is not None:
            proj = self.bridge.project_y(vecs)
            return _l2_normalize(proj.mean(axis=0))
        return _l2_normalize(vecs[:, :self.dim].mean(axis=0))

    def _group_files(self, files: list[str] | tuple[str, ...]) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for f in files:
            key = subsystem_key(f, depth=self.subsystem_depth) if self.scoped else "__global__"
            groups[key].append(f)
        return dict(groups)

    def predict_pre_change_shock(self, intent: str, candidate_files: list[str] | tuple[str, ...]) -> dict:
        """Estimate pre-change architectural displacement before observing actual edited files."""
        a_vec = self._encode_action(intent)
        groups = self._group_files(candidate_files)
        disps: list[float] = []
        novel = 0
        for sub, _files in groups.items():
            prev = self.states.get(sub)
            if prev is None:
                novel += 1
                disps.append(1.0)
            else:
                z_hat = self.predictor.predict(prev, a_vec)
                disps.append(float(np.linalg.norm(z_hat - prev)))
        return {
            "max_pre_displacement": round(max(disps, default=0.0), 4),
            "mean_pre_displacement": round(float(np.mean(disps)) if disps else 0.0, 4),
            "novel_subsystems": novel,
            "subsystem_count": len(groups),
        }

    def observe_commit(self, intent: str, touched_files: list[str] | tuple[str, ...],
                       *, collect_transitions: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None) -> SubsystemShockReport:
        """Strictly causal predict -> measure shock ||eps_t^(m)|| -> drift-damped update."""
        a_vec = self._encode_action(intent)
        groups = self._group_files(touched_files)
        if not groups:
            return SubsystemShockReport((), 0.0, 0.0, 0.0, 0, 0, 0.0)

        shocks: list[float] = []
        zscores: list[float] = []
        pre_disps: list[float] = []
        novel = 0

        for sub, sub_files in groups.items():
            z_obs = self._encode_subsystem_obs(sub_files)
            prev = self.states.get(sub)
            if prev is None:
                novel += 1
                # First observation in this subsystem: shock is baseline 1.0 (unit sphere radius)
                z_hat = a_vec if float(np.linalg.norm(a_vec)) > 0 else z_obs
                eps = float(np.linalg.norm(z_obs - z_hat))
                pre_disp = 1.0
                z_new = z_obs
            else:
                z_hat = self.predictor.predict(prev, a_vec)
                eps = float(np.linalg.norm(z_obs - z_hat))
                pre_disp = float(np.linalg.norm(z_hat - prev))
                if collect_transitions is not None:
                    collect_transitions.append((prev.copy(), a_vec.copy(), z_obs.copy()))
                z_new = _l2_normalize((1.0 - self.alpha) * z_hat + self.alpha * z_obs)

            hist = self.shock_history[sub]
            ref = list(hist) if len(hist) >= 3 else list(self.global_shocks)
            if len(ref) >= 3:
                mu = float(np.mean(ref))
                sd = max(float(np.std(ref)), 0.05)
                zscore = (eps - mu) / sd
            else:
                zscore = 0.0

            shocks.append(eps)
            zscores.append(zscore)
            pre_disps.append(pre_disp)

            # Commit updated state strictly AFTER measuring shock
            self.states[sub] = z_new
            self.counts[sub] += 1
            hist.append(eps)
            self.global_shocks.append(eps)

        return SubsystemShockReport(
            subsystems=tuple(sorted(groups)),
            max_shock=round(max(shocks), 5),
            mean_shock=round(float(np.mean(shocks)), 5),
            shock_zscore=round(max(zscores), 4),
            novel_subsystems=novel,
            subsystem_count=len(groups),
            pre_change_displacement=round(max(pre_disps), 5),
        )


def shock_feature_vector(report: SubsystemShockReport) -> np.ndarray:
    """5 compact auxiliary features for CommitRiskModel, LogCQRHurdle, and select-tests."""
    return np.array([
        report.max_shock,
        report.mean_shock,
        float(np.clip(report.shock_zscore, -3.0, 5.0)),
        log1p(report.novel_subsystems),
        report.pre_change_displacement,
    ], dtype=np.float64)


def adaptive_test_budget(shock_zscore: float, *, low_k: int = 2, default_k: int = 5,
                         high_k: int = 8, low_thresh: float = -0.35, high_thresh: float = 0.85) -> int:
    """Shock-adaptive test execution budget: trim low-shock routine edits, expand high-shock changes."""
    if shock_zscore >= high_thresh:
        return high_k
    if shock_zscore <= low_thresh:
        return low_k
    return default_k
