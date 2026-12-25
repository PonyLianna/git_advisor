"""Log-space Conformalized Quantile Regression (CQR), Adaptive Conformal Inference (ACI), and OOD abstention."""

from collections import deque
from math import ceil, expm1, floor, log1p

import numpy as np

from git_advisor.core.hurdle import INTERVAL_LEVEL, MIN_CALIBRATION, NEIGHBORS, TextHistory, nearest


VERSION = "log-cqr-aci-v1"
DEFAULT_ACI_GAMMA = 0.03
DEFAULT_ROLLING_WINDOW = 48


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if not len(values):
        return 0.0
    q = float(np.clip(q, 0.0, 1.0))
    order = np.argsort(values, kind="stable")
    sorted_vals, sorted_w = values[order], weights[order]
    total = float(sorted_w.sum())
    if total <= 0:
        return float(np.quantile(sorted_vals, q))
    cdf = np.cumsum(sorted_w) / total
    cdf[-1] = 1.0
    return float(sorted_vals[min(int(np.searchsorted(cdf, q)), len(sorted_vals) - 1)])


def _conformal_quantile(scores: list[float] | np.ndarray, alpha: float) -> float:
    arr = np.sort(np.asarray(scores, dtype=float))
    if not len(arr):
        return 0.0
    rank = min(len(arr), max(1, ceil((len(arr) + 1) * float(np.clip(1.0 - alpha, 0.0, 1.0)))))
    return float(arr[rank - 1])


class LogCQRHurdle:
    """Two-stage movement hurdle with multiplicative (log-space) CQR intervals and online ACI."""

    def __init__(self, subjects: list[str], totals: np.ndarray, *,
                 level: float = INTERVAL_LEVEL, aci_gamma: float = DEFAULT_ACI_GAMMA,
                 rolling_window: int = DEFAULT_ROLLING_WINDOW):
        if not 0.5 <= level < 1.0:
            raise ValueError("Interval level must lie in [0.5, 1.0).")
        self.text = TextHistory(subjects)
        self.totals = np.asarray(totals, dtype=float).ravel()
        self.moving = np.flatnonzero(self.totals > 0)
        if not len(self.moving):
            raise ValueError("Calibration requires at least one earlier graph-moving transition.")
        self.log_sizes = np.log1p(self.totals[self.moving])
        self.max_log = float(self.log_sizes.max())
        self.median_mover_size = float(np.median(self.totals[self.moving]))
        self.prior = (1.0 + len(self.moving)) / (2.0 + len(self.totals))
        self.gate_weight = 1.0
        self.level = level
        self.target_alpha = 1.0 - level
        self.alpha_t = self.target_alpha
        self.aci_gamma = aci_gamma
        self.gate_cases = self.interval_cases = 0
        self.conformity_scores: deque[float] = deque(maxlen=rolling_window)
        self.mover_conformity_scores: deque[float] = deque(maxlen=rolling_window)

    def raw_gate(self, similarities: list[float], ranked: list[int]) -> float:
        matches = ranked[:NEIGHBORS]
        return (self.prior + sum(similarities[i] for i in matches if self.totals[i] > 0)) / (
            1.0 + sum(similarities[i] for i in matches))

    def _raw_log_quantiles(self, intent: str) -> dict:
        similarities = self.text.similarities(intent)
        ranked = nearest(similarities)
        raw = self.raw_gate(similarities, ranked)
        probability = float(np.clip(self.prior + self.gate_weight * (raw - self.prior), 1e-4, 1.0 - 1e-4))
        impact_refs = [i for i in ranked if self.totals[i] > 0][:NEIGHBORS]

        prior_mass = 0.15 if impact_refs else 1.0
        weights = np.full(len(self.moving), prior_mass / len(self.moving), dtype=float)
        for i in impact_refs:
            weights[np.searchsorted(self.moving, i)] += similarities[i]
        weights /= weights.sum()

        def unconditional_log_q(q_prob: float) -> float:
            cond = (q_prob - (1.0 - probability)) / probability
            return _weighted_quantile(self.log_sizes, weights, min(1.0, cond)) if cond > 0.0 else 0.0

        tail = self.target_alpha / 2.0
        return {
            "probability": probability,
            "raw_probability": raw,
            "max_similarity": similarities[ranked[0]] if ranked else 0.0,
            "raw_log_lo": unconditional_log_q(tail),
            "raw_log_hi": unconditional_log_q(1.0 - tail),
            "raw_log_median": unconditional_log_q(0.5),
            "cond_log_median": _weighted_quantile(self.log_sizes, weights, 0.5),
            "movement_refs": ranked[:NEIGHBORS],
            "impact_refs": impact_refs,
        }

    def predict(self, intent: str) -> dict:
        raw = self._raw_log_quantiles(intent)
        q_log = _conformal_quantile(self.conformity_scores, self.alpha_t) if self.conformity_scores else 0.0
        lo_log = max(0.0, raw["raw_log_lo"] - q_log)
        hi_log = min(log1p(1_000_000.0), max(lo_log, raw["raw_log_hi"] + q_log))
        lo_int = max(0, int(floor(expm1(lo_log))))
        hi_int = max(lo_int, int(ceil(expm1(hi_log))))
        return {
            "schema": VERSION,
            "movement_probability": round(raw["probability"], 4),
            "raw_movement_probability": round(raw["raw_probability"], 4),
            "max_neighbor_similarity": round(raw["max_similarity"], 4),
            "size_point_estimate": max(0, int(round(expm1(raw["raw_log_median"])))),
            "size_if_moving": max(1, int(round(expm1(raw["cond_log_median"])))),
            "raw_size_interval": [max(0, int(floor(expm1(raw["raw_log_lo"])))), max(0, int(ceil(expm1(raw["raw_log_hi"]))))],
            "size_interval": [lo_int, hi_int],
            "interval_level": self.level,
            "effective_alpha": round(self.alpha_t, 4),
            "log_conformal_margin": round(q_log, 4),
            "fit_cases": int(len(self.totals)),
            "fit_movers": int(len(self.moving)),
            "gate_calibration_cases": self.gate_cases,
            "interval_calibration_cases": self.interval_cases,
            "movement_reference_positions": raw["movement_refs"],
            "impact_reference_positions": raw["impact_refs"],
        }

    def update_online(self, intent: str, observed_total: float) -> dict:
        pred = self.predict(intent)
        raw = self._raw_log_quantiles(intent)
        y_log = log1p(max(0.0, float(observed_total)))
        score = max(raw["raw_log_lo"] - y_log, y_log - raw["raw_log_hi"])
        lo, hi = pred["size_interval"]
        covered = lo <= observed_total <= hi
        self.alpha_t = float(np.clip(self.alpha_t + self.aci_gamma * (self.target_alpha - (0.0 if covered else 1.0)), 0.005, 0.5))
        self.max_log = max(self.max_log, y_log)
        self.conformity_scores.append(float(score))
        if observed_total > 0:
            self.mover_conformity_scores.append(float(score))
        self.interval_cases += 1
        return pred | {"observed_total": float(observed_total), "covered": covered}


def fit_log_cqr_hurdle(subjects: list[str], totals: np.ndarray, *,
                       level: float = INTERVAL_LEVEL,
                       aci_gamma: float = DEFAULT_ACI_GAMMA) -> LogCQRHurdle:
    totals = np.asarray(totals, dtype=float).ravel()
    if len(subjects) != len(totals):
        raise ValueError("Subjects and totals must have the same length.")
    window = len(subjects) // 5
    boundary = len(subjects) - 2 * window
    if window < MIN_CALIBRATION or not np.any(totals[:boundary] > 0):
        return LogCQRHurdle(subjects, totals, level=level, aci_gamma=aci_gamma)

    model = LogCQRHurdle(subjects[:boundary], totals[:boundary], level=level, aci_gamma=aci_gamma)
    interval_start = boundary + window

    raw_gates = [model.raw_gate(sims := model.text.similarities(s), nearest(sims)) for s in subjects[boundary:interval_start]]
    signal = np.asarray(raw_gates, dtype=float) - model.prior
    labels = (totals[boundary:interval_start] > 0).astype(float)
    strength = float(signal @ signal)
    model.gate_weight = float(np.clip((signal @ (labels - model.prior)) / strength, 0.0, 1.0)) if strength else 0.0
    model.gate_cases = window

    for subject, actual in zip(subjects[interval_start:], totals[interval_start:], strict=True):
        raw = model._raw_log_quantiles(subject)
        y_log = log1p(max(0.0, float(actual)))
        score = max(raw["raw_log_lo"] - y_log, y_log - raw["raw_log_hi"])
        model.conformity_scores.append(float(score))
        if actual > 0:
            model.mover_conformity_scores.append(float(score))
    model.interval_cases = window
    return model


def abstention_status(calibration: dict, grounding_confidence: str, *,
                      parser_gaps: int = 0, outside_paths: int = 0,
                      median_mover_size: float | None = None,
                      shift_regime: str | None = None,
                      ood_result: dict | None = None) -> dict:
    reasons = []
    if grounding_confidence == "none":
        reasons.append("no_grounding_match")
    elif grounding_confidence == "low":
        reasons.append("low_grounding_confidence")
    if calibration.get("fit_movers", 0) < 5:
        reasons.append("thin_historical_support")
    if calibration.get("max_neighbor_similarity", 0.0) < 0.08:
        reasons.append("no_close_historical_neighbors")
    if parser_gaps > 0:
        reasons.append("parser_coverage_gap")
    if outside_paths > 0:
        reasons.append("outside_indexed_scope")
    if shift_regime == "novel_rewrite":
        reasons.append("novel_rewrite_shift")
    if isinstance(ood_result, dict) and ood_result.get("calibrated") and ood_result.get("is_ood"):
        reasons.append("geometry_conformal_ood")

    lo, hi = calibration.get("size_interval") or (0, 0)
    if median_mover_size is not None and median_mover_size > 0 and (hi - lo) > max(80.0, 8.0 * median_mover_size):
        reasons.append("wide_uncertainty_interval")

    if any(r in {"no_grounding_match", "thin_historical_support"} for r in reasons) or len(reasons) >= 3:
        status = "abstain"
    elif reasons:
        status = "caution"
    else:
        status = "confident"
    out = {"status": status, "reasons": reasons}
    if isinstance(ood_result, dict):
        out["ood_geometry"] = ood_result
    return out
