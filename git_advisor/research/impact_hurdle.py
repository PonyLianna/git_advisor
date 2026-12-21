"""Forecast zero and positive graph-edit counts with ordered calibration windows."""

from collections import Counter
from math import ceil, log, sqrt

import numpy as np

from git_advisor.research.project_space import words


NEIGHBORS = 5
INTERVAL_LEVEL = .9
MIN_CALIBRATION = 9


class TextHistory:
    def __init__(self, subjects: list[str]):
        self.documents = [Counter(words(subject)) for subject in subjects]
        frequencies = Counter(term for doc in self.documents for term in doc)
        self.idf = {term: 1 + log((1 + len(subjects)) / (1 + n)) for term, n in frequencies.items()}
        self.norms = [sqrt(sum((count * self.idf[term]) ** 2 for term, count in doc.items())) for doc in self.documents]

    def similarities(self, intent: str) -> list[float]:
        query = {term: count * self.idf[term] for term, count in Counter(words(intent)).items() if term in self.idf}
        norm = sqrt(sum(weight ** 2 for weight in query.values()))
        if not norm:
            return [0.] * len(self.documents)
        return [sum(weight * doc[term] * self.idf[term] for term, weight in query.items()) / (scale * norm) if scale else 0.
                for doc, scale in zip(self.documents, self.norms, strict=True)]


def nearest(similarities: list[float]) -> list[int]:
    return sorted((i for i, similarity in enumerate(similarities) if similarity > 0),
                  key=lambda i: (similarities[i], i), reverse=True)


class ImpactHurdle:
    def __init__(self, subjects: list[str], counts: np.ndarray):
        self.text = TextHistory(subjects)
        self.totals = np.asarray(counts, dtype=float).sum(axis=(1, 2))
        self.moving = np.flatnonzero(self.totals)
        if not len(self.moving):
            raise ValueError("A hurdle forecast needs at least one earlier graph-moving transition.")
        self.allocations = counts[self.moving].sum(axis=1) / self.totals[self.moving, None]
        self.prior = (1 + len(self.moving)) / (2 + len(self.totals))
        self.gate_weight = 1.
        self.interval_allowance = None
        self.gate_cases = self.interval_cases = 0

    def raw_gate(self, similarities: list[float], ranked: list[int]) -> float:
        matches = ranked[:NEIGHBORS]
        return (self.prior + sum(similarities[i] for i in matches if self.totals[i])) / (
            1 + sum(similarities[i] for i in matches))

    def predict(self, intent: str) -> dict:
        similarity = self.text.similarities(intent)
        ranked = nearest(similarity)
        raw = self.raw_gate(similarity, ranked)
        probability = self.prior + self.gate_weight * (raw - self.prior)
        impact_refs = [i for i in ranked if self.totals[i]][:NEIGHBORS]
        # Mix one unit of the historical positive-size distribution with the matched cases.
        weights = np.full(len(self.moving), 1. / len(self.moving))
        for i in impact_refs:
            weights[np.searchsorted(self.moving, i)] += similarity[i]
        weights /= weights.sum()
        sizes = self.totals[self.moving]
        order = np.argsort(sizes, kind="stable")
        cdf = weights[order].cumsum()
        cdf[-1] = 1.

        def quantile(quantile_probability: float) -> int:
            target = (quantile_probability - (1 - probability)) / probability
            return int(sizes[order[np.searchsorted(cdf, target)]]) if target > 0 else 0

        tail = (1 - INTERVAL_LEVEL) / 2
        raw_interval = [quantile(tail), quantile(1 - tail)]
        allowance = self.interval_allowance or 0
        return {"movement_probability": probability, "raw_movement_probability": raw,
                "group_shares_if_moving": (weights @ self.allocations).tolist(),
                "size_if_moving": int(sizes[order[np.searchsorted(cdf, .5)]]),
                "size_point_estimate": quantile(.5), "raw_size_interval": raw_interval,
                "size_interval": [max(0, raw_interval[0] - allowance), raw_interval[1] + allowance],
                "interval_level": INTERVAL_LEVEL, "fit_cases": len(self.totals),
                "gate_calibration_cases": self.gate_cases, "interval_calibration_cases": self.interval_cases,
                "movement_reference_positions": ranked[:NEIGHBORS], "impact_reference_positions": impact_refs}


def fit_hurdle(subjects: list[str], counts: np.ndarray) -> ImpactHurdle:
    # Reserve separate windows for the gate and the interval. The fitted corpus stays frozen.
    window = len(subjects) // 5
    boundary = len(subjects) - 2 * window
    if window < MIN_CALIBRATION or not counts[:boundary].any():
        return ImpactHurdle(subjects, counts)
    model = ImpactHurdle(subjects[:boundary], counts[:boundary])
    interval_start = boundary + window
    raw = []
    for subject in subjects[boundary:interval_start]:
        similarities = model.text.similarities(subject)
        raw.append(model.raw_gate(similarities, nearest(similarities)))
    signal = np.asarray(raw) - model.prior
    labels = counts[boundary:interval_start].sum(axis=(1, 2)) > 0
    strength = float(signal @ signal)
    model.gate_weight = float(np.clip((signal @ (labels - model.prior)) / strength, 0, 1)) if strength else 0.
    model.gate_cases = window
    errors = []
    for subject, counts_for_commit in zip(subjects[interval_start:], counts[interval_start:], strict=True):
        low, high = model.predict(subject)["raw_size_interval"]
        actual = int(counts_for_commit.sum())
        errors.append(max(0, low - actual, actual - high))
    model.interval_allowance = sorted(errors)[ceil((window + 1) * INTERVAL_LEVEL) - 1]
    model.interval_cases = window
    return model
