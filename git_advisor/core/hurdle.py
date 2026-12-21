"""Text-similarity and conformal-calibration constants shared by the hurdle/calibration models."""

from __future__ import annotations

from collections import Counter
from math import log, sqrt

from git_advisor.domain.normalization import TextNormalizer

NEIGHBORS = 5
INTERVAL_LEVEL = .9
MIN_CALIBRATION = 9


class TextHistory:
    def __init__(self, subjects: list[str]):
        self.documents = [Counter(TextNormalizer.words(subject)) for subject in subjects]
        frequencies = Counter(term for doc in self.documents for term in doc)
        self.idf = {term: 1 + log((1 + len(subjects)) / (1 + n)) for term, n in frequencies.items()}
        self.norms = [sqrt(sum((count * self.idf[term]) ** 2 for term, count in doc.items())) for doc in self.documents]

    def similarities(self, intent: str) -> list[float]:
        query = {term: count * self.idf[term] for term, count in Counter(TextNormalizer.words(intent)).items() if term in self.idf}
        norm = sqrt(sum(weight ** 2 for weight in query.values()))
        if not norm:
            return [0.] * len(self.documents)
        return [sum(weight * doc[term] * self.idf[term] for term, weight in query.items()) / (scale * norm) if scale else 0.
                for doc, scale in zip(self.documents, self.norms, strict=True)]


def nearest(similarities: list[float]) -> list[int]:
    return sorted((i for i, similarity in enumerate(similarities) if similarity > 0),
                  key=lambda i: (similarities[i], i), reverse=True)
