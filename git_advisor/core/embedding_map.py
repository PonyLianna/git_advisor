"""2D PCA trajectory and structural drift norms over indexed snapshot vectors."""

from __future__ import annotations

import json
from math import sqrt
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency fallback
    np = None


def _l2_diff(current: list[float], previous: list[float]) -> float:
    return sqrt(sum((a - b) * (a - b) for a, b in zip(current, previous)))


def build_embedding_map(rows: list[dict[str, Any]], *, max_points: int = 200) -> dict[str, Any]:
    """Project stored 256-d snapshot vectors into a 2D PCA trajectory with step drift."""
    ordered = sorted(rows, key=lambda row: int(row.get("position", 0)))
    if len(ordered) > max_points:
        ordered = ordered[-max_points:]
    if not ordered:
        return {"schema": "embedding-map-v1", "points": [], "explained_variance": [0.0, 0.0]}

    vectors: list[list[float]] = []
    meta: list[dict[str, Any]] = []
    for row in ordered:
        raw_vec = row.get("vector")
        vec = json.loads(raw_vec) if isinstance(raw_vec, str) else list(raw_vec or [])
        raw_commit = row.get("commit_record")
        commit = json.loads(raw_commit) if isinstance(raw_commit, str) else dict(raw_commit or {})
        vectors.append([float(v) for v in vec])
        meta.append({
            "sha": str(row.get("sha", "")),
            "position": int(row.get("position", 0)),
            "subject": str(commit.get("subject") or "Untitled commit"),
            "timestamp": int(commit.get("timestamp") or 0),
            "action": commit.get("action"),
        })

    if not vectors:
        return {"schema": "embedding-map-v1", "points": [], "explained_variance": [0.0, 0.0]}

    # Step-to-step structural drift norm ||z_t - z_{t-1}||
    drifts: list[float] = [0.0]
    for i in range(1, len(vectors)):
        drifts.append(round(_l2_diff(vectors[i], vectors[i - 1]), 3))

    if len(vectors) == 1:
        coords_list = [[0.0, 0.0]]
        explained = [0.0, 0.0]
    elif np is None:
        # Lightweight pure-Python fallback when numpy is not installed.
        dim = min(len(v) for v in vectors)
        if dim == 0:
            coords_list = [[0.0, 0.0] for _ in vectors]
        else:
            mean0 = sum(v[0] for v in vectors) / len(vectors)
            mean1 = sum(v[1] for v in vectors) / len(vectors) if dim > 1 else 0.0
            coords_list = [
                [v[0] - mean0, (v[1] - mean1) if dim > 1 else 0.0]
                for v in vectors
            ]
        explained = [0.0, 0.0]
    else:
        matrix = np.asarray(vectors, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            return {"schema": "embedding-map-v1", "points": [], "explained_variance": [0.0, 0.0]}
        centered = matrix - matrix.mean(axis=0, keepdims=True)
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(2, vt.shape[0])
        projected = centered @ vt[:k].T
        coords = np.zeros((matrix.shape[0], 2), dtype=float)
        coords[:, :k] = projected
        coords_list = coords.tolist()
        total_var = float(np.sum(singular ** 2))
        if total_var > 0:
            ev = (singular ** 2) / total_var
            explained = [round(float(ev[0]), 4), round(float(ev[1]), 4) if len(ev) > 1 else 0.0]
        else:
            explained = [0.0, 0.0]

    points = []
    for item, xy, drift in zip(meta, coords_list, drifts):
        points.append({
            **item,
            "x": round(float(xy[0]), 4),
            "y": round(float(xy[1]), 4),
            "drift": drift,
        })
    return {
        "schema": "embedding-map-v1",
        "points": points,
        "explained_variance": explained,
    }
