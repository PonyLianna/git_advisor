"""Pure-NumPy Cross-Modal Embedding Space Alignment (PCA, Orthogonal Procrustes / Plato's Key, Regularized CCA).

Zero SciPy and zero GPU dependencies at inference time. Exports compact float32 `.npz`
projection matrices so lightweight local text/code/graph spaces can be mapped into a
shared 128-256D task-relevant coordinate system with sub-millisecond CPU inference.

Includes:
  - `fit_pca`: centered SVD compression + effective rank collapse diagnostic
  - `fit_orthogonal_procrustes`: closed-form Orthogonal Procrustes + global scale (Plato's Key)
  - `fit_regularized_cca`: ridge-regularized Canonical Correlation Analysis for heterogeneous spaces
  - `fit_ridge_projection`: closed-form ridge regression control baseline
  - `fit_random_orthogonal`: Haar-random orthogonal rotation control baseline
  - `orthogonal_residual_check`: measures variance and predictive signal remaining in Z_perp
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path

import numpy as np

from git_advisor.application.grounding import content_tokens, sanitize_intent_text, weighted_query_terms


SCHEMA = "space-bridge-v1"


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return arr / max(n, eps)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


def effective_rank(singular_values: np.ndarray) -> float:
    """Roy & Vetterli effective rank: exp(-sum(p_i log p_i)) on squared singular values."""
    sv = np.asarray(singular_values, dtype=np.float64)
    sv = sv[sv > 1e-12]
    if not len(sv):
        return 0.0
    power = sv * sv
    probs = power / float(power.sum())
    entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-15))))
    return float(np.exp(entropy))


@dataclass(frozen=True)
class PCAModel:
    mean: np.ndarray          # (d_in,)
    components: np.ndarray    # (d_in, k) orthonormal columns
    singular_values: np.ndarray
    explained_ratio: float
    eff_rank: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean) @ self.components


def fit_pca(x: np.ndarray, dim: int = 256) -> PCAModel:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("fit_pca requires a 2D array with at least 2 rows.")
    mean = arr.mean(axis=0)
    xc = arr - mean
    _u, s, vt = np.linalg.svd(xc, full_matrices=False)
    k = min(dim, vt.shape[0])
    total_var = float(np.sum(s * s))
    kept_var = float(np.sum(s[:k] * s[:k]))
    ratio = kept_var / total_var if total_var > 1e-12 else 0.0
    return PCAModel(
        mean=mean,
        components=vt[:k].T.copy(),
        singular_values=s[:k].copy(),
        explained_ratio=ratio,
        eff_rank=effective_rank(s[:k]),
    )


@dataclass(frozen=True)
class SpaceBridge:
    """Frozen linear/orthogonal alignment mapping X (intent) and Y (code/graph) into a shared space."""

    method: str
    x_mean: np.ndarray      # (d_x,)
    y_mean: np.ndarray      # (d_y,)
    wx: np.ndarray          # (d_x, d_shared)
    wy: np.ndarray          # (d_y, d_shared)
    scale: float = 1.0
    canonical_corrs: tuple[float, ...] = ()

    def project_x(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        proj = self.scale * ((arr - self.x_mean) @ self.wx)
        return _l2_normalize(proj)

    def project_y(self, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64)
        proj = (arr - self.y_mean) @ self.wy
        return _l2_normalize(proj)

    def similarity(self, x_query: np.ndarray, y_candidates: np.ndarray) -> np.ndarray:
        """Cosine similarity between one query vector (d_x,) and M candidates (M, d_y)."""
        if y_candidates.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        qx = self.project_x(x_query.reshape(1, -1))[0]
        qy = self.project_y(y_candidates)
        return qy @ qx

    def save_npz(self, path: Path) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            schema=np.array(SCHEMA),
            method=np.array(self.method),
            x_mean=self.x_mean.astype(np.float32),
            y_mean=self.y_mean.astype(np.float32),
            wx=self.wx.astype(np.float32),
            wy=self.wy.astype(np.float32),
            scale=np.array(self.scale, dtype=np.float32),
            canonical_corrs=np.asarray(self.canonical_corrs, dtype=np.float32),
        )
        return path.stat().st_size

    @classmethod
    def load_npz(cls, path: Path) -> SpaceBridge:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                method=str(data["method"].item()),
                x_mean=data["x_mean"].astype(np.float64),
                y_mean=data["y_mean"].astype(np.float64),
                wx=data["wx"].astype(np.float64),
                wy=data["wy"].astype(np.float64),
                scale=float(data["scale"].item()),
                canonical_corrs=tuple(float(v) for v in data["canonical_corrs"].tolist()),
            )


def fit_raw_identity(x: np.ndarray, y: np.ndarray) -> SpaceBridge:
    """Control 1: Raw unaligned cosine similarity in native coordinates (cropped to shared min dim)."""
    d = min(x.shape[1], y.shape[1])
    wx = np.zeros((x.shape[1], d), dtype=np.float64)
    wy = np.zeros((y.shape[1], d), dtype=np.float64)
    wx[:d, :d] = np.eye(d)
    wy[:d, :d] = np.eye(d)
    return SpaceBridge(
        method="raw_unaligned",
        x_mean=np.zeros(x.shape[1], dtype=np.float64),
        y_mean=np.zeros(y.shape[1], dtype=np.float64),
        wx=wx,
        wy=wy,
        scale=1.0,
    )


def fit_random_orthogonal(x: np.ndarray, y: np.ndarray, *, dim: int = 128, seed: int = 42) -> SpaceBridge:
    """Control 2: Haar-random orthogonal rotation in PCA space (sanity lower bound)."""
    px = fit_pca(x, dim=dim)
    py = fit_pca(y, dim=dim)
    k = min(px.components.shape[1], py.components.shape[1])
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    return SpaceBridge(
        method="random_orthogonal",
        x_mean=px.mean,
        y_mean=py.mean,
        wx=px.components[:, :k] @ q,
        wy=py.components[:, :k],
        scale=1.0,
    )


def fit_orthogonal_procrustes(x: np.ndarray, y: np.ndarray, *, dim: int = 128) -> SpaceBridge:
    """Plato's Key closed-form Orthogonal Procrustes rotation + global scale in PCA space.

    Solves min_{R^T R = I, s > 0} || s X_p R - Y_p ||_F via one SVD (zero gradient descent).
    """
    px = fit_pca(x, dim=dim)
    py = fit_pca(y, dim=dim)
    k = min(px.components.shape[1], py.components.shape[1])
    xp = px.transform(x)[:, :k]
    yp = py.transform(y)[:, :k]

    u, s, vt = np.linalg.svd(xp.T @ yp, full_matrices=False)
    rot = u @ vt
    denom = float(np.sum(xp * xp))
    scale = float(np.sum(s)) / max(denom, 1e-12)
    return SpaceBridge(
        method="procrustes_platos_key",
        x_mean=px.mean,
        y_mean=py.mean,
        wx=px.components[:, :k] @ rot,
        wy=py.components[:, :k],
        scale=scale,
    )


def fit_ridge_projection(x: np.ndarray, y: np.ndarray, *, dim: int = 128, penalty: float = 1.0) -> SpaceBridge:
    """Control 3: Closed-form Ridge regression W = (X^T X + lambda I)^-1 X^T Y into PCA(Y)."""
    px = fit_pca(x, dim=min(dim * 2, x.shape[1]))
    py = fit_pca(y, dim=dim)
    xp = px.transform(x)
    yp = py.transform(y)
    gram = xp.T @ xp + penalty * np.eye(xp.shape[1], dtype=np.float64)
    w_proj = np.linalg.solve(gram, xp.T @ yp)
    return SpaceBridge(
        method="ridge_projection",
        x_mean=px.mean,
        y_mean=py.mean,
        wx=px.components @ w_proj,
        wy=py.components,
        scale=1.0,
    )


def _inv_sqrt_psd(mat: np.ndarray, reg: float) -> np.ndarray:
    sym = 0.5 * (mat + mat.T) + reg * np.eye(mat.shape[0], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-9)
    return (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T


def fit_regularized_cca(x: np.ndarray, y: np.ndarray, *, dim: int = 128,
                        pca_cap: int = 256, reg_x: float = 0.25, reg_y: float = 0.25) -> SpaceBridge:
    """Pure-NumPy Ridge-Regularized Canonical Correlation Analysis (CCA).

    Maps heterogeneous modalities (e.g., issue semantics X and AST/co-change graph Y) into
    a shared `dim`-dimensional maximally correlated subspace with axis rescaling.
    """
    px = fit_pca(x, dim=min(pca_cap, x.shape[1]))
    py = fit_pca(y, dim=min(pca_cap, y.shape[1]))
    xp = px.transform(x)
    yp = py.transform(y)
    n = max(1, xp.shape[0] - 1)

    cxx = (xp.T @ xp) / n
    cyy = (yp.T @ yp) / n
    cxy = (xp.T @ yp) / n

    # Scale regularization relative to mean diagonal variance for scale invariance
    rx = reg_x * max(float(np.mean(np.diag(cxx))), 1e-6)
    ry = reg_y * max(float(np.mean(np.diag(cyy))), 1e-6)

    ix = _inv_sqrt_psd(cxx, rx)
    iy = _inv_sqrt_psd(cyy, ry)
    t_mat = ix @ cxy @ iy
    u, s, vt = np.linalg.svd(t_mat, full_matrices=False)
    k = min(dim, len(s))

    # Weight canonical axes by sqrt(canonical_corr) so noisy tail axes do not dominate cosine similarity
    axis_w = np.sqrt(np.clip(s[:k], 0.0, 1.0))
    wx_p = (ix @ u[:, :k]) * axis_w
    wy_p = (iy @ vt[:k].T) * axis_w

    return SpaceBridge(
        method="regularized_cca",
        x_mean=px.mean,
        y_mean=py.mean,
        wx=px.components @ wx_p,
        wy=py.components @ wy_p,
        scale=1.0,
        canonical_corrs=tuple(round(float(v), 4) for v in s[:min(k, 16)]),
    )


def orthogonal_residual_check(z_teacher: np.ndarray, bridge_basis: np.ndarray,
                              y_pairs: np.ndarray | None = None) -> dict:
    """Project out the shared subspace from compressed teacher Z and inspect residual Z_perp.

    Args:
        z_teacher: (N, d) centered teacher/reference embeddings
        bridge_basis: (d, k) columns spanning the shared subspace in teacher coordinates
        y_pairs: optional (N, d) positive paired targets in teacher coordinates to compare
                 paired cosine separation in the kept subspace vs. the orthogonal residual.
    """
    z = np.asarray(z_teacher, dtype=np.float64)
    zc = z - z.mean(axis=0)
    q, _ = np.linalg.qr(np.asarray(bridge_basis, dtype=np.float64))
    z_kept = (zc @ q) @ q.T
    z_perp = zc - z_kept

    total_energy = float(np.sum(zc * zc))
    kept_energy = float(np.sum(z_kept * z_kept))
    perp_energy = float(np.sum(z_perp * z_perp))
    _, sv_kept, _ = np.linalg.svd(z_kept, full_matrices=False)
    _, sv_perp, _ = np.linalg.svd(z_perp, full_matrices=False)

    out = {
        "kept_variance_ratio": round(kept_energy / max(total_energy, 1e-12), 4),
        "residual_variance_ratio": round(perp_energy / max(total_energy, 1e-12), 4),
        "kept_effective_rank": round(effective_rank(sv_kept), 2),
        "residual_effective_rank": round(effective_rank(sv_perp), 2),
    }

    if y_pairs is not None and y_pairs.shape == z.shape:
        yc = np.asarray(y_pairs, dtype=np.float64) - np.asarray(y_pairs, dtype=np.float64).mean(axis=0)
        y_kept = (yc @ q) @ q.T
        y_perp = yc - y_kept

        # Compare mean paired cosine vs. shifted (unpaired) cosine in kept vs. residual subspace
        n = z.shape[0]
        zk_n, yk_n = _l2_normalize(z_kept), _l2_normalize(y_kept)
        zp_n, yp_n = _l2_normalize(z_perp), _l2_normalize(y_perp)
        shift = max(1, n // 2)
        kept_pos = float(np.mean(np.sum(zk_n * yk_n, axis=1)))
        kept_neg = float(np.mean(np.sum(zk_n * np.roll(yk_n, shift, axis=0), axis=1)))
        perp_pos = float(np.mean(np.sum(zp_n * yp_n, axis=1)))
        perp_neg = float(np.mean(np.sum(zp_n * np.roll(yp_n, shift, axis=0), axis=1)))
        out["kept_paired_margin"] = round(kept_pos - kept_neg, 4)
        out["residual_paired_margin"] = round(perp_pos - perp_neg, 4)
    return out


# ---------------------------------------------------------------------------
# Fast zero-GPU deterministic multi-view encoders (word + char n-gram + structural graph)
# ---------------------------------------------------------------------------

def _hash_bucket(token: str, dim: int, salt: bytes = b"ga1") -> tuple[int, float]:
    digest = blake2b(salt + token.encode("utf-8", errors="ignore"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    return val % dim, (1.0 if (val >> 63) == 0 else -1.0)


def encode_intent_hashed(text: str, dim: int = 384) -> np.ndarray:
    """Zero-GPU weighted word + character 4-gram signed projection for bug reports & intents."""
    vec = np.zeros(dim, dtype=np.float64)
    primary, body = weighted_query_terms(text)
    all_terms = {**body, **primary}
    if not all_terms:
        cleaned = sanitize_intent_text(text)
        all_terms = {t: 1.0 for t in content_tokens(cleaned)}
    for term, w in all_terms.items():
        b, s = _hash_bucket(term, dim, b"w:")
        vec[b] += s * w
        # Character 4-grams bridge morphological/abbreviation gaps (e.g., auth <-> authentication)
        if len(term) >= 4:
            padded = f"^{term}$"
            ng_w = w * 0.35
            for i in range(len(padded) - 3):
                nb, ns = _hash_bucket(padded[i:i + 4], dim, b"c:")
                vec[nb] += ns * ng_w
    return _l2_normalize(vec)


def encode_file_structural(path: str, *, peer_paths: list[str] | tuple[str, ...] = (),
                           subject_hints: list[str] | tuple[str, ...] = (),
                           dim: int = 384) -> np.ndarray:
    """Zero-GPU structural file + co-change peer + historical commit-context representation."""
    vec = np.zeros(dim, dtype=np.float64)

    def _add_path(p: str, weight: float) -> None:
        toks = content_tokens(p.replace("/", " ").replace("_", " ").replace(".", " ").replace("-", " "))
        for t in toks:
            b, s = _hash_bucket(t, dim, b"w:")
            vec[b] += s * weight
            if len(t) >= 4:
                padded = f"^{t}$"
                for i in range(len(padded) - 3):
                    nb, ns = _hash_bucket(padded[i:i + 4], dim, b"c:")
                    vec[nb] += ns * (weight * 0.35)
        # Directory path prefix structure
        parts = [seg.lower() for seg in p.split("/")[:-1] if seg]
        for depth in range(1, min(len(parts), 4) + 1):
            db, ds = _hash_bucket("/".join(parts[:depth]), dim, b"d:")
            vec[db] += ds * (weight * 0.4)

    _add_path(path, 1.8)
    for peer in peer_paths[:8]:
        _add_path(peer, 0.35)
    for hint in subject_hints[:6]:
        for t in content_tokens(hint)[:10]:
            b, s = _hash_bucket(t, dim, b"w:")
            vec[b] += s * 0.25
    return _l2_normalize(vec)
