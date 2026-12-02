"""Unit tests for pure-NumPy space alignment (PCA, Procrustes / Plato's Key, Regularized CCA, controls, residual check)."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from git_advisor.advisor.space_bridge import (
    SpaceBridge,
    effective_rank,
    encode_file_structural,
    encode_intent_hashed,
    fit_orthogonal_procrustes,
    fit_pca,
    fit_random_orthogonal,
    fit_raw_identity,
    fit_regularized_cca,
    fit_ridge_projection,
    orthogonal_residual_check,
)


class SpaceBridgeTests(unittest.TestCase):
    def test_effective_rank_distinguishes_collapsed_vs_isotropic_spaces(self):
        collapsed = np.array([10.0, 1e-6, 1e-6, 1e-6])
        isotropic = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertLess(effective_rank(collapsed), 1.05)
        self.assertAlmostEqual(effective_rank(isotropic), 8.0, places=3)

    def test_procrustes_recovers_rotated_scaled_space_and_beats_random_control(self):
        rng = np.random.default_rng(123)
        x = rng.standard_normal((300, 16))
        q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        y = 2.5 * (x @ q) + 0.05 * rng.standard_normal((300, 16))

        proc = fit_orthogonal_procrustes(x[:220], y[:220], dim=16)
        rand = fit_random_orthogonal(x[:220], y[:220], dim=16, seed=7)

        x_test, y_test = x[220:], y[220:]
        proc_cos = float(np.mean(np.sum(proc.project_x(x_test) * proc.project_y(y_test), axis=1)))
        rand_cos = float(np.mean(np.sum(rand.project_x(x_test) * rand.project_y(y_test), axis=1)))
        self.assertGreater(proc_cos, 0.95)
        self.assertGreater(proc_cos, rand_cos + 0.5)
        self.assertAlmostEqual(proc.scale, 2.5, delta=0.15)

    def test_regularized_cca_aligns_heterogeneous_modalities_and_roundtrips_npz(self):
        rng = np.random.default_rng(7)
        # Shared 6D latent concept space mapped into two different heterogeneous spaces (24D vs 32D)
        latent = rng.standard_normal((400, 6))
        ax = rng.standard_normal((6, 24)) * np.linspace(0.5, 5.0, 24)
        ay = rng.standard_normal((6, 32)) * np.linspace(4.0, 0.3, 32)
        x = latent @ ax + 0.15 * rng.standard_normal((400, 24))
        y = latent @ ay + 0.15 * rng.standard_normal((400, 32))

        cca = fit_regularized_cca(x[:300], y[:300], dim=8, reg_x=0.05, reg_y=0.05)
        raw = fit_raw_identity(x[:300], y[:300])
        ridge = fit_ridge_projection(x[:300], y[:300], dim=8, penalty=0.5)

        self.assertGreater(cca.canonical_corrs[0], 0.9)
        sim_cca = cca.similarity(x[310], y[300:350])
        sim_raw = raw.similarity(x[310], y[300:350])
        sim_ridge = ridge.similarity(x[310], y[300:350])
        # Ground-truth match is index 10 inside y[300:350]
        self.assertEqual(int(np.argmax(sim_cca)), 10)
        self.assertEqual(int(np.argmax(sim_ridge)), 10)
        self.assertGreater(float(sim_cca[10]), float(sim_raw[10]) + 0.3)

        with TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "bridge.npz"
            size = cca.save_npz(npz_path)
            self.assertGreater(size, 0)
            loaded = SpaceBridge.load_npz(npz_path)
            self.assertEqual(loaded.method, "regularized_cca")
            np.testing.assert_allclose(loaded.similarity(x[310], y[300:350]), sim_cca, atol=1e-5)

    def test_orthogonal_residual_check_detects_missing_signal(self):
        rng = np.random.default_rng(99)
        z = rng.standard_normal((250, 12))
        y = z + 0.1 * rng.standard_normal((250, 12))
        # Basis covers only the first 6 dims -> residual still carries paired margin on dims 6..11
        basis = np.eye(12)[:, :6]
        diag = orthogonal_residual_check(z, basis, y_pairs=y)
        self.assertAlmostEqual(diag["kept_variance_ratio"] + diag["residual_variance_ratio"], 1.0, places=3)
        self.assertGreater(diag["kept_paired_margin"], 0.7)
        self.assertGreater(diag["residual_paired_margin"], 0.7)

    def test_hashed_intent_and_structural_file_encoders_are_normalized(self):
        q = encode_intent_hashed("Fix authentication token expiry in auth session", dim=384)
        f_match = encode_file_structural("src/auth/tokens.py", peer_paths=["src/auth/session.py"], dim=384)
        f_other = encode_file_structural("src/billing/invoice.py", peer_paths=["src/billing/receipt.py"], dim=384)
        self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(f_match)), 1.0, places=5)
        self.assertGreater(float(q @ f_match), float(q @ f_other) + 0.15)

    def test_eval_embedding_store_roundtrips_arbitrary_teacher_dimensions(self):
        from benchmarks.space_bridge_probe import EvalEmbeddingStore, format_file_context_text

        txt = format_file_context_text("src/core/parser.rs", ["src/core/lexer.rs"], ["fix parser span"])
        self.assertIn("src/core/parser.rs", txt)
        self.assertIn("src/core/lexer.rs", txt)

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "eval.npz"
            np.savez_compressed(
                p,
                query_keys=np.array(["repo::sha1"]),
                query_vecs=np.ones((1, 768), dtype=np.float32),
                file_keys=np.array(["repo::src/core/parser.rs"]),
                file_vecs=np.ones((1, 1536), dtype=np.float32),
            )
            store = EvalEmbeddingStore.load_npz(p)
            self.assertEqual(store.dim_x, 768)
            self.assertEqual(store.dim_y, 1536)
            self.assertIn("repo::sha1", store.query_map)
            self.assertIn("repo::src/core/parser.rs", store.file_map)


if __name__ == "__main__":
    unittest.main()
