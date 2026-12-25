"""Tests for OnlineRidge EIG, GeometryConformalAbstain, and HybridImpactRanker retention_gate."""

import unittest

import numpy as np

from git_advisor.application.calibration import abstention_status
from git_advisor.application.impact_ranker import FEATURE_NAMES, HybridImpactRanker
from git_advisor.application.ood_geometry import (
    GeometryConformalAbstain,
    OnlineRidge,
    retention_gate,
)


class OodGeometryTests(unittest.TestCase):
    def test_online_ridge_matches_closed_form_inverse_and_loo(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(15, 6))
        lam = 0.75
        ridge = OnlineRidge(6, lam=lam, sigma2=1.0).fit(x)
        expected_sigma = np.linalg.inv(lam * np.eye(6) + x.T @ x)
        np.testing.assert_allclose(ridge.sigma, expected_sigma, atol=1e-10)

        # Verify exact LOO downdate against explicit leave-one-out refit
        loo = ridge.loo_anchor_eigs(x)
        for i in range(len(x)):
            others = np.delete(x, i, axis=0)
            explicit = OnlineRidge(6, lam=lam, sigma2=1.0).fit(others)
            self.assertAlmostEqual(float(loo[i]), explicit.eig(x[i]), places=8)

    def test_geometry_conformal_abstain_flags_ood_and_feeds_abstention_status(self):
        rng = np.random.default_rng(42)
        in_dist = rng.normal(loc=0.0, scale=0.5, size=(25, 8))
        detector = GeometryConformalAbstain(alpha=0.10, shrinkage=0.15).fit(in_dist)
        self.assertTrue(detector.calibrated)

        typical = detector.score(np.zeros(8))
        self.assertFalse(typical["is_ood"])

        shifted = detector.score(np.full(8, 12.0))
        self.assertTrue(shifted["is_ood"])
        self.assertGreater(shifted["distance"], shifted["threshold"])
        self.assertGreater(shifted["eig"], shifted["eig_threshold"])

        gate = abstention_status(
            {"fit_movers": 20, "max_neighbor_similarity": 0.5, "size_interval": [1, 5]},
            "high",
            ood_result=shifted,
        )
        self.assertEqual(gate["status"], "caution")
        self.assertIn("geometry_conformal_ood", gate["reasons"])
        self.assertIn("ood_geometry", gate)

    def test_retention_gate_blocks_regressing_ranker(self):
        d = len(FEATURE_NAMES)
        anchors = []
        for i in range(6):
            x = np.zeros((5, d), dtype=float)
            x[0, 0] = 2.0  # positive has strong feature 0
            x[1:, 0] = -1.0
            y = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
            anchors.append((x, y))

        good = HybridImpactRanker(
            weights=np.array([3.0] + [0.0] * (d - 1)), bias=0.0,
            center=np.zeros(d), scale=np.ones(d), penalty=1.0, mode="good", training_queries=6,
        )
        bad = HybridImpactRanker(
            weights=np.array([-3.0] + [0.0] * (d - 1)), bias=0.0,
            center=np.zeros(d), scale=np.ones(d), penalty=1.0, mode="bad", training_queries=6,
        )
        res_reject = retention_gate(good, bad, anchors, top_k=1)
        self.assertFalse(res_reject["accepted"])
        self.assertIn("recall_drop", res_reject["reason"])

        res_accept = retention_gate(bad, good, anchors, top_k=1)
        self.assertTrue(res_accept["accepted"])
        self.assertGreater(res_accept["new_recall"], res_accept["old_recall"])


if __name__ == "__main__":
    unittest.main()
