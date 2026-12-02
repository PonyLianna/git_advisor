"""Unit tests for Stage 5 subsystem-scoped JEPA architectural shock tracking."""

import unittest

import numpy as np

from git_advisor.advisor.subsystem_jepa import (
    SubsystemJepaPredictor,
    SubsystemJepaTracker,
    adaptive_test_budget,
    shock_feature_vector,
    subsystem_key,
)


class SubsystemJepaTests(unittest.TestCase):
    def test_subsystem_key_and_state_isolation_under_parallel_development(self):
        self.assertEqual(subsystem_key("src/vs/platform/agentHost/session.ts", depth=3), "src/vs/platform")
        self.assertEqual(subsystem_key("setup.py", depth=3), ".")

        tracker = SubsystemJepaTracker(dim=64, alpha=0.5, scoped=True, raw_dim=128)
        tracker.observe_commit("fix auth tokens", ["src/auth/tokens.py"])
        state_auth_before = tracker.states["src/auth"].copy()

        # Parallel development in completely unrelated subsystem must NOT perturb src/auth state
        tracker.observe_commit("fix billing invoice", ["src/billing/invoice.py"])
        tracker.observe_commit("update ui css", ["src/ui/styles/theme.css"])
        np.testing.assert_allclose(tracker.states["src/auth"], state_auth_before)

    def test_architectural_shock_spikes_on_unexpected_cross_module_edit(self):
        tracker = SubsystemJepaTracker(dim=64, alpha=0.5, scoped=True, raw_dim=128)
        routine_shocks = []
        for i in range(8):
            rep = tracker.observe_commit(f"fix token parser edge case {i}", ["src/auth/tokens.py"])
            if i >= 2:
                routine_shocks.append(rep.max_shock)

        # Sudden unfamiliar structural jump inside same subsystem -> higher shock ||eps_t^(m)||
        shock_rep = tracker.observe_commit(
            "rewrite crypto kernel handshake protocol",
            ["src/auth/kerberos_gssapi_negotiator.py", "src/auth/x509_pkcs12_cert_chain.py"],
        )
        self.assertGreater(shock_rep.max_shock, max(routine_shocks))
        self.assertGreater(shock_rep.shock_zscore, 1.0)
        self.assertEqual(shock_feature_vector(shock_rep).shape, (5,))

    def test_residual_predictor_reduces_mse_on_linear_dynamics(self):
        rng = np.random.default_rng(42)
        d = 16
        z_prev = rng.standard_normal((120, d))
        z_prev /= np.linalg.norm(z_prev, axis=1, keepdims=True)
        a_vec = rng.standard_normal((120, d))
        a_vec /= np.linalg.norm(a_vec, axis=1, keepdims=True)
        true_wa = 0.4 * rng.standard_normal((d, d))
        z_next = z_prev + a_vec @ true_wa
        z_next /= np.linalg.norm(z_next, axis=1, keepdims=True)

        pred = SubsystemJepaPredictor.fit(z_prev[:90], a_vec[:90], z_next[:90], penalty=0.5)
        err_learned = np.mean([np.linalg.norm(pred.predict(z_prev[i], a_vec[i]) - z_next[i]) for i in range(90, 120)])
        err_persist = np.mean([np.linalg.norm(z_prev[i] - z_next[i]) for i in range(90, 120)])
        self.assertLess(err_learned, err_persist * 0.65)

    def test_adaptive_test_budget_scales_with_shock(self):
        self.assertEqual(adaptive_test_budget(-1.0), 2)
        self.assertEqual(adaptive_test_budget(0.2), 5)
        self.assertEqual(adaptive_test_budget(1.5), 8)


if __name__ == "__main__":
    unittest.main()
