import unittest

import numpy as np

from git_advisor.application import (RISK_FEATURE_NAMES, CommitRiskModel, bayesian_risk_estimate,
                              pack_llm_context, render_prompt_text, shift_aware_risk)
from git_advisor.application.risk_model import auprc, auroc, evaluate_predictions


class RiskModelTests(unittest.TestCase):
    def test_metrics_rank_perfect_vs_inverted_predictions(self):
        labels = [0, 0, 1, 0, 1]
        good = [0.1, 0.2, 0.9, 0.3, 0.8]
        bad = [0.9, 0.8, 0.1, 0.7, 0.2]
        self.assertEqual(auroc(labels, good), 1.0)
        self.assertEqual(auroc(labels, bad), 0.0)
        self.assertEqual(auprc(labels, good), 1.0)
        summary = evaluate_predictions(labels, good)
        self.assertEqual(summary["top20_precision"], 1.0)
        self.assertGreater(summary["top20_lift"], 2.0)

    def test_commit_risk_model_learns_and_falls_back_cleanly(self):
        # Too few positives -> falls back cleanly to bayesian prior
        tiny_x = np.zeros((8, len(RISK_FEATURE_NAMES)))
        tiny_y = np.array([0, 0, 0, 0, 0, 0, 1, 0], dtype=float)
        fallback = CommitRiskModel.fit(tiny_x, tiny_y)
        self.assertEqual(fallback.mode, "bayesian_prior")
        self.assertAlmostEqual(fallback.predict(tiny_x[0], fallback_prob=0.42), 0.42)

        # Synthetic separable risk signal on file risk (col 0) and churn (col 3)
        rng = np.random.default_rng(19)
        x = rng.uniform(0, 1, size=(60, len(RISK_FEATURE_NAMES)))
        y = ((3.5 * x[:, 0] + 2.5 * x[:, 3] - 3.0) > 0).astype(float)
        model = CommitRiskModel.fit(x, y)
        self.assertEqual(model.mode, "learned_logistic")
        probs = [model.predict(row) for row in x]
        self.assertGreater(auroc([int(v) for v in y], probs), 0.9)

    def test_bayesian_risk_estimate_increases_with_risky_files(self):
        risk_rep = {
            "base_problem_rate": 0.1,
            "files": {
                "a.py": {"risk_score": 0.7},
                "b.py": {"risk_score": 0.05},
            },
        }
        high = bayesian_risk_estimate([{"path": "a.py", "probability": 0.9}], risk_rep)
        low = bayesian_risk_estimate([{"path": "b.py", "probability": 0.9}], risk_rep)
        self.assertGreater(high, low)

    def test_shift_aware_blend_switches_between_history_and_churn(self):
        # Steady file: high mature edits, modest recent churn -> high maturity_trust -> leans on history_risk
        steady_rep = {
            "base_problem_rate": 0.15,
            "files": {
                "old.py": {"risk_score": 0.60, "decayed_edits": 12.0, "recent_churn": 1.0},
                "other.py": {"risk_score": 0.10, "decayed_edits": 10.0, "recent_churn": 1.0},
            },
        }
        steady = shift_aware_risk([{"path": "old.py", "probability": 0.9}], steady_rep)
        self.assertEqual(steady["shift_regime"], "steady")
        self.assertGreater(steady["maturity_trust"], 0.6)
        self.assertGreater(steady["blended_risk"], 0.4)

        # Brand-new rewrite file: zero mature edits, hot recent churn -> low maturity_trust -> shifts to churn
        rewrite_rep = {
            "base_problem_rate": 0.15,
            "files": {
                "new.py": {"risk_score": 0.15, "decayed_edits": 0.0, "recent_churn": 8.0},
                "quiet.py": {"risk_score": 0.15, "decayed_edits": 5.0, "recent_churn": 0.2},
            },
        }
        rewrite = shift_aware_risk([{"path": "new.py", "probability": 0.9}], rewrite_rep)
        self.assertEqual(rewrite["shift_regime"], "novel_rewrite")
        self.assertEqual(rewrite["maturity_trust"], 0.0)
        self.assertEqual(rewrite["blended_risk"], rewrite["churn_risk"])
        self.assertGreater(rewrite["blended_risk"], 0.15)

    def test_compact_llm_context_reduces_token_budget(self):
        packet = {
            "schema": "advisory-packet-v1",
            "base_sha": "a" * 40,
            "intent": "fix auth token expiry",
            "confidence_gate": {"status": "confident", "reasons": []},
            "impact": {
                "files": [{
                    "path": "auth/token.py", "probability": 0.88, "sources": ["bm25", "history"],
                    "matched_symbols": ["verify_token"], "witness_path": [], "historical_risk": {"risk_score": 0.3, "reverts": 1, "followup_fixups": 2, "call_cycles": 0},
                    "extra_verbose_field": "x" * 2000,
                }],
                "subsystems": [{"subsystem": "auth", "probability": 0.88}],
            },
            "blast_radius": {"movement_probability": 0.7, "size_point_estimate": 4, "size_interval": [1, 10]},
            "problem_risk": {"level": "moderate", "estimated_problem_probability": 0.3, "shift_regime": "steady", "maturity_trust": 0.7, "precedents": []},
            "coverage": {"diagnostics": []},
        }
        compact = pack_llm_context(packet)
        self.assertLess(compact["token_budget"]["compact_tokens_est"], compact["token_budget"]["full_packet_tokens_est"])
        prompt = render_prompt_text(compact)
        self.assertIn("auth/token.py", prompt)
        self.assertIn("fix auth token expiry", prompt)


if __name__ == "__main__":
    unittest.main()
