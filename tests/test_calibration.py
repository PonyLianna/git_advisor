import unittest

import numpy as np

from git_advisor.calibration import LogCQRHurdle, abstention_status, fit_log_cqr_hurdle


class CalibrationTests(unittest.TestCase):
    def test_log_cqr_produces_tighter_intervals_on_small_edits_than_large_edits(self):
        subjects = []
        totals = []
        # 60 historical commits: small docs/config tweaks (2-4 facts) vs big refactors (80-150 facts)
        for i in range(60):
            if i % 3 == 0:
                subjects.append(f"refactor core engine module batch {i}")
                totals.append(100 + (i % 5) * 10)
            elif i % 3 == 1:
                subjects.append(f"fix minor typo helper flag {i}")
                totals.append(2 + (i % 3))
            else:
                subjects.append(f"docs comment note {i}")
                totals.append(0)
        model = fit_log_cqr_hurdle(subjects, np.asarray(totals, dtype=float))
        small = model.predict("fix minor typo helper flag")
        large = model.predict("refactor core engine module")

        small_width = small["size_interval"][1] - small["size_interval"][0]
        large_width = large["size_interval"][1] - large["size_interval"][0]
        self.assertGreater(small["movement_probability"], 0.5)
        self.assertGreater(large["movement_probability"], 0.5)
        self.assertLess(small_width, large_width)
        self.assertLess(small["size_interval"][1], 40)

    def test_aci_online_adapts_under_distribution_shift(self):
        subjects = [f"update auth token {i}" for i in range(50)]
        totals = np.array([2 if i % 2 == 0 else 0 for i in range(50)], dtype=float)
        model = fit_log_cqr_hurdle(subjects, totals, aci_gamma=0.05)
        initial_alpha = model.alpha_t

        initial_margin = model.predict("update auth token shift 0")["log_conformal_margin"]

        # Sudden shift to much larger edits (50 facts)
        covered_late = []
        min_alpha = initial_alpha
        for step in range(30):
            res = model.update_online(f"update auth token shift {step}", 50.0)
            min_alpha = min(min_alpha, model.alpha_t)
            if step >= 15:
                covered_late.append(res["covered"])
        adapted_margin = model.predict("update auth token shift 30")["log_conformal_margin"]
        # ACI dips alpha_t during the shock, widens the log conformal margin, and recovers coverage
        self.assertLess(min_alpha, initial_alpha)
        self.assertGreater(adapted_margin, initial_margin)
        self.assertGreaterEqual(sum(covered_late) / len(covered_late), 0.7)

    def test_abstention_flags_thin_support_and_missing_grounding(self):
        cal = {"fit_movers": 2, "max_neighbor_similarity": 0.0, "size_interval": [0, 5]}
        gate = abstention_status(cal, "none", parser_gaps=1)
        self.assertEqual(gate["status"], "abstain")
        self.assertIn("no_grounding_match", gate["reasons"])
        self.assertIn("thin_historical_support", gate["reasons"])
        self.assertIn("parser_coverage_gap", gate["reasons"])

        good_cal = {"fit_movers": 20, "max_neighbor_similarity": 0.5, "size_interval": [1, 8]}
        ok = abstention_status(good_cal, "high", median_mover_size=5.0)
        self.assertEqual(ok["status"], "confident")
        self.assertEqual(ok["reasons"], [])

        # Single-commit repository (insufficient history -> size_interval is None) must not crash
        one_commit_cal = {"status": "insufficient_history", "fit_movers": 0, "max_neighbor_similarity": 0.0, "size_interval": None}
        res = abstention_status(one_commit_cal, "high", median_mover_size=None)
        self.assertEqual(res["status"], "abstain")
        self.assertIn("thin_historical_support", res["reasons"])


if __name__ == "__main__":
    unittest.main()
