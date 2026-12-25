import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.replay_gate import (
    VilleEProcess,
    check_budget_parity,
    evaluate_paired,
    mcnemar_pvalue,
)
from benchmarks.sealed_runner import (
    _merge_ab_config,
    _parse_simple_yaml,
    evaluate_gates,
    load_config,
    seal_single_run,
    write_sealed_record,
)


class SealedRunnerTests(unittest.TestCase):
    def test_refuses_to_overwrite_and_records_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = {"schema": "sealed-comparison-v1", "verdict": "PASS", "deltas": {"x": 1}}
            with patch("benchmarks.sealed_runner._timestamp", return_value="20260101T000000Z"):
                first = write_sealed_record(record, slug="Explore Test", short_sha="abcdef123456", sealed_dir=directory)
                with self.assertRaises(FileExistsError):
                    write_sealed_record(record, slug="Explore Test", short_sha="abcdef123456", sealed_dir=directory)
            self.assertTrue(first.name.startswith("20260101T000000Z_explore-test_abcdef12"))
            self.assertEqual(json.loads(first.read_text(encoding="utf-8")), record)

    def test_gates_pass_and_fail_explicitly(self):
        deltas = {"latency_pct": -10.0, "token_reduction_pct": 60.0, "tokens_delta": -500}
        candidate = {"hit_at_5": 1.0}
        baseline = {"hit_at_5": 1.0}
        passed = evaluate_gates(deltas, {
            "max_p50_regression_pct": 25,
            "min_token_reduction_pct": 40,
            "min_hit_at_5": 1.0,
        }, candidate, baseline)
        self.assertEqual(passed["verdict"], "PASS")
        failed = evaluate_gates(deltas, {
            "max_p50_regression_pct": 25,
            "min_token_reduction_pct": 90,
        }, candidate, baseline)
        self.assertEqual(failed["verdict"], "FAIL")
        self.assertTrue(failed["checks"][0]["passed"])
        self.assertFalse(failed["checks"][1]["passed"])

    def test_config_merge_and_single_run_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.json"
            delta = Path(tmp) / "delta.json"
            base.write_text(json.dumps({"scenario": "explore_code_nav", "symbol": "x", "runs": 3}), encoding="utf-8")
            delta.write_text(json.dumps({
                "question": "does x win?", "baseline": {"strategy": "shell_grep_read"},
                "override": {"strategy": "git_advisor_explore", "max_tokens": 1000},
                "gates": {"max_p50_regression_pct": 50},
            }), encoding="utf-8")
            merged, gates = _merge_ab_config(load_config(base), load_config(delta))
            self.assertEqual(merged["baseline_strategy"], "shell_grep_read")
            self.assertEqual(merged["candidate_strategy"], "git_advisor_explore")
            self.assertEqual(merged["max_tokens"], 1000)
            self.assertEqual(merged["question"], "does x win?")
            self.assertEqual(gates["max_p50_regression_pct"], 50)
            sealed = seal_single_run(
                "unit_test_run", {"passed": True, "total": 1}, question="unit",
                config={"k": "v"}, sealed_dir=Path(tmp),
            )
            payload = json.loads(sealed.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], "sealed-run-v1")
            self.assertEqual(payload["metrics"], {"passed": True, "total": 1})
            self.assertIn("git", payload)
            self.assertIn("sha", payload["git"])

    def test_zero_dep_yaml_fallback_and_budget_parity_gate(self):
        yaml_text = (
            "# sample delta config\n"
            "question: 'does explore win?'\n"
            "baseline: shell_grep_read\n"
            "override:\n"
            "  strategy: git_advisor_explore\n"
            "  max_tokens: 1800\n"
            "gates:\n"
            "  max_token_ratio: 1.1\n"
            "  min_hit_at_5: 1.0\n"
            "tags:\n"
            "  - code-nav\n"
            "  - explore\n"
        )
        parsed = _parse_simple_yaml(yaml_text)
        self.assertEqual(parsed["question"], "does explore win?")
        self.assertEqual(parsed["override"]["max_tokens"], 1800)
        self.assertEqual(parsed["gates"]["max_token_ratio"], 1.1)
        self.assertEqual(parsed["tags"], ["code-nav", "explore"])

        parity_fail = evaluate_gates(
            {"latency_pct": -5.0},
            {"max_token_ratio": 1.1},
            candidate={"tokens": 2000, "hit_at_5": 1.0},
            baseline={"tokens": 1000, "hit_at_5": 1.0},
        )
        self.assertEqual(parity_fail["verdict"], "FAIL")

    def test_paired_replay_gate_mcnemar_ville_and_pinned_keys(self):
        self.assertEqual(mcnemar_pvalue(0, 0), 1.0)
        self.assertLess(mcnemar_pvalue(12, 0), 0.001)
        eproc = VilleEProcess(alpha=0.05, lam=0.45)
        eproc.feed_counts(12, 0)
        self.assertTrue(eproc.rejects)

        base = {f"t{i}": (i < 3) for i in range(15)}
        cand = {f"t{i}": True for i in range(15)}  # rescues 12, breaks 0
        promoted = evaluate_paired(
            base, cand, pinned_keys=("t0", "t1"), require_significant=True,
            baseline_budget={"tokens": 1000, "calls": 10},
            candidate_budget={"tokens": 900, "calls": 8},
        )
        self.assertEqual(promoted["verdict"], "PROMOTE")
        self.assertEqual(promoted["n10"], 12)
        self.assertEqual(promoted["n01"], 0)
        self.assertTrue(promoted["ville_rejects"])

        # Breaking a pinned key forces REJECT even with many rescues
        cand_pinned_break = dict(cand)
        cand_pinned_break["t0"] = False
        rejected = evaluate_paired(base, cand_pinned_break, pinned_keys=("t0",), max_broken=2)
        self.assertEqual(rejected["verdict"], "REJECT")
        self.assertEqual(rejected["pinned_broken"], ["t0"])

        # Token inflation fails budget parity
        inflated = check_budget_parity({"tokens": 1000}, {"tokens": 1500}, max_token_ratio=1.15)
        self.assertFalse(inflated["passed"])


if __name__ == "__main__":
    unittest.main()
