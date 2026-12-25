"""Phase-2 tests: literal witness validation/disambiguation, provenance quarantine, masking, MemoryHub."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from git_advisor.application.memory_hub import MemoryHub
from git_advisor.application.trace_memory import (
    ConformalAbstainCalibrator,
    mask_function_name,
    retrieve_l1_memory,
    trace_similarity,
)
from git_advisor.application.witness import (
    InvalidWitness,
    QUARANTINED,
    TAG_CLUSTER,
    TAG_PASS,
    TAG_REPAIR,
    disambiguate_candidates,
    validate_call,
)


class WitnessTests(unittest.TestCase):
    def test_validate_call_accepts_literals_and_rejects_unsafe_forms(self):
        node = validate_call('f(1, -2, ["a", {"k": 3}])')
        self.assertEqual(node.func.id, "f")  # type: ignore[union-attr]
        for bad in ('os.system("x")', "f(a=1)", "[x for x in y]", "obj.m()", "f(1 + 1)", "f(b'x')"):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidWitness):
                    validate_call(bad)

    def test_disambiguate_candidates_splits_two_passing_candidates(self):
        one = "def f(x):\n    return x + 1\n"
        two = "def f(x):\n    return x * 2\n"
        result = disambiguate_candidates([one, two], "f(5)")
        self.assertTrue(result.distinguishable)
        self.assertTrue(result.deterministic)
        self.assertEqual(result.crashes, [])
        self.assertEqual(len(result.clusters), 2)
        self.assertEqual(sorted(result.outputs), ["10", "6"])
        self.assertEqual(result.tag, TAG_CLUSTER)
        self.assertIn(result.selected, (0, 1))
        self.assertEqual(result["tag"], TAG_CLUSTER)
        same = disambiguate_candidates([one, one], "f(5)")
        self.assertFalse(same.distinguishable)
        self.assertEqual(same.tag, "")

    def test_repair_converged_is_quarantined_and_never_retrieved_by_default(self):
        self.assertIn(TAG_REPAIR, QUARANTINED)
        records = [{
            "verification_id": "v-repair",
            "verdict": "CERTIFIED_SAFE",
            "provenance": TAG_REPAIR,
            "kind": "dead_symbol",
            "intent": "remove dead helper",
            "l1_memory_entry": {
                "fail_sig": "EXC=AssertionError KIND=value_mismatch MSG=bad",
                "strategy_abs": "delete_function(in *.py)",
            },
            "applied_edits": [{"op": "delete_function", "path": "a.py", "name": "dead"}],
        }]
        clean = retrieve_l1_memory(
            records,
            fail_sig="EXC=AssertionError KIND=value_mismatch MSG=bad",
            query_text="dead_symbol remove dead helper delete_function(in *.py)",
            kind="dead_symbol",
            calibrator=ConformalAbstainCalibrator(alpha=0.15, cold_start_threshold=0.1),
        )
        self.assertEqual(clean["positive_rules"], [])
        quarantined = retrieve_l1_memory(
            records,
            fail_sig="EXC=AssertionError KIND=value_mismatch MSG=bad",
            query_text="dead_symbol remove dead helper delete_function(in *.py)",
            kind="dead_symbol",
            calibrator=ConformalAbstainCalibrator(alpha=0.15, cold_start_threshold=0.1),
            include_quarantined=True,
        )
        self.assertTrue(quarantined["positive_rules"])
        self.assertEqual(quarantined["positive_rules"][0]["provenance"], TAG_REPAIR)

    def test_mask_function_name_and_trace_similarity_ignore_function_name(self):
        a = "def handle_alpha(x):\n    return handle_alpha(x.strip())\n"
        b = "def process_beta(x):\n    return process_beta(x.strip())\n"
        self.assertEqual(mask_function_name(a), "def __fn__(x):\n    return __fn__(x.strip())\n")
        self.assertEqual(trace_similarity(a, b), 1.0)
        self.assertLess(trace_similarity(a, "def handle_alpha(x):\n    return x + 99\n"), 1.0)


class MemoryHubTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.hub_path = self.root / "memory_hub.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_transfers_verified_strategy_from_repo_a_to_repo_b_and_blocks_quarantine(self):
        hub = MemoryHub(self.hub_path)
        record = {
            "key": "repo-a-dead-fix",
            "repo": "org/repo-a",
            "verdict": "CERTIFIED_SAFE",
            "provenance": TAG_PASS,
            "kind": "dead_symbol",
            "intent": "remove dead helper from parser",
            "fail_sig": "EXC=AssertionError KIND=value_mismatch MSG=unexpected helper",
            "strategy_abs": "delete_function(in *.py)",
            "applied_edits": [{"op": "delete_function", "path": "repo_a/parser.py", "name": "old_helper"}],
        }
        self.assertTrue(hub.add(record))
        self.assertFalse(hub.add({**record, "key": "quarantined", "provenance": TAG_REPAIR}))
        self.assertEqual(len(hub.entries), 1)
        self.assertTrue(self.hub_path.is_file())

        # A fresh process/instance at repo B still sees the strategy through the shared hub.
        reloaded = MemoryHub(self.hub_path)
        result = reloaded.retrieve(
            fail_sig=record["fail_sig"],
            query_text="dead_symbol remove dead helper from parser delete_function(in *.py)",
            kind="dead_symbol",
            calibrator=ConformalAbstainCalibrator(alpha=0.15, cold_start_threshold=0.1),
        )
        self.assertTrue(result["positive_rules"])
        top = result["positive_rules"][0]
        self.assertEqual(top["strategy_abs"], "delete_function(in *.py)")
        self.assertEqual(top["repo"], "org/repo-a")
        self.assertEqual(result["source"], "memory_hub")
        # Quarantined rows are never returned by default and are absent from the persisted file.
        quarantined = reloaded.retrieve(
            fail_sig=record["fail_sig"],
            query_text="dead_symbol remove dead helper from parser delete_function(in *.py)",
            kind="dead_symbol",
            calibrator=ConformalAbstainCalibrator(alpha=0.15, cold_start_threshold=0.1),
        )
        self.assertEqual(quarantined["positive_rules"][0]["provenance"], TAG_PASS)
        text = self.hub_path.read_text(encoding="utf-8")
        self.assertNotIn("repair_converged", text)
        self.assertNotIn("quarantined", text)

    def test_atomic_write_and_clear(self):
        hub = MemoryHub(self.root / "nested")
        hub.add({"key": "k1", "intent": "fix x", "strategy_abs": "replace_snippet(in *.py)",
                 "provenance": TAG_PASS, "fail_sig": "EXC=ValueError KIND=value_mismatch MSG=x"})
        target = self.root / "nested" / "memory_hub.json"
        self.assertTrue(target.is_file())
        self.assertEqual(list(target.parent.glob("*.tmp")), [])
        hub.clear()
        self.assertEqual(MemoryHub(target).entries, [])


if __name__ == "__main__":
    unittest.main()
