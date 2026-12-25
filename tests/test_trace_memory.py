"""Tests for trace summarization, traceback normalization, CRC L1 memory, and agent_loop tracking."""

from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from git_advisor.application.agent_loop import run_agent_loop
from git_advisor.application.trace_memory import (
    ConformalAbstainCalibrator,
    compare_progress,
    extract_patch_strategy,
    is_better_attempt,
    normalize_traceback,
    parse_test_output,
    retrieve_l1_memory,
    trace_similarity,
)
from git_advisor.application.verifier import record_verification
from git_advisor.core.git import Repository
from git_advisor.core.index import Index, write_index


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


class TraceMemoryUnitTests(unittest.TestCase):
    def test_parse_unittest_and_pytest_monotonic_stages(self):
        syn = parse_test_output("SyntaxError: invalid syntax (foo.py, line 10)", returncode=1)
        run = parse_test_output("Ran 4 tests in 0.01s\nFAILED (errors=1)\nTypeError: bad arg", returncode=1)
        ass = parse_test_output("3 passed, 1 failed\nE   AssertionError: 1 != 2", returncode=1)
        ok = parse_test_output("Ran 4 tests in 0.01s\nOK", returncode=0)

        self.assertEqual([syn.stage, run.stage, ass.stage, ok.stage], ["syntax", "runtime", "assert", "ok"])
        self.assertLess(syn.stage_rank, run.stage_rank)
        self.assertLess(run.stage_rank, ass.stage_rank)
        self.assertLess(ass.stage_rank, ok.stage_rank)
        self.assertTrue(is_better_attempt(ass, run))
        self.assertEqual(compare_progress(syn, ass), "regressed")
        self.assertEqual(compare_progress(ass, run), "improved")
        self.assertEqual(ass.passed_count, 3)
        self.assertEqual(ass.failed_count, 1)
        self.assertLessEqual(len(ass.summary_line), 420)

    def test_normalize_traceback_is_path_and_line_invariant(self):
        tb_a = 'File "C:\\Users\\Alice\\repo\\pkg\\a.py", line 42\nAssertionError: {\'a\': 1} != {\'a\': 2} at 0x7f1a'
        tb_b = 'File "/tmp/ci/repo/pkg/b.py", line 99\nAssertionError: {\'x\': 9} != {\'x\': 3} at 0x00ff'
        sig_a = normalize_traceback(tb_a)
        sig_b = normalize_traceback(tb_b)
        self.assertEqual(sig_a, sig_b)
        self.assertIn("EXC=AssertionError", sig_a)
        self.assertIn("KIND=dict_mismatch", sig_a)
        self.assertEqual(trace_similarity(sig_a, sig_b), 1.0)

    def test_conformal_abstain_calibrator_and_l1_retrieval(self):
        cal = ConformalAbstainCalibrator(alpha=0.2, cold_start_threshold=0.65)
        self.assertFalse(cal.calibrated)
        self.assertEqual(cal.threshold(), 0.65)
        for s in (0.15, 0.25, 0.35, 0.45):
            cal.observe(s, helpful=False)
        self.assertTrue(cal.calibrated)
        self.assertAlmostEqual(cal.threshold(), 0.45, places=3)

        records = [
            {
                "verification_id": "v1",
                "verdict": "CERTIFIED_SAFE",
                "kind": "duplicate_symbol",
                "intent": "consolidate warning helper",
                "l1_memory_entry": {
                    "fail_sig": "EXC=AssertionError KIND=warning_stacklevel MSG=lineno mismatch",
                    "strategy_abs": "[duplicate_symbol] replace_symbol_body(preserve signature in *.py)",
                },
            },
            {
                "verification_id": "v2",
                "verdict": "REJECTED_TESTS_FAILED",
                "kind": "duplicate_symbol",
                "intent": "consolidate warning helper",
                "reason": "warnings.warn stacklevel shifted",
                "fail_sig": "EXC=AssertionError KIND=warning_stacklevel MSG=lineno mismatch",
            },
        ]
        found = retrieve_l1_memory(
            records,
            fail_sig="EXC=AssertionError KIND=warning_stacklevel MSG=lineno mismatch",
            query_text="consolidate duplicate helper",
            kind="duplicate_symbol",
            calibrator=cal,
        )
        self.assertEqual(len(found["positive_rules"]), 1)
        self.assertEqual(len(found["anti_precedents"]), 1)
        self.assertEqual(found["positive_rules"][0]["verification_id"], "v1")
        self.assertEqual(found["anti_precedents"][0]["verification_id"], "v2")
        self.assertIn("replace_symbol_body", extract_patch_strategy([{"op": "replace_symbol_body", "path": "a.py"}]))


class AgentLoopMemoryIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-b", "main")
        _git(self.repo, "config", "user.name", "Test")
        _git(self.repo, "config", "user.email", "test@example.com")
        files = {
            "pkg/__init__.py": "",
            "pkg/ops.py": (
                "def live(x):\n"
                "    return x + 1\n\n"
                "def dead_helper(a, b):\n"
                "    s = a + b\n"
                "    return s * 2\n"
            ),
            "tests/test_ops.py": (
                "import unittest\n"
                "from pkg.ops import live\n\n"
                "class OpsTests(unittest.TestCase):\n"
                "    def test_live(self):\n"
                "        self.assertEqual(live(2), 3)\n"
            ),
        }
        for rel, content in files.items():
            p = self.repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", "feat: ops")
        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo), "main", None, None, ("pkg", "tests"))
        self.test_cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests"]

    def tearDown(self):
        self.tmp.cleanup()

    def test_early_stop_on_duplicate_failure_signature(self):
        calls = []

        def repeating_proposer(ctx):
            calls.append(ctx)
            # Repeats the exact same breaking edit twice
            return {"rationale": "bad edit", "edits": [
                {"op": "replace", "path": "pkg/ops.py", "old": "return x + 1", "new": "return x + 99"},
            ]}

        with closing(sqlite3.connect(self.db)) as conn:
            res = run_agent_loop(
                Index(conn), scope="pkg", candidate_id="dead-1",
                proposer=repeating_proposer, max_attempts=4, test_cmd=self.test_cmd,
            )
        self.assertTrue(res["early_stopped_duplicate_failure"])
        self.assertEqual(res["attempts_used"], 2)
        self.assertFalse(res["certified"])

    def test_l1_memory_injected_on_retry_and_best_attempt_tracked(self):
        # Seed a past CERTIFIED_SAFE record into git_advisor_verifications
        record_verification(self.db, {
            "base_sha": "0" * 40,
            "scope": "pkg",
            "candidate_id": "dead-prev",
            "kind": "dead_symbol",
            "intent": "remove dead helper function cleanly",
            "verdict": "CERTIFIED_SAFE",
            "generated_at": "2026-12-25T00:00:00+00:00",
            "reason": "ok",
            "l1_memory_entry": {
                "fail_sig": "EXC=AssertionError KIND=value_mismatch MSG=<N> != <N>",
                "strategy_abs": "[dead_symbol] delete_function(in *.py)",
            },
            "packet_sha256": "a" * 64,
        })
        seen_contexts = []

        def recovering_proposer(ctx):
            seen_contexts.append(ctx)
            if len(seen_contexts) == 1:
                return {"rationale": "wrong edit", "edits": [
                    {"op": "replace", "path": "pkg/ops.py", "old": "return x + 1", "new": "return x + 99"},
                ]}
            return {"rationale": "clean delete", "edits": [
                {"op": "delete_function", "path": "pkg/ops.py", "name": "dead_helper"},
            ]}

        with closing(sqlite3.connect(self.db)) as conn:
            res = run_agent_loop(
                Index(conn), scope="pkg", candidate_id="dead-1",
                proposer=recovering_proposer, max_attempts=3, test_cmd=self.test_cmd,
                record_db=self.db,
            )
        self.assertTrue(res["certified"])
        self.assertEqual(res["attempts_used"], 2)
        # Attempt 1 is fast-first (no L1 memory); attempt 2 injects retrieved L1 memory
        self.assertIsNone(seen_contexts[0]["l1_memory"])
        self.assertIsNotNone(seen_contexts[1]["l1_memory"])
        self.assertTrue(seen_contexts[1]["l1_memory"]["positive_rules"])
        self.assertIsNotNone(seen_contexts[1]["best_attempt"])
        self.assertIn("l1_memory_entry", res["final_verification"])


if __name__ == "__main__":
    unittest.main()
