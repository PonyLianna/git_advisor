"""Phase-3 tests: consolidation schema guard, quarantine pruning, retention gate, passport, inert filler."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np

from benchmarks.replay_gate import build_passport, make_inert_filler
from benchmarks.sealed_runner import build_passport as sealed_build_passport, make_inert_filler as sealed_filler
from git_advisor.application.consolidate import StoreRefused, consolidate
from git_advisor.application.impact_ranker import HybridImpactRanker
from git_advisor.application.verifier import VERIFICATION_TABLE_SCHEMA
from git_advisor.application.witness import TAG_PASS, TAG_REPAIR
from git_advisor.core.git import Repository
from git_advisor.core.index import write_index


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


class ConsolidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-b", "main")
        _git(self.repo, "config", "user.name", "Test")
        _git(self.repo, "config", "user.email", "test@example.com")
        (self.repo / "pkg").mkdir()
        (self.repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (self.repo / "pkg" / "core.py").write_text("def core(x):\n    return x + 1\n", encoding="utf-8")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", "init")
        (self.repo / "pkg" / "core.py").write_text("def core(x):\n    return x + 2\n", encoding="utf-8")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", "fix core")
        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo), "main", None, None, ())

    def tearDown(self):
        self.tmp.cleanup()

    def _insert_verifications(self, records: list[dict]) -> None:
        with closing(sqlite3.connect(self.db)) as conn:
            conn.executescript(VERIFICATION_TABLE_SCHEMA)
            with conn:
                for rec in records:
                    conn.execute(
                        "INSERT OR REPLACE INTO git_advisor_verifications "
                        "(verification_id, base_sha, scope, candidate_id, kind, verdict, recorded_at, record) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            rec["verification_id"], "a" * 40, ".", rec.get("candidate_id"), rec.get("kind", "dead_symbol"),
                            rec.get("verdict", "CERTIFIED_SAFE"), rec.get("recorded_at", "2026-01-01T00:00:00Z"),
                            json.dumps(rec, sort_keys=True, separators=(",", ":")),
                        ),
                    )

    def test_store_refused_for_missing_schema_or_wrong_extractor(self):
        empty = self.root / "empty.sqlite"
        sqlite3.connect(empty).close()
        with self.assertRaises(StoreRefused):
            consolidate(empty, recalibrate_ranker=False)
        with closing(sqlite3.connect(self.db)) as conn:
            with conn:
                conn.execute(
                    "UPDATE git_advisor_index SET settings = ? WHERE id = 1",
                    (json.dumps({"extractor": "foreign-v9", "paths": []}),),
                )
        with self.assertRaises(StoreRefused):
            consolidate(self.db, recalibrate_ranker=False)

    def test_archives_quarantined_and_duplicate_l1_memory(self):
        self._insert_verifications([
            {"verification_id": "q1", "verdict": "CERTIFIED_SAFE", "provenance": TAG_REPAIR,
             "intent": "fix core", "kind": "dead_symbol",
             "l1_memory_entry": {"fail_sig": "EXC=AssertionError MSG=a", "strategy_abs": "replace(in *.py)"},
             "recorded_at": "2026-01-01T00:00:04Z"},
            {"verification_id": "p1", "verdict": "CERTIFIED_SAFE", "provenance": TAG_PASS,
             "intent": "fix core", "kind": "dead_symbol",
             "l1_memory_entry": {"fail_sig": "EXC=AssertionError MSG=a", "strategy_abs": "replace(in *.py)"},
             "recorded_at": "2026-01-01T00:00:03Z"},
            {"verification_id": "p2", "verdict": "CERTIFIED_SAFE", "provenance": TAG_PASS,
             "intent": "fix core", "kind": "dead_symbol",
             "l1_memory_entry": {"fail_sig": "EXC=AssertionError MSG=a", "strategy_abs": "replace(in *.py)"},
             "recorded_at": "2026-01-01T00:00:02Z"},
            {"verification_id": "p3", "verdict": "CERTIFIED_SAFE", "provenance": TAG_PASS,
             "intent": "other intent", "kind": "dead_symbol",
             "l1_memory_entry": {"fail_sig": "EXC=ValueError MSG=b", "strategy_abs": "delete(in *.py)"},
             "recorded_at": "2026-01-01T00:00:01Z"},
        ])
        report = consolidate(self.db, prune_quarantined=True, recalibrate_ranker=False)
        self.assertEqual(report["schema"], "consolidation-v1")
        self.assertEqual(len(report["packet_sha256"]), 64)
        self.assertEqual(report["packet_sha256"], report["report_sha256"])
        mem = report["verification_memory"]
        self.assertEqual(mem["quarantined_found"], 1)
        self.assertEqual(mem["quarantined_removed"], 1)
        self.assertEqual(mem["duplicates_found"], 1)
        self.assertEqual(mem["duplicates_removed"], 1)
        self.assertEqual(mem["kept"], 2)
        with closing(sqlite3.connect(self.db)) as conn:
            ids = {row[0] for row in conn.execute("SELECT verification_id FROM git_advisor_verifications")}
            self.assertEqual(ids, {"p1", "p3"})
            archived = [row[0] for row in conn.execute("SELECT reason FROM git_advisor_consolidation_archive ORDER BY id")]
            self.assertEqual(sorted(archived), ["duplicate_l1_memory", "quarantined"])
        again = consolidate(self.db, prune_quarantined=True, recalibrate_ranker=False)
        self.assertEqual(again["verification_memory"]["quarantined_removed"], 0)
        self.assertEqual(again["verification_memory"]["duplicates_removed"], 0)
        self.assertIn(again["ood_calibration"]["status"], {"calibrated", "insufficient_anchors"})

    def test_dedup_key_preserves_verdict_and_candidate_identity(self):
        same = {
            "intent": "fix core", "kind": "dead_symbol",
            "l1_memory_entry": {"fail_sig": "EXC=AssertionError MSG=a", "strategy_abs": "replace(in *.py)"},
            "provenance": TAG_PASS,
        }
        self._insert_verifications([
            {**same, "verification_id": "ok-1", "candidate_id": "dead-1", "verdict": "CERTIFIED_SAFE",
             "recorded_at": "2026-01-01T00:00:03Z"},
            {**same, "verification_id": "bad-1", "candidate_id": "dead-1", "verdict": "REJECTED_TESTS_FAILED",
             "recorded_at": "2026-01-01T00:00:02Z"},
            {**same, "verification_id": "ok-2", "candidate_id": "dead-2", "verdict": "CERTIFIED_SAFE",
             "recorded_at": "2026-01-01T00:00:01Z"},
        ])
        report = consolidate(self.db, recalibrate_ranker=False)
        self.assertEqual(report["verification_memory"]["duplicates_found"], 0)
        self.assertEqual(report["verification_memory"]["duplicates_removed"], 0)
        self.assertEqual(report["verification_memory"]["kept"], 3)
        with closing(sqlite3.connect(self.db)) as conn:
            ids = {row[0] for row in conn.execute("SELECT verification_id FROM git_advisor_verifications")}
        self.assertEqual(ids, {"ok-1", "bad-1", "ok-2"})

    def test_recalibration_uses_disjoint_holdout_anchors(self):
        x = np.zeros((10, 18), dtype=float)
        x[5, 0] = 1.0
        y = np.zeros(10, dtype=float)
        y[5] = 1.0
        examples = [(x.copy(), y.copy()) for _ in range(6)]
        captured = {}
        previous = HybridImpactRanker.default()

        def fake_fit_guarded(cls, query_examples, *, previous=None, anchor_queries=None, **kwargs):
            train_ids = {id(item) for item in query_examples}
            captured["train"] = len(query_examples)
            captured["anchors"] = len(anchor_queries or [])
            captured["overlap"] = any(id(item) in train_ids for item in (anchor_queries or []))
            return previous, {"accepted": True, "reason": "test"}

        with mock.patch("git_advisor.application.consolidate._anchor_examples", return_value=examples), \
             mock.patch.object(HybridImpactRanker, "fit_guarded", new=classmethod(fake_fit_guarded)):
            report = consolidate(self.db, recalibrate_ranker=True)
        self.assertEqual(captured, {"train": 4, "anchors": 2, "overlap": False})
        self.assertEqual(report["ranker_recalibration"]["train_examples"], 4)
        self.assertEqual(report["ranker_recalibration"]["anchors"], 2)
        self.assertTrue(report["ranker_recalibration"]["holdout"])

    def test_fit_guarded_rejects_candidate_that_drops_anchor_recall(self):
        x = np.zeros((10, 18), dtype=float)
        x[5, 0] = 1.0
        y = np.zeros(10, dtype=float)
        y[5] = 1.0
        anchors = [(x, y)]
        previous = HybridImpactRanker.default()
        bad = HybridImpactRanker(
            weights=np.zeros(18, dtype=float), bias=0.0, center=np.zeros(18, dtype=float),
            scale=np.ones(18, dtype=float), penalty=1.0, mode="bad", training_queries=1,
        )
        with mock.patch.object(HybridImpactRanker, "fit", return_value=bad):
            selected, gate = HybridImpactRanker.fit_guarded([(x, y), (x, y)], previous=previous, anchor_queries=anchors)
        self.assertIs(selected, previous)
        self.assertFalse(gate["accepted"])
        self.assertIn("recall_drop", gate["reason"])

    def test_recalibration_reports_rejected_by_retention_gate_on_regression(self):
        x = np.zeros((10, 18), dtype=float)
        x[5, 0] = 1.0
        y = np.zeros(10, dtype=float)
        y[5] = 1.0
        bad = HybridImpactRanker(
            weights=np.zeros(18, dtype=float), bias=0.0, center=np.zeros(18, dtype=float),
            scale=np.ones(18, dtype=float), penalty=1.0, mode="bad", training_queries=1,
        )
        with mock.patch("git_advisor.application.consolidate._anchor_examples", return_value=[(x, y), (x, y)]), \
             mock.patch.object(HybridImpactRanker, "fit", return_value=bad):
            report = consolidate(self.db, recalibrate_ranker=True)
        self.assertEqual(report["ranker_recalibration"]["status"], "rejected_by_retention_gate")


class PassportTests(unittest.TestCase):
    def test_build_passport_separate_denominators_slices_and_cost_shares(self):
        rows = [
            {"task_slice": "family", "passed": True, "base_passed": True,
             "completion_tokens": 100, "tokens_stage1": 100, "wall_s": 1.0, "wall_s_stage1": 1.0},
            {"task_slice": "independent", "passed": True, "base_passed": False,
             "l1_attempted": True, "l1_rescued": True,
             "completion_tokens": 200, "tokens_stage2": 200, "wall_s": 2.0, "wall_s_stage2": 2.0},
            {"task_slice": "independent", "passed": True, "base_passed": False,
             "l1_attempted": True, "l1_rescued": False,
             "think_attempted": True, "think_rescued": True,
             "completion_tokens": 300, "tokens_stage3": 300, "wall_s": 3.0, "wall_s_stage3": 3.0},
            {"task_slice": "family", "passed": False, "base_passed": False,
             "l1_attempted": False, "completion_tokens": 0, "wall_s": 0.0},
        ]
        passport = build_passport(rows, suite_name="unit-suite")
        self.assertEqual(passport["schema"], "benchmark-passport-v1")
        scores = passport["scores"]
        self.assertEqual(scores["n"], 4)
        self.assertEqual(scores["stage1_base"], {"pass": 1, "n": 4, "rate": 0.25})
        self.assertEqual(scores["stage2_l1"]["attempted"], 2)
        self.assertEqual(scores["stage2_l1"]["n10"], 1)
        self.assertEqual(scores["stage2_l1"]["rate_on_attempted"], 0.5)
        self.assertEqual(scores["stage3_think_fallback"]["attempted"], 1)
        self.assertEqual(scores["stage3_think_fallback"]["n10"], 1)
        self.assertEqual(scores["stage3_think_fallback"]["rate_on_attempted"], 1.0)
        self.assertEqual(scores["by_slice"]["family"]["n"], 2)
        self.assertEqual(scores["by_slice"]["independent"]["n"], 2)
        self.assertEqual(scores["by_slice"]["independent"]["stage2_l1"]["attempted"], 2)
        self.assertEqual(passport["tokens"]["tokens_stage3"], 300)
        self.assertEqual(passport["timing"]["wall_s_stage2"], 2.0)
        self.assertIn("share_stage1", passport["tokens"])
        self.assertIn("share_wall_stage1", passport["timing"])
        self.assertIs(sealed_build_passport, build_passport)

    def test_make_inert_filler_matches_length_without_code(self):
        for size in (0, 37, 400, 1200):
            text = make_inert_filler(size)
            self.assertEqual(len(text), size)
            for forbidden in ("def ", "import ", "class ", "(", ")", "{", "}", "_", ";"):
                self.assertNotIn(forbidden, text)
        self.assertIs(sealed_filler, make_inert_filler)


if __name__ == "__main__":
    unittest.main()
