from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest

from git_advisor.git import Repository
from git_advisor.index import Index, write_index
from git_advisor.outcomes import cache_outcomes, causal_file_risk, load_cached_outcomes, load_or_mine, mine


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


class OutcomesMinerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_path = self.root / "repo"
        self.repo_path.mkdir()
        _git(self.repo_path, "init", "-b", "main")
        _git(self.repo_path, "config", "user.name", "Test")
        _git(self.repo_path, "config", "user.email", "test@example.com")

        self.c0 = _commit(self.repo_path, {
            "app/a.py": "def alpha():\n    return 1\n",
            "app/b.py": "from app.a import alpha\n\ndef beta():\n    return alpha() + 1\n",
            "app/c.py": "def gamma():\n    return 3\n",
        }, "feat: initial structure")
        # c1 introduces a bug in a.py, which gets fixed in c2
        self.c1 = _commit(self.repo_path, {
            "app/a.py": "def alpha():\n    return 2\n",
        }, "feat: change alpha return value")
        self.c2 = _commit(self.repo_path, {
            "app/a.py": "def alpha():\n    return 1\n",
        }, "fix: restore alpha behavior")
        # c3 introduces a call cycle between a.py and b.py
        self.c3 = _commit(self.repo_path, {
            "app/a.py": "from app.b import beta\n\ndef alpha():\n    return beta()\n",
        }, "feat: call beta from alpha")
        # c4 reverts c3
        self.c4 = _commit(self.repo_path, {
            "app/a.py": "def alpha():\n    return 1\n",
        }, f'Revert "feat: call beta from alpha"\n\nThis reverts commit {self.c3}.')
        # c5 touches stable file c.py cleanly (mature under horizon=2 once c6, c7 land)
        self.c5 = _commit(self.repo_path, {
            "app/c.py": "def gamma():\n    return 4\n",
        }, "feat: update gamma")
        self.c6 = _commit(self.repo_path, {
            "app/c.py": "def gamma():\n    return 5\n",
        }, "chore: tweak gamma")
        self.c7 = _commit(self.repo_path, {
            "app/c.py": "def gamma():\n    return 6\n",
        }, "docs: refine gamma")

        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo_path), "main", None, None, ())

    def tearDown(self):
        self.tmp.cleanup()

    def test_mines_followup_fix_cycles_reverts_and_maturity(self):
        with closing(sqlite3.connect(self.db)) as connection:
            report = mine(Index(connection), horizon=2)
        by_sha = {row["sha"]: row for row in report["outcomes"]}

        # c1 has followup fix c2 at lag 1 and is mature (pos 1 + 2 <= 6)
        self.assertTrue(by_sha[self.c1]["mature"])
        self.assertEqual(by_sha[self.c1]["followup_fix_count"], 1)
        self.assertEqual(by_sha[self.c1]["min_fix_lag"], 1)
        self.assertIn("followup_fix", by_sha[self.c1]["problem_reasons"])
        self.assertTrue(by_sha[self.c1]["problem_detected"])

        # c3 introduced a call cycle AND was reverted by c4
        self.assertTrue(by_sha[self.c3]["mature"])
        self.assertGreaterEqual(by_sha[self.c3]["new_call_cycles"], 1)
        self.assertTrue(by_sha[self.c3]["reverted"])
        self.assertEqual(by_sha[self.c3]["reverted_by"], self.c4)
        self.assertEqual(by_sha[self.c3]["revert_lag"], 1)
        self.assertIn("new_call_cycle", by_sha[self.c3]["problem_reasons"])
        self.assertIn("reverted", by_sha[self.c3]["problem_reasons"])

        # c6 and c7 are right-censored under horizon=2 (pos 6+2 > 7, 7+2 > 7)
        self.assertTrue(by_sha[self.c5]["mature"])
        self.assertFalse(by_sha[self.c6]["mature"])
        self.assertFalse(by_sha[self.c7]["mature"])

    def test_causal_file_risk_respects_cutoff_and_ranks_risky_files_higher(self):
        with closing(sqlite3.connect(self.db)) as connection:
            report = mine(Index(connection), horizon=2)
        # At cutoff=7, positions <= 5 are mature (c1..c5); c5 is a clean edit on c.py
        risk = causal_file_risk(report, cutoff_position=7)
        self.assertEqual(risk["mature_support"], 5)
        self.assertGreater(risk["files"]["app/a.py"]["risk_score"], risk["files"]["app/c.py"]["risk_score"])
        self.assertEqual(risk["files"]["app/a.py"]["reverts"], 1)
        self.assertGreaterEqual(risk["files"]["app/a.py"]["call_cycles"], 1)
        self.assertTrue(risk["files"]["app/a.py"]["precedents"])

        # At cutoff=2 with horizon=2, NO commit has position + 2 <= 2 (pos 0 excluded) -> 0 mature support
        early_risk = causal_file_risk(report, cutoff_position=2)
        self.assertEqual(early_risk["mature_support"], 0)

    def test_cache_outcomes_persists_additive_table(self):
        report = cache_outcomes(self.db, horizon=2)
        with closing(sqlite3.connect(self.db)) as connection:
            idx = Index(connection)
            count = connection.execute(
                "SELECT COUNT(*) FROM git_advisor_outcomes WHERE scope = ? AND horizon = ?", (".", 2)
            ).fetchone()[0]
            cached = load_cached_outcomes(idx, horizon=2)
            loaded = load_or_mine(idx, horizon=2)
        self.assertEqual(count, len(report["outcomes"]))
        self.assertIsNotNone(cached)
        self.assertTrue(loaded.get("cached"))
        self.assertEqual(loaded["summary"], report["summary"])

    def test_szz_most_recent_touch_style_immunity_and_fixes_trailer(self):
        repo2 = self.root / "repo2"
        repo2.mkdir()
        _git(repo2, "init", "-b", "main")
        _git(repo2, "config", "user.name", "Test")
        _git(repo2, "config", "user.email", "test@example.com")
        _commit(repo2, {"app/x.py": "def f():\n    return 0\n"}, "feat: init")
        older = _commit(repo2, {"app/x.py": "def f():\n    return 1\n"}, "feat: first edit")
        newer = _commit(repo2, {"app/x.py": "def f():\n    return 2\n"}, "feat: second edit")
        style = _commit(repo2, {"app/x.py": "def f():\n    return 2  # formatted\n"}, "style: black")
        # Fix touches x.py AND carries explicit Fixes trailer pointing to `older`
        _commit(repo2, {"app/x.py": "def f():\n    return 3\n"}, f"fix: correct f\n\nFixes: {older[:12]}")
        _commit(repo2, {"app/y.py": "def g():\n    return 1\n"}, "chore: pad 1")
        _commit(repo2, {"app/y.py": "def g():\n    return 2\n"}, "chore: pad 2")
        db2 = self.root / "index2.sqlite"
        write_index(db2, Repository(repo2), "main", None, None, ())
        with closing(sqlite3.connect(db2)) as connection:
            report = mine(Index(connection), horizon=4)
        by_sha = {row["sha"]: row for row in report["outcomes"]}
        # Style commit is never blamed
        self.assertFalse(by_sha[style]["problem_detected"])
        # SZZ attributes file-overlap followup_fix ONLY to `newer` (most recent substantive touch)
        self.assertIn("followup_fix", by_sha[newer]["problem_reasons"])
        self.assertNotIn("followup_fix", by_sha[older]["problem_reasons"])
        # Explicit Fixes: trailer directly attributes `older`
        self.assertIn("explicit_fixes_trailer", by_sha[older]["problem_reasons"])
        self.assertTrue(by_sha[older]["problem_detected"])

    def test_hub_file_requires_symbol_overlap_to_prevent_false_szz_blame(self):
        repo3 = self.root / "repo_hub"
        repo3.mkdir()
        _git(repo3, "init", "-b", "main")
        _git(repo3, "config", "user.name", "Test")
        _git(repo3, "config", "user.email", "test@example.com")

        # Create an 18-function hub file (>= HUB_FILE_SYMBOL_THRESHOLD = 15)
        base_funcs = "\n".join(f"def func_{i}():\n    return {i}\n" for i in range(18))
        _commit(repo3, {"app/hub.py": base_funcs}, "feat: initial hub")
        # Commit A adds helper_a (unrelated to func_17)
        c_unrelated = _commit(repo3, {"app/hub.py": base_funcs + "\ndef helper_a():\n    return func_0()\n"}, "feat: add helper_a")
        # Commit B fixes a completely different symbol (adds helper_b calling func_17, 0 symbol overlap with c_unrelated)
        _commit(repo3, {"app/hub.py": base_funcs + "\ndef helper_a():\n    return func_0()\n\ndef helper_b():\n    return func_17()\n"}, "fix: repair helper_b edge case")
        # Commit C fixes helper_a directly (symbol overlap on helper_a -> SHOULD blame c_unrelated!)
        _commit(repo3, {"app/hub.py": base_funcs + "\ndef helper_a():\n    return func_1()\n\ndef helper_b():\n    return func_17()\n"}, "fix: fix helper_a return target")
        _commit(repo3, {"app/pad.py": "def p():\n    return 1\n"}, "chore: pad 1")
        _commit(repo3, {"app/pad.py": "def p():\n    return 2\n"}, "chore: pad 2")

        db3 = self.root / "hub.sqlite"
        write_index(db3, Repository(repo3), "main", None, None, ())
        with closing(sqlite3.connect(db3)) as connection:
            report = mine(Index(connection), horizon=4)
        by_sha = {row["sha"]: row for row in report["outcomes"]}
        fixes = by_sha[c_unrelated]["followup_fixes"]
        # Must NOT blame c_unrelated for the unrelated helper_b fix (0 symbol overlap on hub file)
        self.assertFalse(any("helper_b" in f["subject"] for f in fixes))
        # MUST blame c_unrelated for the helper_a fix (direct symbol overlap!)
        self.assertTrue(any("helper_a" in f["subject"] and f["overlap_symbol_count"] >= 1 for f in fixes))


if __name__ == "__main__":
    unittest.main()
