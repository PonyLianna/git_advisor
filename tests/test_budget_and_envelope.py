from contextlib import closing
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from git_advisor.__main__ import main
from git_advisor.application import advise, optimize_structure, select_tests
from git_advisor.interfaces.mcp.server import McpServer
from git_advisor.application.budget import BudgetUnit, FILE_SHARE_PERCENT, fit_units, sanitize_secrets
from git_advisor.application.context_pack import estimate_tokens
from git_advisor.domain.envelope import SCHEMA as ENVELOPE_SCHEMA, TIERS, build_envelope, confidence_factors, confidence_tier
from git_advisor.core.git import Repository
from git_advisor.core.index import Index, write_index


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


class BudgetTests(unittest.TestCase):
    def test_fit_units_respects_budget_and_degrades_full_skeleton_dropped(self):
        units = [
            BudgetUnit(id="u1", full="a" * 400, skeleton="s" * 10, group="g1"),
            BudgetUnit(id="u2", full="b" * 400, skeleton="s" * 10, group="g2"),
            BudgetUnit(id="u3", full="c" * 400, skeleton="s" * 10, group="g3"),
        ]
        full_texts = {unit.id: unit.full for unit in units}
        skeleton_texts = {unit.id: unit.skeleton for unit in units}

        for max_tokens in (1200, 250, 150, 50, 10, 7, 5, 1):
            fitted = fit_units(units, max_tokens)
            rendered = "\n".join(item["text"] for item in fitted["items"] if item["text"])
            self.assertLessEqual(estimate_tokens(rendered), max_tokens)
            self.assertEqual(fitted["tokens"], estimate_tokens(rendered))
            for item in fitted["items"]:
                self.assertIn(item["level"], {"full", "skeleton", "dropped"})
                if item["level"] == "full":
                    self.assertEqual(item["text"], full_texts[item["id"]])
                elif item["level"] == "skeleton":
                    self.assertEqual(item["text"], skeleton_texts[item["id"]])
                else:
                    self.assertEqual(item["text"], "")
            if any(item["level"] != "full" for item in fitted["items"]):
                self.assertIsNotNone(fitted["truncation"])
                self.assertTrue(fitted["truncation"]["next_call"])
            else:
                self.assertIsNone(fitted["truncation"])

        # Degrade lowest-priority units first: u3 becomes skeleton while u1/u2 stay full
        fitted = fit_units(units, 250)
        self.assertEqual([item["level"] for item in fitted["items"]], ["full", "full", "skeleton"])
        self.assertEqual(fitted["truncation"]["degraded_units"], ["u3"])
        self.assertEqual(fitted["truncation"]["dropped_units"], [])

        # Dropping starts only after all units passed through skeleton
        fitted = fit_units(units, 7)
        levels = [item["level"] for item in fitted["items"]]
        self.assertEqual(levels, ["skeleton", "skeleton", "dropped"])
        self.assertEqual(fitted["truncation"]["dropped_units"], ["u3"])
        fitted = fit_units(units, 5)
        self.assertEqual([item["level"] for item in fitted["items"]], ["skeleton", "dropped", "dropped"])
        custom = {"tool": "git_advisor_advise", "arguments": {"intent": "x"}}
        fitted = fit_units(units, 5, next_call=custom)
        self.assertEqual(fitted["truncation"]["next_call"], custom)

    def test_one_large_file_is_capped_by_file_share_percent(self):
        small = BudgetUnit(id="small.py", full="b" * 40, skeleton="small skel", group="small.py")
        huge = BudgetUnit(id="huge.py", full="a" * 400, skeleton="huge skel", group="huge.py")
        fitted = fit_units([small, huge], 100)
        share_limit = 100 * FILE_SHARE_PERCENT / 100.0
        self.assertEqual(fitted["items"][0]["level"], "full")
        self.assertEqual(fitted["items"][1]["level"], "skeleton")
        self.assertIn("huge.py", fitted["truncation"]["degraded_units"])
        self.assertLessEqual(estimate_tokens(fitted["items"][1]["text"]), share_limit)

    def test_single_file_is_not_compressed_by_multi_file_share_cap(self):
        sole = BudgetUnit(id="sole.py", full="a" * 340, skeleton="sole skel", group="sole.py")
        # 340 chars ~= 85 tokens, which is > 70% of 100 but <= 100 and is the ONLY group
        fitted = fit_units([sole], 100)
        self.assertEqual(fitted["items"][0]["level"], "full")
        self.assertIsNone(fitted["truncation"])

    def test_empty_units_and_negative_budget(self):
        self.assertEqual(fit_units([], 10)["truncation"], None)
        with self.assertRaises(ValueError):
            fit_units([], -1)


class EnvelopeAndSecretsTests(unittest.TestCase):
    def test_confidence_tiers_and_factors(self):
        self.assertEqual(confidence_tier(confidence_gate={"status": "confident", "reasons": []},
                                         grounding_confidence="high", problem_risk={"level": "low"},
                                         coverage_gaps=0), "high")
        self.assertEqual(confidence_tier(confidence_gate={"status": "confident", "reasons": []},
                                         grounding_confidence="high", problem_risk={"level": "low"},
                                         coverage_gaps=1), "medium")
        self.assertEqual(confidence_tier(confidence_gate={"status": "caution", "reasons": ["wide_uncertainty_interval"]},
                                         grounding_confidence="low"), "low")
        self.assertEqual(confidence_tier(confidence_gate={"status": "abstain", "reasons": ["no_grounding_match"]},
                                         grounding_confidence="none"), "speculative")
        observed = {
            confidence_tier(confidence_gate={"status": "confident", "reasons": []}, grounding_confidence="high"),
            confidence_tier(confidence_gate={"status": "caution", "reasons": ["x"]}, grounding_confidence="high"),
            confidence_tier(confidence_gate={"status": "caution", "reasons": ["x"]}, grounding_confidence="low"),
            confidence_tier(confidence_gate={"status": "abstain", "reasons": ["x"]}, grounding_confidence="none"),
        }
        self.assertEqual(observed, set(TIERS))

        factors = confidence_factors(
            confidence_gate={"status": "caution", "reasons": ["low_grounding_confidence"]},
            grounding_confidence="low", coverage_gaps=2, risk_level="high",
            freshness={"commits_behind": 1}, )
        self.assertTrue(all({"factor", "status", "impact"} <= set(item) for item in factors))
        by_factor = {item["factor"]: item for item in factors}
        self.assertIn("grounding", by_factor)
        self.assertIn("parser_coverage_gap", by_factor)
        self.assertIn("index_freshness", by_factor)

        fresh = build_envelope(confidence_gate={"status": "confident", "reasons": []},
                               grounding_confidence="high", problem_risk={"level": "low"})
        self.assertEqual(fresh["schema"], ENVELOPE_SCHEMA)
        self.assertNotIn("freshness", fresh)
        self.assertNotIn("truncation", fresh)
        stale = build_envelope(confidence_gate={"status": "confident", "reasons": []},
                               grounding_confidence="high",
                               freshness={"status": "stale", "commits_behind": 1},
                               truncation={"dropped_units": ["a"], "next_call": {"tool": "x"}})
        self.assertEqual(stale["freshness"]["commits_behind"], 1)
        self.assertIn("truncation", stale)
        self.assertEqual(stale["suggested_next_calls"], [{"tool": "x"}])

    def test_secret_redaction(self):
        raw = (
            "token=ghp_abcdefghijklmnopqrstuvwxyz0123456789 "
            "key=sk-abcdefghijklmnopqrstuvwxyz123456 "
            "aws=AKIAABCDEFGHIJKLMNOP "
            "Authorization: Bearer abcdef1234567890\n"
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n"
            "normal text stays"
        )
        cleaned = sanitize_secrets(raw)
        for forbidden in ("ghp_abc", "sk-abc", "AKIAABCDEFGHIJKLMNOP", "abcdef1234567890", "MIIEowIBAAKCAQEA"):
            self.assertNotIn(forbidden, cleaned)
        self.assertIn("normal text stays", cleaned)
        self.assertIn("[REDACTED]", cleaned)


class StageThreeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-b", "main")
        _git(self.repo, "config", "user.name", "Test")
        _git(self.repo, "config", "user.email", "test@example.com")
        secret_loader = (
            "import importlib\n\n"
            "def load_plugin(name):\n"
            "    api_key = 'sk-abcdefghijklmnopqrstuvwxyz123456'\n"
            "    token = 'ghp_abcdefghijklmnopqrstuvwxyz0123456789'\n"
            "    return getattr(importlib.import_module('plugins.save'), 'save_order')\n"
        )
        _commit(self.repo, {
            "src/loader.py": secret_loader,
            "src/app.py": "from src.loader import load_plugin\n\ndef run(name):\n    return load_plugin(name)\n",
        }, "feat: plugin loader")
        _commit(self.repo, {
            "src/app.py": "from src.loader import load_plugin\n\ndef run(name):\n    return load_plugin(name.strip())\n",
        }, "fix: strip plugin name")
        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo), "main", None, None, ())

    def tearDown(self):
        self.tmp.cleanup()

    def test_advise_envelope_and_redacted_budgeted_snippets(self):
        with closing(sqlite3.connect(self.db)) as connection:
            packet = advise(Index(connection), "load plugin save order", horizon=2,
                            include_llm_context=True, include_snippets=True)
        self.assertEqual(packet["envelope"]["schema"], ENVELOPE_SCHEMA)
        self.assertIn(packet["envelope"]["confidence_tier"], TIERS)
        self.assertTrue(packet["envelope"]["confidence_factors"])
        snippets = packet["snippets"]
        self.assertTrue(snippets)
        rendered = "\n".join(item["text"] for item in snippets)
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwxyz123456", rendered)
        self.assertNotIn("ghp_abcdefghijklmnopqrstuvwxyz0123456789", rendered)
        self.assertIn("[REDACTED]", rendered)
        self.assertLessEqual(estimate_tokens(rendered), 2000)

        with closing(sqlite3.connect(self.db)) as connection:
            budget = advise(Index(connection), "fix app run", horizon=2, include_llm_context=True)
        self.assertLessEqual(budget["llm_context"]["token_budget"]["compact_tokens_est"], 350)
        self.assertIn("confidence_tier", budget["llm_context"])

    def test_optimize_structure_and_select_tests_include_envelope(self):
        with closing(sqlite3.connect(self.db)) as connection:
            structure = optimize_structure(Index(connection), horizon=2)
            tests = select_tests(Index(connection), touched_files=("src/app.py",))
        self.assertIn("envelope", structure)
        self.assertEqual(structure["envelope"]["schema"], ENVELOPE_SCHEMA)
        self.assertIn("envelope", tests)
        self.assertEqual(tests["envelope"]["schema"], ENVELOPE_SCHEMA)

    def test_mcp_presets_limit_tools_and_reject_hidden_tools(self):
        server = McpServer(self.db, default_scope="src", preset="minimal")
        names = [tool["name"] for tool in server.tools()]
        self.assertTrue(3 <= len(names) <= 4)
        self.assertIn("git_advisor_advise", names)
        self.assertIn("git_advisor_explore", names)
        self.assertNotIn("git_advisor_verify_refactor", names)
        listed = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        self.assertEqual([tool["name"] for tool in listed["result"]["tools"]], names)
        blocked = server.handle_message({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "git_advisor_verify_refactor", "arguments": {"candidate_id": "dead-1"}},
        })
        self.assertTrue(blocked["result"]["isError"])
        self.assertIn("preset", blocked["result"]["content"][0]["text"])
        read_only = McpServer(self.db, read_only=True, preset="full")
        self.assertEqual(len(read_only.tools()), 6)

    def test_central_index_cache_isolates_same_named_repos_and_uses_wal(self):
        cache_root = self.root / "cache"
        workdir = self.root / "empty_cwd"
        workdir.mkdir()
        repos = []
        for parent in ("one", "two"):
            repo = self.root / parent / "app"
            repo.mkdir(parents=True)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.com")
            _commit(repo, {"src/a.py": "def run():\n    return 1\n"}, "feat: initial")
            repos.append(repo)
        old_cwd = os.getcwd()
        os.chdir(workdir)
        try:
            with patch.dict(os.environ, {"GIT_ADVISOR_INDEX_CACHE_DIR": str(cache_root)}):
                for repo in repos:
                    out = io.StringIO()
                    with patch("sys.stdout", out):
                        self.assertEqual(main(["index", str(repo)]), 0)
        finally:
            os.chdir(old_cwd)
        cached = sorted(cache_root.glob("app-*.sqlite"))
        self.assertEqual(len(cached), 2)
        with closing(sqlite3.connect(cached[0])) as connection:
            self.assertEqual(connection.execute("PRAGMA journal_mode").fetchone()[0].lower(), "wal")
            count = connection.execute("SELECT COUNT(*) FROM git_advisor_snapshots").fetchone()[0]
        self.assertEqual(count, 1)
        with closing(sqlite3.connect(cached[0].resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM git_advisor_snapshots").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
