from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

from git_advisor.__main__ import main
from git_advisor.advise import SCHEMA, advise
from git_advisor.git import Repository
from git_advisor.index import Index, write_index
from git_advisor.viewer import Viewer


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


class AdviseEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_path = self.root / "repo"
        self.repo_path.mkdir()
        _git(self.repo_path, "init", "-b", "main")
        _git(self.repo_path, "config", "user.name", "Test")
        _git(self.repo_path, "config", "user.email", "test@example.com")

        _commit(self.repo_path, {
            "src/auth/session.py": "def check_session(tok):\n    return bool(tok)\n",
            "src/api/routes.py": "from src.auth.session import check_session\n\ndef login(tok):\n    return check_session(tok)\n",
            "src/billing/tax.py": "def calc_tax(x):\n    return x * 0.2\n",
        }, "feat: bootstrap auth and billing")
        _commit(self.repo_path, {
            "src/auth/session.py": "def check_session(tok):\n    return len(tok) > 3\n\ndef refresh_session(tok):\n    return check_session(tok)\n",
            "src/api/routes.py": "from src.auth.session import check_session, refresh_session\n\ndef login(tok):\n    return refresh_session(tok)\n",
        }, "feat: add session refresh to login route")
        _commit(self.repo_path, {
            "src/auth/session.py": "def check_session(tok):\n    return isinstance(tok, str) and len(tok) > 3\n\ndef refresh_session(tok):\n    return check_session(tok)\n",
        }, "fix: guard non-string session token")
        _commit(self.repo_path, {
            "src/billing/tax.py": "def calc_tax(x):\n    return round(x * 0.2, 2)\n",
        }, "fix: round billing tax")
        _commit(self.repo_path, {
            "src/auth/session.py": "def check_session(tok):\n    return isinstance(tok, str) and len(tok.strip()) > 3\n\ndef refresh_session(tok):\n    return check_session(tok)\n",
            "src/api/routes.py": "from src.auth.session import check_session, refresh_session\n\ndef login(tok):\n    return check_session(tok) and refresh_session(tok)\n",
        }, "fix: strip whitespace in session check")
        _commit(self.repo_path, {
            "src/billing/tax.py": "def calc_tax(x, rate=0.2):\n    return round(x * rate, 2)\n",
        }, "feat: configurable tax rate")

        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo_path), "main", None, None, ())

    def tearDown(self):
        self.tmp.cleanup()

    def test_advise_returns_complete_signed_packet_from_natural_language_only(self):
        with closing(sqlite3.connect(self.db)) as connection:
            packet = advise(Index(connection), "fix session token expiry during login", horizon=2, include_llm_context=True)

        self.assertEqual(packet["schema"], SCHEMA)
        self.assertEqual(len(packet["packet_sha256"]), 64)
        self.assertTrue(packet["grounding"]["inferred_anchors"])
        self.assertEqual(packet["grounding"]["confidence"], "high")
        top_paths = [row["path"] for row in packet["impact"]["files"]]
        self.assertIn("src/auth/session.py", top_paths[:2])
        self.assertIn("src/api/routes.py", top_paths[:2])
        self.assertTrue(packet["impact"]["subsystems"])
        self.assertEqual(packet["blast_radius"]["status"], "available")
        self.assertGreaterEqual(packet["blast_radius"]["size_interval"][1], packet["blast_radius"]["size_interval"][0])
        self.assertIn(packet["problem_risk"]["level"], {"low", "moderate", "high"})
        self.assertIn(packet["confidence_gate"]["status"], {"confident", "caution", "abstain"})
        budget = packet["llm_context"]["token_budget"]
        self.assertGreater(budget["compact_tokens_est"], 0)
        self.assertGreater(budget["full_packet_tokens_est"], budget["compact_tokens_est"])

    def test_cli_advise_and_mine_outcomes_and_viewer_api(self):
        out_path = self.root / "advisory.json"
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = main(["--db", str(self.db), "advise", "update session token check", "--horizon", "2", "--output", str(out_path)])
        self.assertEqual(code, 0)
        summary = json.loads(buf.getvalue())
        self.assertEqual(summary["schema"], SCHEMA)
        self.assertTrue(out_path.is_file())

        buf2 = io.StringIO()
        with patch("sys.stdout", buf2):
            code2 = main(["--db", str(self.db), "mine-outcomes", "--horizon", "2", "--cache"])
        self.assertEqual(code2, 0)
        mined = json.loads(buf2.getvalue())
        self.assertTrue(mined["cached"])
        self.assertGreaterEqual(mined["summary"]["problem_commits"], 1)

        # Verify POST /api/advise works even in --forecast-only agent mode
        server = Viewer(self.db, 0, forecast_only=True)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = json.dumps({"intent": "fix session token expiry", "horizon": 2}).encode("utf-8")
            req = Request(
                f"{server.url}/api/advise",
                data=body,
                headers={"Content-Type": "application/json", "Origin": server.url, "Host": server.host},
                method="POST",
            )
            with urlopen(req, timeout=10) as response:
                api_result = json.loads(response.read().decode("utf-8"))
            self.assertEqual(api_result["schema"], SCHEMA)
            self.assertIn("src/auth/session.py", [row["path"] for row in api_result["impact"]["files"]])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_freshness_dirty_file_and_new_commit_surface_in_llm_context(self):
        with closing(sqlite3.connect(self.db)) as connection:
            clean = advise(Index(connection), "fix session token expiry during login", horizon=2,
                           include_llm_context=True)
        self.assertNotIn("freshness", clean["llm_context"])

        dirty = self.repo_path / "src/auth/session.py"
        dirty.write_text(dirty.read_text(encoding="utf-8") + "\n# local edit\n", encoding="utf-8")
        (self.repo_path / "notes.txt").write_text("unrelated\n", encoding="utf-8")
        with closing(sqlite3.connect(self.db)) as connection:
            dirty_packet = advise(Index(connection), "fix session token expiry during login", horizon=2,
                                  include_llm_context=True)
        self.assertIn("src/auth/session.py", dirty_packet["llm_context"]["freshness"]["stale_focus_files"])
        self.assertNotIn("notes.txt", dirty_packet["llm_context"]["freshness"]["stale_focus_files"])

        _commit(self.repo_path, {
            "src/auth/session.py": "def check_session(tok):\n    return isinstance(tok, str) and len(tok.strip()) > 4\n\n"
                                   "def refresh_session(tok):\n    return check_session(tok)\n",
        }, "fix: stricter session token length")
        with closing(sqlite3.connect(self.db)) as connection:
            stale = advise(Index(connection), "fix session token expiry during login", horizon=2,
                           include_llm_context=True)
        self.assertEqual(stale["llm_context"]["freshness"]["commits_behind"], 1)

    def test_worktree_mismatch_and_detached_freshness(self):
        from git_advisor.application.freshness import check_index_freshness

        repo = self.root / "wt_repo"
        repo.mkdir()
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.name", "Test")
        _git(repo, "config", "user.email", "test@example.com")
        _commit(repo, {"src/app.py": "def run():\n    return 1\n"}, "feat: app")
        _commit(repo, {"src/app.py": "def run():\n    return 2\n"}, "fix: app value")
        db = self.root / "wt.sqlite"
        write_index(db, Repository(repo), "main", None, None, ())
        worktree = self.root / "linked_wt"
        _git(repo, "worktree", "add", str(worktree), "-b", "wt-branch")
        with closing(sqlite3.connect(db)) as connection:
            report = check_index_freshness(Index(connection), {"src/app.py"}, cwd=worktree)
        self.assertTrue(report["worktree_mismatch"])
        self.assertEqual(report["status"], "stale")

        import json
        with closing(sqlite3.connect(db)) as connection:
            settings = json.loads(connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()[0])
            settings["source_name"] = str(self.root / "gone_repo")
            settings["source_key"] = str(self.root / "gone_repo" / ".git")
            connection.execute("UPDATE git_advisor_index SET settings = ? WHERE id = 1",
                               (json.dumps(settings, separators=(",", ":"), sort_keys=True),))
            connection.commit()
        with closing(sqlite3.connect(db)) as connection:
            detached = check_index_freshness(Index(connection), {"src/app.py"}, cwd=self.root)
        self.assertEqual(detached["status"], "detached")

    def test_dynamic_boundaries_and_snippets_are_opt_in_and_capped(self):
        repo = self.root / "dynamic_repo"
        repo.mkdir()
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.name", "Test")
        _git(repo, "config", "user.email", "test@example.com")
        loader = (
            "import importlib\n\n"
            "def load_plugin(name):\n"
            "    module = importlib.import_module('plugins.save')\n"
            "    handler = getattr(module, 'save_order')\n"
            "    # getattr(module, 'commented_out')\n"
            "    note = \"getattr(module, 'string_literal')\"\n"
            "    return handler\n"
        )
        _commit(repo, {"src/loader.py": loader, "src/main.py": "def main():\n    return 1\n"},
                "feat: dynamic plugin loader")
        _commit(repo, {"src/loader.py": loader + "\n# tweak\n"}, "refactor: loader comment")
        db = self.root / "dynamic.sqlite"
        write_index(db, Repository(repo), "main", None, None, ())
        with closing(sqlite3.connect(db)) as connection:
            packet = advise(Index(connection), "load plugin getattr handler", horizon=2,
                            include_llm_context=True, include_snippets=True)
        warnings = packet["coverage"].get("dynamic_boundaries", [])
        kinds = {(item["kind"], item["key"]) for item in warnings}
        self.assertIn(("import_module", "plugins.save"), kinds)
        self.assertIn(("getattr", "save_order"), kinds)
        self.assertFalse(any(item["key"] in {"commented_out", "string_literal"} for item in warnings))
        flat_warnings = packet["llm_context"].get("coverage_warnings", [])
        self.assertTrue(any(entry.startswith("dynamic:getattr@src/loader.py:") and "save_order" in entry
                            for entry in flat_warnings))
        snippets = packet["llm_context"]["snippets"]
        self.assertTrue(snippets)
        self.assertLessEqual(sum(len(item["text"]) for item in snippets), 18000)
        self.assertTrue(all("\t" in line for line in snippets[0]["text"].splitlines()))

        with closing(sqlite3.connect(db)) as connection:
            default_packet = advise(Index(connection), "load plugin getattr handler", horizon=2,
                                    include_llm_context=True)
        self.assertNotIn("snippets", default_packet)
        self.assertNotIn("snippets", default_packet["llm_context"])

    def test_js_dynamic_boundaries_ignore_string_literals_and_comments(self):
        from git_advisor.application.dynamic_boundaries import detect_dynamic_boundaries

        js_src = (
            "const msg = \"bus.emit('inside_string')\";\n"
            "const doc = `handlers['inside_template']()`;\n"
            "// bus.emit('inside_line_comment')\n"
            "/* handlers['inside_block_comment']() */\n"
            "bus.emit('real_event', payload);\n"
            "handlers['save'](data);\n"
        )
        found = detect_dynamic_boundaries("src/bus.ts", js_src)
        keys = {(item["kind"], item["key"]) for item in found}
        self.assertEqual(keys, {("emit", "real_event"), ("subscript_call", "save")})

    def test_freshness_detects_amended_head_and_git_mv_rename(self):
        from git_advisor.application.freshness import check_index_freshness

        repo = self.root / "amend_repo"
        repo.mkdir()
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.name", "Test")
        _git(repo, "config", "user.email", "test@example.com")
        _commit(repo, {"src/alpha.py": "def a():\n    return 1\n"}, "feat: alpha")
        db = self.root / "amend.sqlite"
        write_index(db, Repository(repo), "main", None, None, ())

        # Stage a rename (git mv) and verify the old path is preserved intact in stale_focus_files
        _git(repo, "mv", "src/alpha.py", "src/beta.py")
        with closing(sqlite3.connect(db)) as connection:
            renamed = check_index_freshness(Index(connection), {"src/alpha.py", "src/beta.py"})
        self.assertEqual(renamed["status"], "stale")
        self.assertIn("src/alpha.py", renamed["stale_focus_files"])
        self.assertIn("src/beta.py", renamed["stale_focus_files"])

        # Reset rename, then amend HEAD (head != tip, commits_behind == 0 -> diverged must mark stale!)
        _git(repo, "reset", "--hard", "HEAD")
        (repo / "src" / "alpha.py").write_text("def a():\n    return 2\n", encoding="utf-8")
        _git(repo, "add", "src/alpha.py")
        _git(repo, "commit", "--amend", "-m", "feat: alpha amended")
        with closing(sqlite3.connect(db)) as connection:
            amended = check_index_freshness(Index(connection), {"src/alpha.py"})
        self.assertEqual(amended["status"], "stale")
        self.assertTrue(amended.get("diverged"))


if __name__ == "__main__":
    unittest.main()
