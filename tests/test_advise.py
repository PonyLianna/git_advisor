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


if __name__ == "__main__":
    unittest.main()
