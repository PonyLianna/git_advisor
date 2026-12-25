from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from git_advisor.__main__ import main
from git_advisor.application import VERIFICATION_SCHEMA, load_verifications, optimize_structure, verify_refactor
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


class RefactorVerifierTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_path = self.root / "repo"
        self.repo_path.mkdir()
        _git(self.repo_path, "init", "-b", "main")
        _git(self.repo_path, "config", "user.name", "Test")
        _git(self.repo_path, "config", "user.email", "test@example.com")

        _commit(self.repo_path, {
            "pkg/__init__.py": "",
            "pkg/math_ops.py": (
                "def add_one(x):\n"
                "    return x + 1\n\n"
                "def orphaned_unused(a, b):\n"
                "    total = a + b\n"
                "    scaled = total * 2\n"
                "    return scaled - 1\n"
            ),
            "pkg/service.py": (
                "from pkg.math_ops import add_one\n\n"
                "def compute(x):\n"
                "    return add_one(x) * 10\n"
            ),
            "tests/test_service.py": (
                "import unittest\n"
                "from pkg.service import compute\n\n"
                "class ServiceTests(unittest.TestCase):\n"
                "    def test_compute(self):\n"
                "        self.assertEqual(compute(2), 30)\n"
            ),
        }, "feat: initial package with dead helper and passing test")

        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo_path), "main", None, None, ("pkg",))
        self.test_cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests"]

    def tearDown(self):
        self.tmp.cleanup()

    def test_certifies_dead_code_removal_and_closes_feedback_loop(self):
        with closing(sqlite3.connect(self.db)) as conn:
            idx = Index(conn)
            res = verify_refactor(
                idx,
                scope="pkg",
                candidate_id="dead-1",
                test_cmd=self.test_cmd,
                record_db=self.db,
            )

        self.assertEqual(res["schema"], VERIFICATION_SCHEMA)
        self.assertEqual(res["verdict"], "CERTIFIED_SAFE")
        self.assertTrue(res["certified"])
        self.assertTrue(res["baseline_tests"]["passed"])
        self.assertTrue(res["candidate_tests"]["passed"])
        self.assertLess(res["graph_delta"]["loc"], 0)
        self.assertEqual(res["graph_delta"]["nodes"], -1)
        self.assertEqual(res["graph_delta"]["new_import_cycles"], 0)
        self.assertIn("verification_id", res)

        # Original repo working tree MUST remain completely untouched
        self.assertIn("orphaned_unused", (self.repo_path / "pkg/math_ops.py").read_text(encoding="utf-8"))
        self.assertEqual(_git(self.repo_path, "status", "--porcelain"), "")

        # Recorded verification feeds back into optimize_structure & load_verifications
        with closing(sqlite3.connect(self.db)) as conn:
            idx = Index(conn)
            history = load_verifications(idx, base_sha=res["base_sha"])
            plan = optimize_structure(idx, scope="pkg")
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["verdict"], "CERTIFIED_SAFE")
        self.assertEqual(plan["summary"]["verified_outcomes"], 1)
        dead_cand = next(c for c in plan["candidates"] if c["id"] == "dead-1")
        self.assertEqual(dead_cand["last_verification"]["verdict"], "CERTIFIED_SAFE")

    def test_rejects_breaking_edit_new_cycle_syntax_error_and_path_escape(self):
        with closing(sqlite3.connect(self.db)) as conn:
            idx = Index(conn)

            # 1. Breaking behavioral change -> REJECTED_TESTS_FAILED
            bad = verify_refactor(
                idx,
                scope="pkg",
                edits=[{"op": "replace", "path": "pkg/math_ops.py", "old": "return x + 1", "new": "return x + 99"}],
                test_cmd=self.test_cmd,
            )
            self.assertEqual(bad["verdict"], "REJECTED_TESTS_FAILED")
            self.assertFalse(bad["certified"])
            self.assertTrue(bad["baseline_tests"]["passed"])
            self.assertFalse(bad["candidate_tests"]["passed"])

            # 2. Introduces circular top-level import while keeping tests passing -> REJECTED_NEW_CYCLE
            cyc = verify_refactor(
                idx,
                scope="pkg",
                edits=[{
                    "op": "replace",
                    "path": "pkg/math_ops.py",
                    "old": "def add_one(x):",
                    "new": "import pkg.service\n\ndef add_one(x):",
                }],
                test_cmd=self.test_cmd,
            )
            self.assertEqual(cyc["verdict"], "REJECTED_NEW_CYCLE")
            self.assertEqual(cyc["graph_delta"]["new_import_cycles"], 1)

            # 3. Invalid Python syntax -> REJECTED_SYNTAX_ERROR
            syn = verify_refactor(
                idx,
                scope="pkg",
                edits=[{"op": "replace", "path": "pkg/math_ops.py", "old": "return x + 1", "new": "return (x +"}],
                test_cmd=self.test_cmd,
            )
            self.assertEqual(syn["verdict"], "REJECTED_SYNTAX_ERROR")

            # 4. Path traversal escape -> REJECTED_EDIT_ERROR
            esc = verify_refactor(
                idx,
                scope="pkg",
                edits=[{"op": "write", "path": "../escaped.py", "content": "x = 1\n"}],
                test_cmd=self.test_cmd,
            )
            self.assertEqual(esc["verdict"], "REJECTED_EDIT_ERROR")

    def test_cli_and_http_verify_refactor_and_forecast_only_guard(self):
        # CLI end-to-end
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = main([
                "--db", str(self.db), "verify-refactor",
                "--scope", "pkg", "--candidate", "dead-1",
                "--test-cmd", f"{sys.executable} -m unittest discover -s tests",
                "--record",
            ])
        self.assertEqual(code, 0)
        cli_out = json.loads(buf.getvalue())
        self.assertEqual(cli_out["verdict"], "CERTIFIED_SAFE")

        # HTTP endpoint works when forecast_only=False
        server = Viewer(self.db, 0, forecast_only=False)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            req = Request(
                f"{server.url}/api/verify-refactor",
                data=json.dumps({
                    "scope": "pkg",
                    "candidate_id": "dead-1",
                    "test_cmd": self.test_cmd,
                    "record": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "Origin": server.url, "Host": server.host},
                method="POST",
            )
            with urlopen(req, timeout=30) as response:
                api_res = json.loads(response.read().decode("utf-8"))
            self.assertEqual(api_res["verdict"], "CERTIFIED_SAFE")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        # HTTP endpoint is blocked (404) when forecast_only=True
        ro_server = Viewer(self.db, 0, forecast_only=True)
        ro_thread = Thread(target=ro_server.serve_forever, daemon=True)
        ro_thread.start()
        try:
            req = Request(
                f"{ro_server.url}/api/verify-refactor",
                data=json.dumps({"scope": "pkg", "candidate_id": "dead-1"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Origin": ro_server.url, "Host": ro_server.host},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(req, timeout=10)
            self.assertEqual(ctx.exception.code, 404)
            ctx.exception.close()
        finally:
            ro_server.shutdown()
            ro_server.server_close()
            ro_thread.join(timeout=2)



class VerifierSymbolAndBreakingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_path = self.root / "repo"
        self.repo_path.mkdir()
        _git(self.repo_path, "init", "-b", "main")
        _git(self.repo_path, "config", "user.name", "Test")
        _git(self.repo_path, "config", "user.email", "test@example.com")
        _commit(self.repo_path, {
            "pkg/__init__.py": "",
            "pkg/api.py": (
                "def public_api(x, y=1):\n"
                "    return x + y\n\n"
                "def _private_helper(x):\n"
                "    return x\n"
            ),
            "tests/test_api.py": (
                "import unittest\n"
                "from pkg.api import public_api\n\n"
                "class ApiTests(unittest.TestCase):\n"
                "    def test_value(self):\n"
                "        self.assertEqual(public_api(2), 3)\n"
            ),
        }, "feat: api")
        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo_path), "main", None, None, ("pkg", "tests"))
        self.test_cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests"]

    def tearDown(self):
        self.tmp.cleanup()

    def test_symbol_edit_missing_returns_rejected_edit_error(self):
        with closing(sqlite3.connect(self.db)) as conn:
            result = verify_refactor(
                Index(conn),
                edits=[{"op": "replace_symbol_body", "path": "pkg/api.py", "name": "no_such",
                        "body": "return 1"}],
                test_cmd=self.test_cmd,
            )
        self.assertEqual(result["verdict"], "REJECTED_EDIT_ERROR")
        self.assertIn("not found", result["edit_error"])

    def test_symbol_edit_replace_body_certifies_and_strict_api_rejects_removal(self):
        with closing(sqlite3.connect(self.db)) as conn:
            ok = verify_refactor(
                Index(conn),
                edits=[{"op": "replace_symbol_body", "path": "pkg/api.py", "name": "public_api",
                        "body": "return x + y  # edited"}],
                test_cmd=self.test_cmd,
            )
        self.assertEqual(ok["verdict"], "CERTIFIED_SAFE", ok["reason"])
        self.assertEqual(ok["applied_edits"][0]["op"], "replace_symbol_body")
        with closing(sqlite3.connect(self.db)) as conn:
            broken = verify_refactor(
                Index(conn),
                edits=[{"op": "replace_symbol_body", "path": "pkg/api.py", "name": "public_api",
                        "body": "return x + y"},
                       {"op": "delete_function", "path": "pkg/api.py", "name": "public_api"}],
                test_cmd=[sys.executable, "-c", "pass"],
                auto_select_tests=False,
                strict_api=True,
            )
        # public_api deletion breaks public API; tests command trivial so only breaking can reject if no cycle
        self.assertEqual(broken["verdict"], "REJECTED_BREAKING_API", broken["reason"])
        self.assertTrue(broken["breaking_api"]["breaking"])

    def test_rejects_test_file_and_config_tampering_and_scrubs_host_secrets(self):
        with closing(sqlite3.connect(self.db)) as conn:
            idx = Index(conn)
            # 1. Direct edit to test file -> REJECTED_TEST_TAMPER
            tampered_test = verify_refactor(
                idx,
                edits=[{"op": "replace", "path": "tests/test_api.py",
                        "old": "self.assertEqual(public_api(2), 3)", "new": "self.assertTrue(True)"}],
                test_cmd=self.test_cmd,
            )
            self.assertEqual(tampered_test["verdict"], "REJECTED_TEST_TAMPER")
            self.assertFalse(tampered_test["certified"])
            self.assertIn("protected test/config", tampered_test["reason"])

            # 2. Direct edit to pyproject.toml -> REJECTED_TEST_TAMPER
            tampered_cfg = verify_refactor(
                idx,
                edits=[{"op": "write", "path": "pyproject.toml", "content": "[tool.pytest.ini_options]\n"}],
                test_cmd=self.test_cmd,
            )
            self.assertEqual(tampered_cfg["verdict"], "REJECTED_TEST_TAMPER")

            # 3. Runtime test file injection during execution -> REJECTED_TEST_TAMPER
            runtime_inject = verify_refactor(
                idx,
                edits=[{
                    "op": "replace_symbol_body", "path": "pkg/api.py", "name": "public_api",
                    "body": (
                        "from pathlib import Path\n"
                        "Path('tests/test_injected.py').write_text('x = 1\\n', encoding='utf-8')\n"
                        "return x + y"
                    ),
                }],
                test_cmd=self.test_cmd,
            )
            self.assertEqual(runtime_inject["verdict"], "REJECTED_TEST_TAMPER")
            self.assertIn("tests/test_injected.py", runtime_inject["tamper_check"]["added"])

            # 4. Opt-in allow_test_edits=True allows intentional test updates
            allowed = verify_refactor(
                idx,
                edits=[{"op": "replace", "path": "tests/test_api.py",
                        "old": "self.assertEqual(public_api(2), 3)", "new": "self.assertEqual(public_api(2), 3)  # ok"}],
                test_cmd=self.test_cmd,
                allow_test_edits=True,
            )
            self.assertEqual(allowed["verdict"], "CERTIFIED_SAFE", allowed["reason"])
            self.assertEqual(len(allowed["test_suite_sha"]), 64)

            # 5. Host secrets are scrubbed from candidate test subprocess environment
            with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-secret-test", "GITHUB_TOKEN": "ghp_secret"}):
                secret_probe = verify_refactor(
                    idx,
                    edits=[{
                        "op": "replace_symbol_body", "path": "pkg/api.py", "name": "public_api",
                        "body": (
                            "import os\n"
                            "assert 'OPENAI_API_KEY' not in os.environ\n"
                            "assert 'GITHUB_TOKEN' not in os.environ\n"
                            "return x + y"
                        ),
                    }],
                    test_cmd=self.test_cmd,
                )
            self.assertEqual(secret_probe["verdict"], "CERTIFIED_SAFE", secret_probe["reason"])


if __name__ == "__main__":
    unittest.main()
