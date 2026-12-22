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
from git_advisor.application import TEST_SELECTION_SCHEMA, is_runnable_test_file, select_tests, verify_refactor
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


class TargetedTestSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_path = self.root / "repo"
        self.repo_path.mkdir()
        _git(self.repo_path, "init", "-b", "main")
        _git(self.repo_path, "config", "user.name", "Test")
        _git(self.repo_path, "config", "user.email", "test@example.com")

        _commit(self.repo_path, {
            "src/app/__init__.py": "",
            "src/app/billing.py": (
                "def compute_tax(amount):\n"
                "    return round(amount * 0.2, 2)\n\n"
                "def orphaned_tax_helper(x):\n"
                "    a = x + 1\n"
                "    b = a * 2\n"
                "    return b - 3\n"
            ),
            "src/app/invoices.py": (
                "from app.billing import compute_tax\n\n"
                "def invoice_total(amount):\n"
                "    return amount + compute_tax(amount)\n"
            ),
            "src/app/auth.py": (
                "def verify_pin(pin):\n"
                "    return pin == '1234'\n"
            ),
            "tests/__init__.py": "",
            "tests/conftest.py": "# shared config\n",
            "tests/example_scripts/test_fixture_data.py": "def test_not_runnable():\n    assert False\n",
            "tests/test_billing.py": (
                "import unittest\n"
                "from app.billing import compute_tax\n\n"
                "class BillingTests(unittest.TestCase):\n"
                "    def test_compute_tax(self):\n"
                "        self.assertEqual(compute_tax(100), 20.0)\n"
            ),
            "tests/test_invoices.py": (
                "import unittest\n"
                "from app.invoices import invoice_total\n\n"
                "class InvoiceTests(unittest.TestCase):\n"
                "    def test_invoice_total(self):\n"
                "        self.assertEqual(invoice_total(100), 120.0)\n"
            ),
            "tests/test_auth.py": (
                "import unittest\n"
                "from app.auth import verify_pin\n\n"
                "class AuthTests(unittest.TestCase):\n"
                "    def test_verify_pin(self):\n"
                "        self.assertTrue(verify_pin('1234'))\n"
            ),
            "tests/test_unrelated_slow.py": (
                "import unittest\n\n"
                "class UnrelatedTests(unittest.TestCase):\n"
                "    def test_unrelated(self):\n"
                "        self.assertEqual(1 + 1, 2)\n"
            ),
        }, "feat: initial multi-module app with tests")

        # Co-change billing.py and test_billing.py in a second commit
        _commit(self.repo_path, {
            "src/app/billing.py": (
                "def compute_tax(amount):\n"
                "    return round(amount * 0.25, 2)\n\n"
                "def orphaned_tax_helper(x):\n"
                "    a = x + 1\n"
                "    b = a * 2\n"
                "    return b - 3\n"
            ),
            "tests/test_billing.py": (
                "import unittest\n"
                "from app.billing import compute_tax\n\n"
                "class BillingTests(unittest.TestCase):\n"
                "    def test_compute_tax(self):\n"
                "        self.assertEqual(compute_tax(100), 25.0)\n"
            ),
            "tests/test_invoices.py": (
                "import unittest\n"
                "from app.invoices import invoice_total\n\n"
                "class InvoiceTests(unittest.TestCase):\n"
                "    def test_invoice_total(self):\n"
                "        self.assertEqual(invoice_total(100), 125.0)\n"
            ),
        }, "fix: update tax rate to 25%")

        self.db = self.root / "index.sqlite"
        # Index ONLY `src` (just like pytest_src.sqlite!) to prove selector still discovers `tests/`
        write_index(self.db, Repository(self.repo_path), "main", None, None, ("src",))

    def tearDown(self):
        self.tmp.cleanup()

    def test_filters_non_runnable_files(self):
        self.assertTrue(is_runnable_test_file("tests/test_billing.py"))
        self.assertTrue(is_runnable_test_file("testing/python/fixtures.py"))
        self.assertFalse(is_runnable_test_file("tests/conftest.py"))
        self.assertFalse(is_runnable_test_file("tests/__init__.py"))
        self.assertFalse(is_runnable_test_file("tests/example_scripts/test_fixture_data.py"))
        self.assertFalse(is_runnable_test_file(
            "git_advisor/advisor/test_selector.py",
            "def select_tests(index, touched_files=()):\n    return {}\n",
        ))
        self.assertTrue(is_runnable_test_file(
            "tests/test_billing.py",
            "import unittest\nclass BillingTests(unittest.TestCase):\n    def test_tax(self):\n        pass\n",
        ))
        self.assertFalse(is_runnable_test_file("git_advisor/advisor/test_selector.py"))
        self.assertFalse(is_runnable_test_file("git_advisor/application/test_selector.py"))
        self.assertFalse(is_runnable_test_file(
            "src/pkg/test_selector.py",
            "def select_tests(index):\n    return {}\n",
        ))
        self.assertFalse(is_runnable_test_file(
            "git_advisor/application/test_selector.py",
            "class TestSelectorService:\n    def select(self, touched):\n        return touched\n",
        ))

    def test_product_test_selector_module_is_not_a_test_candidate(self):
        repo = self.root / "repo_product_test_name"
        repo.mkdir()
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.name", "Test")
        _git(repo, "config", "user.email", "test@example.com")
        _commit(repo, {
            "src/app/__init__.py": "",
            "src/app/test_selector.py": (
                "def select_tests(amount):\n"
                "    return amount + 1\n"
            ),
            "tests/test_selector.py": (
                "import unittest\n"
                "from app.test_selector import select_tests\n\n"
                "class SelectorTests(unittest.TestCase):\n"
                "    def test_select(self):\n"
                "        self.assertEqual(select_tests(1), 2)\n"
            ),
        }, "feat: product module and real test share a test_-prefixed name")
        db = self.root / "product_test_name.sqlite"
        write_index(db, Repository(repo), "main", None, None, ())
        with closing(sqlite3.connect(db)) as conn:
            res = select_tests(Index(conn), touched_files=["src/app/test_selector.py"], scope=".", limit=5)
        paths = [item["path"] for item in res["selected_tests"]]
        self.assertIn("tests/test_selector.py", paths)
        self.assertNotIn("src/app/test_selector.py", paths)
        self.assertNotIn("src/app/test_selector.py", res["recommended_command"])

    def test_ranks_direct_and_transitive_tests_and_excludes_unrelated(self):
        with closing(sqlite3.connect(self.db)) as conn:
            res = select_tests(Index(conn), touched_files=["src/app/billing.py"], scope="src", limit=5)

        self.assertEqual(res["schema"], TEST_SELECTION_SCHEMA)
        self.assertEqual(res["total_test_files"], 4)
        selected_paths = [t["path"] for t in res["selected_tests"]]
        # test_billing.py must be #1 (exact stem + direct AST import + co-change!)
        self.assertEqual(selected_paths[0], "tests/test_billing.py")
        # test_invoices.py must be selected via transitive 1-hop dependency (invoices imports billing)
        self.assertIn("tests/test_invoices.py", selected_paths)
        # Completely unrelated auth & slow tests must be excluded
        self.assertNotIn("tests/test_auth.py", selected_paths)
        self.assertNotIn("tests/test_unrelated_slow.py", selected_paths)
        self.assertGreater(res["suite_reduction_pct"], 0.0)

    def test_zero_config_verify_refactor_auto_selects_tests(self):
        with closing(sqlite3.connect(self.db)) as conn:
            # No test_cmd passed at all! Must auto-select test_billing.py & test_invoices.py and certify!
            ver = verify_refactor(Index(conn), scope="src", candidate_id="dead-1")

        self.assertEqual(ver["verdict"], "CERTIFIED_SAFE")
        self.assertTrue(ver["certified"])
        self.assertIsNotNone(ver["test_selection"])
        self.assertTrue(ver["test_selection"]["auto_selected"])
        self.assertIn("tests/test_billing.py", ver["test_selection"]["selected_tests"])
        self.assertNotIn("tests/test_auth.py", ver["test_selection"]["selected_tests"])

    def test_cli_and_http_select_tests(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = main(["--db", str(self.db), "select-tests", "--scope", "src", "--candidate", "dead-1"])
        self.assertEqual(code, 0)
        cli_out = json.loads(buf.getvalue())
        self.assertEqual(cli_out["schema"], TEST_SELECTION_SCHEMA)
        self.assertEqual(cli_out["selected_tests"][0]["path"], "tests/test_billing.py")

        # HTTP endpoint works even in forecast_only=True read-only mode
        server = Viewer(self.db, 0, forecast_only=True)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            req = Request(
                f"{server.url}/api/select-tests",
                data=json.dumps({"scope": "src", "touched_files": ["src/app/auth.py"]}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Origin": server.url, "Host": server.host},
                method="POST",
            )
            with urlopen(req, timeout=10) as response:
                api_res = json.loads(response.read().decode("utf-8"))
            self.assertEqual(api_res["selected_tests"][0]["path"], "tests/test_auth.py")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
