from contextlib import closing
import io
import json
import os
from pathlib import Path
import shutil
import stat
import sqlite3
import subprocess
import time
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from git_advisor.__main__ import main as cli_main
from git_advisor.application.advise import AdviseService
from git_advisor.application.explore import ExploreService, explore
from git_advisor.application.federation import database_metadata, list_workspace_indexes, resolve_databases
from git_advisor.application.indexing import IndexingService
from git_advisor.core.git import Repository
from git_advisor.core.index import Index, write_index
from git_advisor.infrastructure.db.uow import SqlAlchemyUoW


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


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")


def _rmtree(path: Path) -> None:
    def _onerror(func, target, _exc):
        os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
        func(target)

    shutil.rmtree(path, onerror=_onerror)


class ExploreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        _init_repo(self.repo)
        _commit(self.repo, {
            "pkg/__init__.py": "",
            "pkg/core.py": (
                "def leaf(x):\n"
                "    return x + 1\n\n"
                "def helper(x):\n"
                "    return leaf(x)\n\n"
                "def outer(x):\n"
                "    return helper(x)\n"
            ),
            "pkg/api.py": (
                "from pkg.core import outer\n\n"
                "def entry():\n"
                "    return outer(1)\n"
            ),
            "tests/test_core.py": (
                "import unittest\n"
                "from pkg.core import helper\n\n"
                "class CoreTests(unittest.TestCase):\n"
                "    def test_helper(self):\n"
                "        self.assertEqual(helper(1), 2)\n"
            ),
            "tests/test_helper_behaviour.py": (
                "import unittest\n\n"
                "class HelperBehaviourTests(unittest.TestCase):\n"
                "    def test_helper_edge_case(self):\n"
                "        self.assertTrue(True)\n"
            ),
        }, "feat: small call graph")
        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo), "main", None, None, ())

    def tearDown(self):
        self.tmp.cleanup()

    def test_explore_returns_snippets_callers_callees_blast_and_tests(self):
        with closing(sqlite3.connect(self.db)) as connection:
            result = explore(Index(connection), query="pkg/core.py:helper", max_tokens=1600)
        self.assertEqual(result["schema"], "explore-v1")
        self.assertEqual(result["targets"][0]["symbol"], "helper")
        self.assertEqual(result["targets"][0]["path"], "pkg/core.py")
        snippet = result["snippets"][0]
        self.assertEqual(snippet["source"], "working_tree")
        self.assertEqual(snippet["path"], "pkg/core.py")
        self.assertEqual(snippet["start_line"], 4)
        self.assertRegex(snippet["text"], r"^4\tdef helper\(x\):")
        self.assertIn("5\t    return leaf(x)", snippet["text"])
        callers = {(item["symbol"], item["hop"]) for item in result["callers"]}
        self.assertIn(("outer", 1), callers)
        self.assertIn(("entry", 2), callers)
        self.assertTrue(any(item["method"] for item in result["callers"]))
        self.assertTrue(any(item["symbol"] == "leaf" and item["hop"] == 1 for item in result["callees"]))
        self.assertTrue(any(item["path"] == "pkg/api.py" for item in result["blast_radius"]["files"]))
        self.assertIn("conformal_ci", result["blast_radius"])
        self.assertTrue(any(item["path"] == "tests/test_core.py" for item in result["minimal_tests"]))
        self.assertEqual(result["minimal_tests"][0]["path"], "tests/test_core.py")
        named = next(item for item in result["minimal_tests"] if item["path"] == "tests/test_helper_behaviour.py")
        self.assertTrue(any("test_name_tokens" in reason for reason in named["reasons"]))
        self.assertLessEqual(result["token_budget"]["tokens_est"], 1600)

    def test_explore_budget_and_stale_freshness(self):
        (self.repo / "pkg" / "core.py").write_text(
            "# edited but not committed\ndef leaf(x):\n    return x + 2\n", encoding="utf-8",
        )
        with closing(sqlite3.connect(self.db)) as connection:
            result = explore(Index(connection), symbol="helper", max_tokens=900)
        self.assertEqual(result["freshness"]["status"], "stale")
        self.assertIn("pkg/core.py", result["freshness"].get("stale_focus_files", []))
        self.assertEqual(result["snippets"][0]["source"], "revision")
        self.assertIn("def helper(x):", result["snippets"][0]["text"])
        self.assertLessEqual(result["token_budget"]["tokens_est"], 900)

    def test_explore_service_and_cli(self):
        result = ExploreService(lambda: SqlAlchemyUoW(self.db, read_only=True)).explore(
            symbol="helper", max_tokens=1200,
        )
        self.assertEqual(result["targets"][0]["symbol"], "helper")
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = cli_main(["--db", str(self.db), "explore", "helper", "--max-tokens", "1200"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["schema"], "explore-v1")
        self.assertEqual(payload["targets"][0]["symbol"], "helper")


class FederationTests(unittest.TestCase):
    def test_zero_checkout_cross_repo_explore_and_advise(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib, app = root / "repo_lib", root / "repo_app"
            _init_repo(lib)
            _init_repo(app)
            _commit(lib, {
                "pyproject.toml": '[project]\nname = "repo_lib"\nversion = "0.1.0"\n',
                "repo_lib/__init__.py": "from repo_lib.core import helper\n",
                "repo_lib/core.py": "def helper(x):\n    return x + 1\n",
            }, "init lib")
            _commit(app, {
                "pyproject.toml": '[project]\nname = "repo-app"\nversion = "0.1.0"\n',
                "repo_app/__init__.py": "",
                "repo_app/main.py": (
                    "from repo_lib.core import helper\n\n"
                    "def run(x):\n"
                    "    return helper(x)\n"
                ),
            }, "init app")
            lib_db, app_db = root / "lib.sqlite", root / "app.sqlite"
            write_index(lib_db, Repository(lib), "main", None, None, ())
            write_index(app_db, Repository(app), "main", None, None, ())
            meta = database_metadata(lib_db)
            self.assertIn("repo_lib", meta["packages"])
            self.assertIn("helper", {item["name"] for item in meta["exports"]})
            listed = list_workspace_indexes(root)
            self.assertEqual({item["database"] for item in listed}, {str(lib_db.resolve()), str(app_db.resolve())})
            lib_listed = next(item for item in listed if item["database"] == str(lib_db.resolve()))
            self.assertIn("repo_lib", lib_listed["packages"])
            self.assertTrue(any(item["name"] == "helper" for item in lib_listed["exports"]))

            _rmtree(app)  # zero-checkout: only app.sqlite remains
            self.assertFalse(app.exists())
            workspace = root / "git-advisor-workspace.json"
            workspace.write_text(json.dumps({"databases": ["lib.sqlite", "app.sqlite"]}), encoding="utf-8")
            self.assertEqual(len(resolve_databases(lib_db, workspace=workspace)), 1)

            with closing(sqlite3.connect(lib_db)) as connection:
                index = Index(connection)
                result = explore(index, symbol="helper", databases=(str(app_db),), max_tokens=2000)
                cross = result["cross_repo"]
                self.assertEqual(cross["databases_checked"], 1)
                repo = cross["repos"][0]
                self.assertIn("repo_app/main.py", repo["affected_files"])
                self.assertIn("helper", repo["affected_symbols"])
                self.assertEqual(repo["affected"][0]["line"], 1)

                advise_packet = AdviseService(lambda: SqlAlchemyUoW(lib_db, read_only=True)).advise(
                    "change helper", top_k=5, anchors=("repo_lib/core.py",),
                    include_llm_context=True, databases=(str(app_db),),
                )
                self.assertIn("cross_repo", advise_packet)
                self.assertIn("repo_app/main.py", advise_packet["cross_repo"]["repos"][0]["affected_files"])
                self.assertTrue(advise_packet["llm_context"].get("cross_repo"))


class SyncTests(unittest.TestCase):
    def test_sync_idempotent_fast_path_and_incremental(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            _init_repo(repo)
            first = _commit(repo, {
                "pkg/__init__.py": "",
                "pkg/mod.py": "def f(x):\n    return x + 1\n",
            }, "init")
            db = root / "index.sqlite"
            write_index(db, Repository(repo), "main", None, None, ())
            service = IndexingService(lambda: None)
            started = time.perf_counter()
            fast = service.sync(db, repo)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.assertEqual(fast["synced_commits"], 0)
            self.assertEqual(fast["tip_sha"], first)
            self.assertEqual(fast["db_size_bytes"], db.stat().st_size)
            self.assertLess(elapsed_ms, 100.0)
            before = fast["db_sha256"]

            second = _commit(repo, {"pkg/mod.py": "def f(x):\n    return x + 2\n"}, "change f")
            synced = service.sync(db, repo)
            again = service.sync(db, repo)
            self.assertEqual(synced["synced_commits"], 1)
            self.assertEqual(synced["tip_sha"], second)
            self.assertNotEqual(synced["db_sha256"], before)
            self.assertEqual(again["synced_commits"], 0)
            self.assertEqual(again["db_sha256"], synced["db_sha256"])
            with closing(sqlite3.connect(db)) as connection:
                rows = Index(connection).rows().fetchall()
            self.assertEqual([row["sha"] for row in rows], [first, second])

    def test_sync_cli_json(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            _init_repo(repo)
            _commit(repo, {"pkg/mod.py": "def f():\n    return 1\n"}, "init")
            db = root / "index.sqlite"
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                code = cli_main(["--db", str(db), "sync", str(repo)])
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["schema"], "sync-status-v1")
            self.assertEqual(payload["synced_commits"], 1)
            self.assertEqual(len(payload["db_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
