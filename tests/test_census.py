from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from git_advisor.__main__ import main
from git_advisor.census import classify_file, is_excluded
from git_advisor.git import Repository
from git_advisor.grounding import ground_from_index
from git_advisor.index import Index, write_index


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


class CensusTests(unittest.TestCase):
    def test_classify_file_roles_and_priority(self):
        self.assertEqual(classify_file("src/__fixtures__/gen_pb2.py").role, "fixture")
        self.assertEqual(classify_file("src/__FIXTURES__/payload.json").reason, "fixture directory: __FIXTURES__")
        self.assertEqual(classify_file("testData/data.py").role, "fixture")
        self.assertEqual(classify_file("src/testFixtures/sample.ts").role, "fixture")
        self.assertEqual(classify_file("src/api/orders_pb2.py").role, "generated")
        self.assertEqual(classify_file("src/orders_pb2_grpc.py").role, "generated")
        self.assertEqual(classify_file("web/parser.generated.ts").role, "generated")
        self.assertEqual(classify_file("dist/app.min.js").role, "generated")
        self.assertEqual(classify_file("pkg/mod.pb.go").recommended_exclude, "**/*.pb.go")
        self.assertEqual(classify_file("lib/free.freezed.dart").role, "generated")
        self.assertEqual(classify_file("tests/test_orders.py").role, "test")
        self.assertEqual(classify_file("git_advisor/advisor/test_selector.py").role, "code")
        self.assertEqual(classify_file("git_advisor/application/test_selector.py").role, "code")
        self.assertEqual(classify_file("src/orders.py").role, "code")
        self.assertEqual(classify_file("src/orders.py").recommended_exclude, None)
        self.assertTrue(is_excluded("any/__fixtures__/data.py", ["**/__fixtures__/**"]))
        self.assertTrue(is_excluded("pkg/mod.pb.go", ["**/*.pb.go"]))
        self.assertTrue(is_excluded("tests/test_x.py", ["tests/**"]))
        self.assertFalse(is_excluded("pkg/mod.py", ["**/*.pb.go"]))

    def test_census_cli_writes_config_and_index_excludes_fixture_and_generated(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.com")
            _commit(repo, {
                "src/app.py": "def run():\n    return 1\n",
                "src/__fixtures__/stub.py": "def run():\n    return 0\n",
                "src/orders_pb2.py": "def run():\n    return 2\n",
                "tests/test_app.py": "def test_run():\n    assert True\n",
            }, "feat: initial")

            db = root / "index.sqlite"
            write_index(db, Repository(repo), "main", None, None, ())
            with closing(sqlite3.connect(db)) as connection:
                files = {node.path for node in Index(connection).graph(Index(connection).find(None)).nodes.values()
                         if node.kind == "file"}
            self.assertIn("src/__fixtures__/stub.py", files)

            buf = io.StringIO()
            with patch("sys.stdout", buf):
                code = main(["census", str(repo), "--write-config"])
            self.assertEqual(code, 0)
            report = json.loads(buf.getvalue())
            self.assertEqual(report["roles"]["fixture"], 1)
            self.assertEqual(report["roles"]["generated"], 1)
            self.assertIn("**/__fixtures__/**", report["recommended_excludes"])
            self.assertNotIn("**/*_pb2.py", report["recommended_excludes"])
            self.assertIn("**/*_pb2.py", report["optional_generated_excludes"])
            self.assertIn("python", report["scip_hints"])
            self.assertTrue((repo / ".git-advisor.json").is_file())

            db2 = root / "index2.sqlite"
            write_index(db2, Repository(repo), "main", None, None, ())
            with closing(sqlite3.connect(db2)) as connection:
                index = Index(connection)
                files = {node.path for node in index.graph(index.find(None)).nodes.values() if node.kind == "file"}
                self.assertIn("src/app.py", files)
                self.assertNotIn("src/__fixtures__/stub.py", files)
                # Generated files stay reachable in the graph for blast radius (soft-downranked in grounding)
                self.assertIn("src/orders_pb2.py", files)
                self.assertIn("**/__fixtures__/**", index.settings()["excludes"])

            # Changing .git-advisor.json invalidates index cache (reused == 0)
            (repo / ".git-advisor.json").write_text(
                json.dumps({"exclude": ["**/__fixtures__/**", "**/*_pb2.py", "tests/**"]}), encoding="utf-8")
            second = write_index(db2, Repository(repo), "main", None, None, ())
            self.assertEqual(second["reused"], 0)
            with closing(sqlite3.connect(db2)) as connection:
                files = {node.path for node in Index(connection).graph(Index(connection).find(None)).nodes.values()
                         if node.kind == "file"}
                self.assertNotIn("tests/test_app.py", files)

            # Explicit --exclude flag is merged as well
            db3 = root / "index3.sqlite"
            write_index(db3, Repository(repo), "main", None, None, (), excludes=("tests/**",))
            with closing(sqlite3.connect(db3)) as connection:
                index = Index(connection)
                files = {node.path for node in index.graph(index.find(None)).nodes.values() if node.kind == "file"}
                self.assertNotIn("tests/test_app.py", files)
                self.assertIn("tests/**", index.settings()["excludes"])

    def test_generated_files_are_downranked_in_grounding_anchors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.com")
            _commit(repo, {
                "src/handler.py": "def compute_order_total(items):\n    return sum(items)\n",
                "src/order_pb2.py": (
                    "def compute_order_total(items):\n    return sum(items)\n\n"
                    "def compute_order_total_raw(items):\n    return sum(items)\n"
                ),
            }, "feat: order total helpers")
            db = root / "index.sqlite"
            write_index(db, Repository(repo), "main", None, None, ())
            with closing(sqlite3.connect(db)) as connection:
                grounded = ground_from_index(Index(connection), None, "compute order total")
            candidates = {row["path"]: row for row in grounded["candidates"]}
            self.assertLess(candidates["src/order_pb2.py"]["bm25_norm"],
                            candidates["src/handler.py"]["bm25_norm"])
            self.assertIn("src/handler.py", [row["path"] for row in grounded["anchors"]])


if __name__ == "__main__":
    unittest.main()
