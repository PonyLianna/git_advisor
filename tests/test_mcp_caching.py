"""Regression tests for Phase-1 MCP hot-path caches: Index.settings, corpus/BM25, and freshness TTL."""
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
from unittest import mock

from git_advisor.application.freshness import (
    FRESHNESS_TTL_SECONDS,
    check_index_freshness,
    clear_freshness_cache,
)
from git_advisor.application.grounding import (
    build_candidate_pool,
    clear_corpus_cache,
    _CORPUS_CACHE,
)
from git_advisor.core.git import Repository
from git_advisor.core.index import Index, write_index
from git_advisor.core.snapshots import load_graph


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


class McpCachingTests(unittest.TestCase):
    def setUp(self):
        clear_freshness_cache()
        clear_corpus_cache()
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-b", "main")
        _git(self.repo, "config", "user.name", "Test")
        _git(self.repo, "config", "user.email", "test@example.com")
        self._commit({"pkg/__init__.py": "", "pkg/core.py": "def core_fn(x):\n    return x + 1\n"}, "init")
        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo), "main", None, 10, ())

    def tearDown(self):
        self.tmp.cleanup()

    def _commit(self, files: dict[str, str], message: str) -> str:
        for rel, content in files.items():
            target = self.repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", message)
        return _git(self.repo, "rev-parse", "HEAD")

    def test_settings_cache_and_invalidation_on_write(self):
        with closing(sqlite3.connect(self.db)) as conn:
            conn.row_factory = sqlite3.Row
            idx = Index(conn)
            first = idx.settings()
            second = idx.settings()
            self.assertEqual(first, second)
            self.assertIsNotNone(idx._settings_cache)
            self.assertEqual(first.get("extractor"), second.get("extractor"))
            # A write through the same connection bumps total_changes and invalidates the cache.
            with conn:
                conn.execute(
                    "UPDATE git_advisor_index SET settings = ? WHERE id = 1",
                    ('{"extractor":"test-v2","paths":["pkg"]}',),
                )
            updated = idx.settings()
            self.assertEqual(updated["extractor"], "test-v2")
            self.assertNotEqual(updated["extractor"], first.get("extractor"))
            conn.execute("UPDATE git_advisor_index SET settings = ? WHERE id = 1",
                         ('{"extractor":"test-v1","paths":[]}',))

    def test_file_corpus_bm25_cache_returns_identical_result(self):
        with closing(sqlite3.connect(self.db)) as conn:
            conn.row_factory = sqlite3.Row
            idx = Index(conn)
            row = idx.find(None)
            graph = idx.graph(row)
            docs = {"README.md": "core function documentation"}
            key = ((":memory:",), row["sha"], ".", len(docs))
            first = build_candidate_pool(graph, "update core function", scope=".", documents=docs, cache_key=key)
            self.assertIn(key, _CORPUS_CACHE)
            cached_entry = _CORPUS_CACHE[key]
            second = build_candidate_pool(graph, "update core function", scope=".", documents=docs, cache_key=key)
            self.assertEqual(first, second)
            self.assertIs(_CORPUS_CACHE[key], cached_entry)

    def test_freshness_cache_key_includes_tip_sha_and_symbolic_ref_moves(self):
        with closing(sqlite3.connect(self.db)) as conn:
            conn.row_factory = sqlite3.Row
            idx = Index(conn)
            current = check_index_freshness(idx, {"pkg/core.py"}, cwd=self.repo)
            self.assertEqual(current["status"], "current")
            head_sha = _git(self.repo, "rev-parse", "HEAD")
            tree_sha = _git(self.repo, "rev-parse", "HEAD^{tree}")
            index_mtime_before = (self.repo / ".git" / "index").stat().st_mtime_ns
            # Pure ref move (commit-tree + update-ref) never touches .git/HEAD or .git/index.
            new_sha = _git(self.repo, "commit-tree", tree_sha, "-p", head_sha, "-m", "empty ref move")
            _git(self.repo, "update-ref", "refs/heads/main", new_sha)
            index_mtime_after = (self.repo / ".git" / "index").stat().st_mtime_ns
            self.assertEqual(index_mtime_before, index_mtime_after)
            moved = check_index_freshness(idx, {"pkg/core.py"}, cwd=self.repo)
            self.assertEqual(moved["status"], "stale")
            self.assertGreaterEqual(moved.get("commits_behind", 0), 1)
        time.sleep(0.02)
        # Re-index only the database; git state is unchanged, so only tip_sha can invalidate the cache.
        write_index(self.db, Repository(self.repo), "main", None, 10, ())
        with closing(sqlite3.connect(self.db)) as conn:
            conn.row_factory = sqlite3.Row
            refreshed = check_index_freshness(Index(conn), {"pkg/core.py"}, cwd=self.repo)
            self.assertEqual(refreshed["status"], "current")

    def test_freshness_ttl_hit_and_invalidation_on_index_or_head_change(self):
        with closing(sqlite3.connect(self.db)) as conn:
            conn.row_factory = sqlite3.Row
            idx = Index(conn)
            with mock.patch("git_advisor.application.freshness._repo_identity", wraps=__import__(
                    "git_advisor.application.freshness", fromlist=["_repo_identity"])._repo_identity) as identity:
                first = check_index_freshness(idx, {"pkg/core.py"}, cwd=self.repo)
                self.assertEqual(first["status"], "current")
                calls = identity.call_count
                second = check_index_freshness(idx, {"pkg/core.py"}, cwd=self.repo)
                self.assertEqual(second, first)
                self.assertEqual(identity.call_count, calls, "TTL cache should skip git subprocesses")

            # Dirty + staged file changes .git/index mtime -> cache must be invalidated immediately.
            time.sleep(0.02)
            (self.repo / "pkg" / "core.py").write_text("def core_fn(x):\n    return x + 2\n", encoding="utf-8")
            _git(self.repo, "add", "pkg/core.py")
            stale = check_index_freshness(idx, {"pkg/core.py"}, cwd=self.repo)
            self.assertEqual(stale["status"], "stale")
            self.assertIn("pkg/core.py", stale.get("stale_focus_files", []))

            # A commit changes HEAD -> cache must also invalidate and report commits_behind.
            time.sleep(0.02)
            self._commit({"pkg/core.py": "def core_fn(x):\n    return x + 3\n"}, "next")
            after_commit = check_index_freshness(idx, {"pkg/core.py"}, cwd=self.repo)
            self.assertEqual(after_commit["status"], "stale")
            self.assertGreaterEqual(after_commit.get("commits_behind", 0), 1)

            # Explicit use_cache=False always bypasses cache.
            uncached = check_index_freshness(idx, {"pkg/core.py"}, cwd=self.repo, use_cache=False)
            self.assertEqual(uncached["status"], "stale")
            self.assertGreater(FRESHNESS_TTL_SECONDS, 0)


if __name__ == "__main__":
    unittest.main()
