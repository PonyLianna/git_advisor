import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from git_advisor.core.index import Index
from git_advisor.core.source import index_source
from git_advisor.viewer import Viewer


def _call(viewer, path, body=None, method=None):
    request = Request(viewer.url + path, method=method)
    if body is not None:
        request.data = json.dumps(body).encode("utf-8")
        request.add_header("Content-Type", "application/json")
        request.add_header("Origin", viewer.url)
    for attempt in range(2):
        try:
            with urlopen(request, timeout=30) as response:
                content_type = response.headers.get("Content-Type", "")
                payload = response.read()
                if "json" in content_type:
                    return json.loads(payload)
                return payload.decode("utf-8")
        except (ConnectionAbortedError, ConnectionResetError):
            if attempt:
                raise
            time.sleep(0.05)


def _wait_job(viewer, timeout=30):
    deadline = time.monotonic() + timeout
    job = _call(viewer, "/api/status")
    while job.get("status") == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
        job = _call(viewer, "/api/status")
    return job


class ViewerConnectionTests(unittest.TestCase):
    def test_index_git_url_and_browse_a_repository_without_semantic_adapters(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "java project"
            repo.mkdir()

            def git(*args):
                subprocess.run(["git", "-C", str(repo), "-c", "user.email=fixture@example.invalid",
                                "-c", "user.name=Graph Fixture", "-c", "commit.gpgsign=false", *args],
                               check=True, capture_output=True)

            git("init", "--quiet", "--initial-branch=main")
            (repo / "Example.java").write_text("class Example {}\n", encoding="utf-8")
            git("add", "Example.java")
            git("commit", "--quiet", "-m", "feat: add Java example")
            (repo / "style.css").write_text("body {}\n", encoding="utf-8")
            git("add", "style.css")
            git("commit", "--quiet", "-m", "style: add stylesheet")

            with Viewer(root / "viewer.sqlite", 0) as viewer:
                thread = Thread(target=viewer.serve_forever, daemon=True)
                thread.start()
                try:
                    self.assertEqual(_call(viewer, "/api/index")["revisions"], [])
                    self.assertEqual(_call(viewer, "/api/connect", {"source": repo.as_uri(), "ref": "refs/heads/main",
                                                                     "limit": 2})["status"], "running")
                    job = _wait_job(viewer, 15)
                    self.assertEqual(job["status"], "ready", job)
                    index = _call(viewer, "/api/index")
                    self.assertEqual(index["source"], repo.as_uri())
                    self.assertEqual(len(index["revisions"]), 2)
                    graph = _call(viewer, "/api/graph")
                    graph_names = {node["name"] for node in graph["nodes"]}
                    self.assertTrue({".", "Example.java", "style.css"}.issubset(graph_names))
                    from git_advisor.extractors.treesitter_universal import UniversalTreeSitterExtractor
                    if UniversalTreeSitterExtractor().available():
                        self.assertIn("Example", graph_names)
                    self.assertEqual({edge["relation"] for edge in graph["edges"]}, {"CONTAINS"})
                    self.assertEqual([node["name"] for node in graph["delta"]["added_nodes"]], ["style.css"])
                    with self.assertRaises(HTTPError) as removed:
                        _call(viewer, "/api/placement", {})
                    self.assertEqual(removed.exception.code, 404)
                    removed.exception.close()
                finally:
                    viewer.shutdown()
                    thread.join()


class ViewerV2ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "project"
        self.repo.mkdir()
        self.git("init", "-b", "main")
        self.git("config", "user.name", "Viewer Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        self.commit({
            "src/__init__.py": "",
            "src/app.py": "def run():\n    return 1\n\ndef main():\n    return run()\n",
            "src/helper.py": "from src.app import run\n\ndef helper():\n    return run()\n",
            "tests/test_app.py": "import unittest\nfrom src.app import main\n\nclass T(unittest.TestCase):\n    def test_main(self):\n        self.assertEqual(main(), 1)\n",
            "fixtures/data.json": "{}\n",
        }, "feat: initial source and tests")
        self.commit({
            "src/app.py": "def run():\n    return 2\n\ndef main():\n    return run()\n",
        }, "fix: return two from run")
        self.db = self.root / "viewer.sqlite"
        index_source(self.db, str(self.repo), "HEAD", None, None, ())
        self.viewer = Viewer(self.db, 0)
        self.thread = Thread(target=self.viewer.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.viewer.shutdown()
        self.viewer.server_close()
        self.thread.join(timeout=5)
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True, text=True, check=True).stdout.strip()

    def commit(self, files, message):
        for rel, content in files.items():
            target = self.repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-m", message)
        return self.git("rev-parse", "HEAD")

    def test_freshness_report_census_and_indexes_endpoints(self):
        freshness = _call(self.viewer, "/api/freshness")
        self.assertEqual(freshness["schema"], "freshness-view-v1")
        self.assertEqual(freshness["status"], "current")
        self.assertEqual(freshness["settings"]["scip_covered_files"], 0)
        self.assertIn("commits_behind", freshness)

        report = _call(self.viewer, "/api/report")
        self.assertEqual(report["schema"], "graph-report-v1")
        self.assertIn("markdown", report)
        self.assertTrue(report["markdown"].startswith("# Architecture Graph Report"))
        markdown = _call(self.viewer, "/api/report?format=markdown")
        self.assertIn("## Edge sources", markdown)

        census = _call(self.viewer, "/api/census")
        self.assertEqual(census["schema"], "census-v1")
        self.assertGreaterEqual(census["roles"]["code"], 2)
        self.assertGreaterEqual(census["roles"]["test"], 1)
        self.assertGreaterEqual(census["roles"]["fixture"], 1)
        self.assertIn("python", census["scip_hints"])
        self.assertTrue(census["apply_allowed"])

        indexes = _call(self.viewer, "/api/indexes")
        self.assertEqual(indexes["schema"], "viewer-indexes-v1")
        self.assertEqual(indexes["current_database"], str(self.db.resolve()))
        current = indexes["indexes"][0]
        self.assertTrue(current["is_current"])
        self.assertEqual(current["snapshots"], 2)
        self.assertTrue(current["tip_sha"])

    def test_gate_pass_warn_and_block(self):
        # PASS: clean listed file with small blast radius.
        passed = _call(self.viewer, "/api/gate", {"files": ["src/app.py"], "staged": False})
        self.assertEqual(passed["schema"], "gate-v1")
        self.assertEqual(passed["verdict"], "PASS", passed)
        self.assertEqual(passed["changed_files"], ["src/app.py"])

        # WARN: high risk override and tiny threshold force blast-radius warning.
        warned = _call(self.viewer, "/api/gate", {"files": ["src/app.py"], "risk": "high", "threshold": 0})
        self.assertEqual(warned["verdict"], "WARN")
        codes = {reason["code"] for reason in warned["reasons"]}
        self.assertIn("high_risk", codes)
        self.assertIn("blast_radius_exceeded", codes)

        # BLOCK: syntax error in a listed changed Python file.
        broken = self.repo / "src/app.py"
        broken.write_text("def run(:\n    return 2\n", encoding="utf-8")
        blocked = _call(self.viewer, "/api/gate", {"files": ["src/app.py"], "staged": False})
        self.assertEqual(blocked["verdict"], "BLOCK")
        self.assertIn("syntax_error", {reason["code"] for reason in blocked["reasons"]})

    def test_advise_include_snippets_max_tokens_and_dynamic_warnings(self):
        packet = _call(self.viewer, "/api/advise", {"intent": "fix run return value in app", "include_snippets": True,
                                                     "max_tokens": 500, "llm_context": False})
        self.assertEqual(packet["schema"], "advisory-packet-v1")
        self.assertIn("envelope", packet)
        self.assertTrue(packet["snippets"])
        self.assertIn("	", packet["snippets"][0]["text"])
        self.assertIn("freshness", packet)

        # The async verify path accepts strict_api and reports its snapshot when blocked in read-only viewer.
        job = _call(self.viewer, "/api/verify-refactor", {"candidate_id": "dead-1", "scope": "src", "strict_api": True,
                                                          "test_cmd": ["python", "-c", "pass"], "async": True})
        self.assertEqual(job["status"], "running")
        finished = _wait_job(self.viewer, 30)
        self.assertIn(finished["status"], {"ready", "failed"})

    def test_explore_and_verifications_routes_are_available_and_read_only_safe(self):
        explored = _call(self.viewer, "/api/explore", {"query": "run", "max_tokens": 600})
        self.assertEqual(explored.get("schema"), "explore-v1")
        self.assertTrue(explored.get("snippets") or explored.get("graph") or explored.get("targets"))
        history = _call(self.viewer, "/api/verifications?limit=10")
        self.assertEqual(history["schema"], "verifications-v1")
        self.assertEqual(history["total"], len(history["items"]))
        for key in ("by_verdict", "by_provenance", "by_stage"):
            self.assertIsInstance(history[key], dict)
        with Viewer(self.db, 0, forecast_only=True) as viewer:
            thread = Thread(target=viewer.serve_forever, daemon=True)
            thread.start()
            try:
                self.assertEqual(_call(viewer, "/api/verifications")["schema"], "verifications-v1")
                self.assertEqual(_call(viewer, "/api/explore", {"query": "run"})["schema"], "explore-v1")
            finally:
                viewer.shutdown()
                viewer.server_close()
                thread.join(timeout=5)

    def test_forecast_only_read_only_blocks_mutating_endpoints(self):
        with Viewer(self.db, 0, forecast_only=True) as viewer:
            thread = Thread(target=viewer.serve_forever, daemon=True)
            thread.start()
            try:
                for route, body in (("/api/gate", {}), ("/api/reindex", {}), ("/api/exclude", {"exclude": ["x"]}),
                                    ("/api/verify-refactor", {"candidate_id": "dead-1"}),
                                    ("/api/indexes/select", {"database": str(self.db)})):
                    with self.assertRaises(HTTPError) as rejected:
                        _call(viewer, route, body, method="POST")
                    self.assertIn(rejected.exception.code, {403, 404})
                    rejected.exception.close()
                for route in ("/api/report", "/api/census", "/api/freshness", "/api/indexes", "/api/graph", "/app.js"):
                    with self.assertRaises(HTTPError) as rejected:
                        _call(viewer, route)
                    self.assertEqual(rejected.exception.code, 404)
                    rejected.exception.close()
                for removed in ("/api/forecast/context", "/api/placement", "/api/reuse", "/api/planning/packet?id=x"):
                    with self.assertRaises(HTTPError) as rejected:
                        _call(viewer, removed)
                    self.assertEqual(rejected.exception.code, 404)
                    rejected.exception.close()
            finally:
                viewer.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
