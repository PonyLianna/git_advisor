import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
from urllib.request import Request, urlopen

from git_advisor.viewer import Viewer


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

                def call(path, body=None):
                    request = Request(viewer.url + path)
                    if body is not None:
                        request.data = json.dumps(body).encode("utf-8")
                        request.add_header("Content-Type", "application/json")
                        request.add_header("Origin", viewer.url)
                    with urlopen(request, timeout=5) as response:
                        return json.load(response)

                try:
                    self.assertEqual(call("/api/index")["revisions"], [])
                    self.assertEqual(call("/api/connect", {"source": repo.as_uri(), "ref": "refs/heads/main",
                                                          "limit": 2})["status"], "running")
                    deadline = time.monotonic() + 15
                    job = call("/api/status")
                    while job["status"] == "running" and time.monotonic() < deadline:
                        time.sleep(.05)
                        job = call("/api/status")
                    self.assertEqual(job["status"], "ready", job)
                    index = call("/api/index")
                    self.assertEqual(index["source"], repo.as_uri())
                    self.assertEqual(len(index["revisions"]), 2)
                    graph = call("/api/graph")
                    self.assertEqual({node["name"] for node in graph["nodes"]}, {".", "Example.java", "style.css"})
                    self.assertEqual({edge["relation"] for edge in graph["edges"]}, {"CONTAINS"})
                    self.assertEqual([node["name"] for node in graph["delta"]["added_nodes"]], ["style.css"])
                    report = call("/api/placement", {"revision": graph["revision"], "proposal": {
                        "intent": "Add an extra tracked asset", "component_type": "asset", "kind": "file",
                        "candidates": [".", "style.css"],
                    }})
                    self.assertEqual(report["revision"], graph["revision"])
                    self.assertEqual(report["history_transitions"], 0)
                    self.assertTrue(all(candidate["evidence"] == "none" for candidate in report["candidates"]))
                finally:
                    viewer.shutdown()
                    thread.join()
