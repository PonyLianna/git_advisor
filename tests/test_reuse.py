import ast
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from git_advisor.reuse_contract import check_return_shape
from git_advisor.source import index_source
from git_advisor.viewer import Viewer


class ReuseTests(unittest.TestCase):
    def test_return_shape_preserves_uncertainty(self):
        self.assertEqual(check_return_shape("(x: str) -> 'str'", "text"), "matches")
        self.assertEqual(check_return_shape("(x) -> str | None", "text"), "unknown")
        self.assertEqual(check_return_shape("(x) -> t.Optional[CustomStream]", "context_manager"), "unknown")
        self.assertEqual(check_return_shape("(x) -> t.Union[tuple, None]", "text"), "mismatch")
        self.assertEqual(check_return_shape("(x) -> t.IO[t.Any]", "context_manager"), "matches")

    @unittest.skipUnless(find_spec("numpy"), "requires the benchmark's report dependencies")
    def test_historical_reuse_witness_masks_a_reexported_call(self):
        from fixtures.benchmark_reuse_retrieval import direct_calls, masked_context, resolve_helper

        parent = ast.parse('def forward(raw):\n    """Make a response from the payload."""\n    return raw\n')
        child = ast.parse('import app as api\n\ndef forward(raw):\n    return api.send_reply(raw)\n')
        (imported, call), = direct_calls(child, None)
        modules = {"app": ("app/__init__.py", ast.parse("from .helpers import make_response as send_reply"), "app"),
                   "app.helpers": ("app/helpers.py", ast.parse("def make_response(raw): return raw"), "app")}
        target, definition = resolve_helper(imported, modules.get)
        self.assertEqual((target, definition.name), ("app/helpers.py", "make_response"))
        query = masked_context("app/view.py", parent, child, call, definition.name)
        self.assertIn("payload", query)
        self.assertIn("raw", query)
        self.assertNotIn("send_reply", query)
        self.assertNotIn("make_response", query)

        shadowed = ast.parse('import app as api\n\ndef forward(api):\n    return api.send_reply(0)\n')
        self.assertEqual(direct_calls(shadowed, None), [])

    def test_viewer_uses_remote_tip_catalog_and_commit_callers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "source"
            repo.mkdir()
            database = root / "viewer.sqlite"

            def git(*args):
                subprocess.run(["git", "-C", str(repo), "-c", "user.email=fixture@example.invalid",
                                "-c", "user.name=Graph Fixture", "-c", "commit.gpgsign=false", *args],
                               check=True, capture_output=True)

            git("init", "--quiet", "--initial-branch=main")
            helpers = repo / "helpers.py"
            helpers.write_text('def summarize_headline(text: str) -> str:\n    """Summarize a headline."""\n'
                               '    return text.split(".")[0]\n\n'
                               'def headline_terms(text: str) -> list[str]:\n    return text.split()\n', encoding="utf-8")
            (repo / "caller.py").write_text('from helpers import summarize_headline\n\n'
                                           'def show():\n    return summarize_headline("news")\n', encoding="utf-8")
            git("add", ".")
            git("commit", "--quiet", "-m", "Pin the helpers")
            base = index_source(database, repo.as_uri(), "refs/heads/main", None, 1, ())["tip"]
            helpers.write_text('raise Exception("Viewer must never execute this file")\n', encoding="utf-8")

            with Viewer(database, 0) as viewer:
                thread = Thread(target=viewer.serve_forever, daemon=True)
                thread.start()
                try:
                    plan = {"revision": base, "intent": "Summarize a headline", "anchor": "caller.py",
                            "positional": 1, "keywords": [], "return_shape": "text"}
                    headers = {"Content-Type": "application/json", "Origin": viewer.url}
                    with urlopen(Request(viewer.url + "/api/reuse", json.dumps(plan).encode(), headers), timeout=5) as response:
                        report = json.load(response)
                    candidate = report["candidates"][0]
                    self.assertEqual(report["base_sha"], base)
                    self.assertEqual(candidate["ref"], "helpers.py::summarize_headline")
                    self.assertEqual(candidate["callers"][0]["path"], "caller.py")
                    self.assertEqual(candidate["behavior"]["status"], "untested")
                    self.assertEqual(report["rejected"][0]["return_check"], "mismatch")
                    headers["Origin"] = "https://example.invalid"
                    with self.assertRaises(HTTPError) as error:
                        urlopen(Request(viewer.url + "/api/reuse", json.dumps(plan).encode(), headers), timeout=5)
                    self.assertEqual(error.exception.code, 403)
                    error.exception.close()
                finally:
                    viewer.shutdown()
                    thread.join()
