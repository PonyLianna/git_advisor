from contextlib import closing, redirect_stdout
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest

from git_advisor.__main__ import main
from git_advisor.interfaces.mcp.server import McpServer
from git_advisor.application.breaking import detect_breaking_api, function_signatures
from git_advisor.application.gate import gate
from git_advisor.application.risk_model import structural_risk_axes
from git_advisor.application.verifier import apply_edits
from git_advisor.core.git import Repository
from git_advisor.core.graph import Graph
from git_advisor.core.index import Index, write_index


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


def _graph(nodes: list[tuple[str, str, str, str, int]]) -> Graph:
    graph = Graph()
    for key, kind, name, path, line in nodes:
        graph.add_node(key, kind, name, path, line)
    return graph


class BreakingApiTests(unittest.TestCase):
    def test_detects_public_removal_private_skip_rename_orm_and_endpoint(self):
        before = _graph([
            ("file:a.py", "file", "a.py", "a.py", 1),
            ("f:a.py::public_fn", "function", "public_fn", "a.py", 2),
            ("f:a.py::_private", "function", "_private", "a.py", 5),
            ("f:b.py::old_name", "function", "old_name", "b.py", 3),
            ("m:c.py::Orders", "orm_model", "Orders", "c.py", 4),
            ("app:GET /old", "endpoint", "GET /old", "api.py", 7),
        ])
        after = _graph([
            ("file:a.py", "file", "a.py", "a.py", 1),
            ("f:b.py::new_name", "function", "new_name", "b.py", 3),
            ("app:GET /new", "endpoint", "GET /new", "api.py", 7),
        ])
        issues = detect_breaking_api(before, after)
        by_kind = {issue["kind"]: issue for issue in issues}
        self.assertEqual(by_kind["removed_public_symbol"]["symbol"], "public_fn")
        self.assertEqual(by_kind["likely_rename"]["symbol"], "old_name")
        self.assertEqual(by_kind["likely_rename"]["replacement"], "new_name")
        self.assertEqual(by_kind["removed_orm_model"]["symbol"], "Orders")
        self.assertEqual(by_kind["changed_endpoint"]["symbol"], "GET /old")
        self.assertEqual(by_kind["changed_endpoint"]["replacement"], "GET /new")
        self.assertFalse(any(issue["symbol"] == "_private" for issue in issues))

    def test_private_methods_and_dunder_init_are_not_public_breaking(self):
        before = _graph([
            ("file:svc.py", "file", "svc.py", "svc.py", 1),
            ("c:svc.py::Service", "class", "Service", "svc.py", 2),
            ("m:svc.py::Service.__init__", "function", "Service.__init__", "svc.py", 3),
            ("m:svc.py::Service._helper", "function", "Service._helper", "svc.py", 5),
            ("c:svc.py::_Internal", "class", "_Internal", "svc.py", 8),
            ("m:svc.py::_Internal.run", "function", "_Internal.run", "svc.py", 9),
        ])
        after = _graph([
            ("file:svc.py", "file", "svc.py", "svc.py", 1),
            ("c:svc.py::Service", "class", "Service", "svc.py", 2),
        ])
        self.assertEqual(detect_breaking_api(before, after), [])

    def test_signature_changes_detect_incompatible_not_optional_keyword(self):
        before = _graph([("file:m.py", "file", "m.py", "m.py", 1)])
        after = _graph([("file:m.py", "file", "m.py", "m.py", 1)])
        breaking = detect_breaking_api(
            before, after,
            before_sources={"m.py": "def run(a, b=1):\n    return a\n"},
            after_sources={"m.py": "def run(a):\n    return a\n"},
        )
        self.assertTrue(any(issue["kind"] == "signature_changed" for issue in breaking))
        compatible = detect_breaking_api(
            before, after,
            before_sources={"m.py": "def run(a):\n    return a\n"},
            after_sources={"m.py": "def run(a, *, verbose=False):\n    return a\n"},
        )
        self.assertEqual(compatible, [])
        added_required = detect_breaking_api(
            before, after,
            before_sources={"m.py": "def run(a):\n    return a\n"},
            after_sources={"m.py": "def run(a, b):\n    return a\n"},
        )
        self.assertTrue(any(issue["kind"] == "signature_changed" for issue in added_required))
        ctor_changed = detect_breaking_api(
            before, after,
            before_sources={"m.py": "class Service:\n    def __init__(self, a):\n        self.a = a\n"},
            after_sources={"m.py": "class Service:\n    def __init__(self, a, b):\n        self.a = a\n"},
        )
        self.assertTrue(any(issue["symbol"] == "Service.__init__" for issue in ctor_changed))
        private_ctor_changed = detect_breaking_api(
            before, after,
            before_sources={"m.py": "class _Internal:\n    def __init__(self, a):\n        self.a = a\n"},
            after_sources={"m.py": "class _Internal:\n    def __init__(self, a, b):\n        self.a = a\n"},
        )
        self.assertEqual(private_ctor_changed, [])
        self.assertIn("run", function_signatures("def run(x, y=2):\n    pass\n"))

    def test_generated_vendor_and_built_web_assets_are_ignored(self):
        before = _graph([
            ("file:vendor/chart.min.js", "file", "chart.min.js", "git_advisor/viewer/web/vendor/chart.min.js", 1),
            ("fn:chart", "function", "Chart", "git_advisor/viewer/web/vendor/chart.min.js", 1),
            ("file:assets/index.js", "file", "index-abc.js", "git_advisor/viewer/web/assets/index-abc.js", 1),
            ("fn:bundle", "function", "mountApp", "git_advisor/viewer/web/assets/index-abc.js", 1),
            ("file:gen_pb2.py", "file", "gen_pb2.py", "proto/gen_pb2.py", 1),
            ("cls:Msg", "class", "Message", "proto/gen_pb2.py", 10),
        ])
        after = _graph([])
        self.assertEqual(detect_breaking_api(before, after), [])


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-b", "main")
        _git(self.repo, "config", "user.name", "Test")
        _git(self.repo, "config", "user.email", "test@example.com")
        self.base_sha = _commit(self.repo, {
            "a.py": "import b\n\ndef handler(x):\n    return b.run(x)\n",
            "b.py": "import c\n\ndef run(x):\n    return c.helper(x)\n",
            "c.py": "def helper(x):\n    return x + 1\n",
        }, "feat: base chain")
        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo), "main", None, None, ())

    def tearDown(self):
        self.tmp.cleanup()

    def _gate(self, **kwargs):
        with closing(sqlite3.connect(self.db)) as connection:
            return gate(Index(connection), repo_path_override=self.repo, **kwargs)

    def test_empty_diff_passes_without_false_breaking_api(self):
        for kwargs in ({}, {"staged": True}, {"files": []}):
            result = self._gate(**kwargs)
            self.assertEqual(result["verdict"], "PASS", result["reasons"])
            self.assertEqual(result["changed_files"], [])
            self.assertEqual(result["reasons"], [])
            self.assertFalse(result["breaking_api"]["breaking"])
            self.assertEqual(result["breaking_api"]["count"], 0)
            self.assertEqual(result["blast_radius"]["count"], 0)
            self.assertFalse(result["risk_axes"]["incomplete_walk"])

    def test_safe_change_pass_high_risk_and_blast_radius_warn(self):
        (self.repo / "a.py").write_text("import b  # safe comment\n\ndef handler(x):\n    return b.run(x)\n",
                                        encoding="utf-8")
        result = self._gate(files=["a.py"])
        self.assertEqual(result["verdict"], "PASS", result["reasons"])
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["envelope"]["schema"], "response-envelope-v1")
        self.assertGreater(result["blast_radius"]["count"], 0)
        self.assertLess(result["elapsed_ms"], 5000)

        high = self._gate(files=["a.py"], risk="high")
        self.assertEqual(high["verdict"], "WARN")
        self.assertIn("high_risk", {reason["code"] for reason in high["reasons"]})

        blast = self._gate(files=["a.py"], blast_radius_threshold=0)
        self.assertEqual(blast["verdict"], "WARN")
        self.assertIn("blast_radius_exceeded", {reason["code"] for reason in blast["reasons"]})

    def test_new_cycle_block_both_explicit_files_and_staged(self):
        (self.repo / "b.py").write_text("from a import handler\nimport c\n\ndef run(x):\n    return c.helper(x)\n",
                                        encoding="utf-8")
        result = self._gate(files=["b.py"])
        self.assertEqual(result["verdict"], "BLOCK")
        self.assertIn("new_cycle", {reason["code"] for reason in result["reasons"]})
        _git(self.repo, "add", "b.py")
        staged = self._gate(staged=True)
        self.assertEqual(staged["verdict"], "BLOCK")
        self.assertIn("new_cycle", {reason["code"] for reason in staged["reasons"]})

    def test_breaking_api_warns_and_strict_blocks(self):
        (self.repo / "a.py").write_text("import b\n", encoding="utf-8")
        warned = self._gate(files=["a.py"])
        self.assertEqual(warned["verdict"], "WARN")
        self.assertIn("breaking_api", {reason["code"] for reason in warned["reasons"]})
        blocked = self._gate(files=["a.py"], strict_api=True)
        self.assertEqual(blocked["verdict"], "BLOCK")
        severity = next(reason["severity"] for reason in blocked["reasons"] if reason["code"] == "breaking_api")
        self.assertEqual(severity, "BLOCK")

    def test_risk_axes_unused_on_unsupported_language_and_walk_limits(self):
        with closing(sqlite3.connect(self.db)) as connection:
            index = Index(connection)
            unsupported = structural_risk_axes(index, ["main.go"])
            self.assertTrue(unsupported["incomplete_walk"])
            self.assertEqual({item["axis"] for item in unsupported["unused_axes"]}, {"upstream", "downstream"})
            self.assertTrue(all(item["reason"] == "unsupported_language" for item in unsupported["unused_axes"]))
            docs_only = structural_risk_axes(index, ["README.md"])
            self.assertFalse(docs_only["incomplete_walk"])
            self.assertEqual(docs_only["unused_axes"], [])
            capped = structural_risk_axes(index, ["a.py"], max_hops=1)
            self.assertTrue(capped["incomplete_walk"])
            self.assertIn("max_hops", {item["reason"] for item in capped["unused_axes"]})
            limited = structural_risk_axes(index, ["a.py"], max_hops=3, node_limit=1)
            self.assertTrue(limited["incomplete_walk"])
            self.assertIn("node_limit", {item["reason"] for item in limited["unused_axes"]})

    def test_mcp_gate_contract_and_report_cli(self):
        (self.repo / "a.py").write_text("import b  # comment\n\ndef handler(x):\n    return b.run(x)\n",
                                        encoding="utf-8")
        server = McpServer(self.db, default_scope=".", read_only=True)
        response = server.handle_message({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "git_advisor_gate", "arguments": {"files": ["a.py"]}},
        })
        self.assertFalse(response["result"]["isError"], response["result"])
        self.assertEqual(response["result"]["structuredContent"]["verdict"], "PASS")
        blocked = server.handle_message({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "git_advisor_verify_refactor", "arguments": {"candidate_id": "dead-1"}},
        })
        self.assertTrue(blocked["result"]["isError"])
        self.assertIn("--read-only", blocked["result"]["content"][0]["text"])

        report_path = self.root / "GRAPH_REPORT.md"
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["--db", str(self.db), "report", "--output", str(report_path)])
        self.assertEqual(code, 0)
        markdown = report_path.read_text(encoding="utf-8")
        self.assertTrue(markdown.startswith("# Architecture Graph Report"))
        self.assertIn("## Edge sources (SCIP / AST / HEURISTIC)", markdown)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["schema"], "graph-report-v1")
        self.assertIn("SCIP", payload["edge_sources"])

    def test_gate_ignores_untracked_broken_venv_and_reads_staged_blob(self):
        # Broken Python files inside untracked .venv/ and fixtures/ must NOT cause BLOCK
        venv_bad = self.repo / ".venv" / "broken.py"
        venv_bad.parent.mkdir(parents=True, exist_ok=True)
        venv_bad.write_text("def broken(:\n", encoding="utf-8")
        fixture_bad = self.repo / "fixtures" / "bad_snippet.py"
        fixture_bad.parent.mkdir(parents=True, exist_ok=True)
        fixture_bad.write_text("class Incomplete(\n", encoding="utf-8")

        # Stage a clean change to a.py, then break a.py ONLY in the unstaged working tree
        (self.repo / "a.py").write_text("import b  # clean staged\n\ndef handler(x):\n    return b.run(x)\n",
                                        encoding="utf-8")
        _git(self.repo, "add", "a.py")
        (self.repo / "a.py").write_text("def broken_unstaged(:\n", encoding="utf-8")

        staged = self._gate(staged=True)
        self.assertEqual(staged["verdict"], "PASS", staged["reasons"])
        self.assertEqual(staged["reasons"], [])
        # Explicit file list with --staged must still read the staged blob, not the broken worktree.
        staged_explicit = self._gate(staged=True, files=["a.py"])
        self.assertEqual(staged_explicit["verdict"], "PASS", staged_explicit["reasons"])
        self.assertEqual(staged_explicit["changed_files"], ["a.py"])


class SymbolEditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.worktree = self.root / "wt"
        self.worktree.mkdir()
        self.source = (
            "def deco(fn):\n"
            "    return fn\n\n"
            "@deco\n"
            "def greet(name):\n"
            "    return \"old\"\n\n"
            "class Svc:\n"
            "    def run(self, x):\n"
            "        return x\n"
        )
        (self.worktree / "src.py").write_text(self.source, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_replace_symbol_body_preserves_decorator_and_indentation(self):
        apply_edits(self.worktree, [
            {"op": "replace_symbol_body", "path": "src.py", "name": "greet",
             "body": "value = name.strip()\nreturn 'hi ' + value"},
            {"op": "replace_symbol_body", "path": "src.py", "name": "Svc.run", "body": "return x * 2"},
        ])
        text = (self.worktree / "src.py").read_text(encoding="utf-8")
        self.assertIn("@deco\ndef greet(name):", text)
        self.assertNotIn('return "old"', text)
        self.assertIn("    value = name.strip()", text)
        self.assertIn("        return x * 2", text)
        namespace: dict = {}
        exec(compile(text, "src.py", "exec"), namespace)
        self.assertEqual(namespace["greet"](" Bob "), "hi Bob")
        self.assertEqual(namespace["Svc"]().run(3), 6)

    def test_insert_after_symbol_top_level_and_method_keep_syntax(self):
        apply_edits(self.worktree, [
            {"op": "insert_after_symbol", "path": "src.py", "name": "greet",
             "content": "def extra():\n    return 42"},
            {"op": "insert_after_symbol", "path": "src.py", "name": "Svc.run",
             "content": "def stop(self):\n    return True"},
        ])
        text = (self.worktree / "src.py").read_text(encoding="utf-8")
        namespace: dict = {}
        exec(compile(text, "src.py", "exec"), namespace)
        self.assertEqual(namespace["extra"](), 42)
        self.assertTrue(namespace["Svc"]().stop())

    def test_missing_symbol_and_invalid_body_leave_file_unchanged(self):
        before = (self.worktree / "src.py").read_text(encoding="utf-8")
        with self.assertRaises(ValueError):
            apply_edits(self.worktree, [{"op": "replace_symbol_body", "path": "src.py",
                                          "name": "missing", "body": "return 1"}])
        self.assertEqual((self.worktree / "src.py").read_text(encoding="utf-8"), before)
        with self.assertRaises(ValueError):
            apply_edits(self.worktree, [{"op": "replace_symbol_body", "path": "src.py",
                                          "name": "greet", "body": "return ("}])
        self.assertEqual((self.worktree / "src.py").read_text(encoding="utf-8"), before)
        with self.assertRaises(ValueError):
            apply_edits(self.worktree, [{"op": "insert_after_symbol", "path": "src.py",
                                          "name": "greet", "content": "def broken(:\n    pass"}])
        self.assertEqual((self.worktree / "src.py").read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()
