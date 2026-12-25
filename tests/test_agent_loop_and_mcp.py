from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from git_advisor.__main__ import main
from git_advisor.application import AGENT_LOOP_SCHEMA, run_agent_loop
from git_advisor.interfaces.mcp.server import McpServer, serve_stdio
from git_advisor.git import Repository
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


class AgentLoopAndMcpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_path = self.root / "repo"
        self.repo_path.mkdir()
        _git(self.repo_path, "init", "-b", "main")
        _git(self.repo_path, "config", "user.name", "Test")
        _git(self.repo_path, "config", "user.email", "test@example.com")

        clone_body = (
            "    out = []\n"
            "    total = 0\n"
            "    for item in rows:\n"
            "        if item is None:\n"
            "            continue\n"
            "        cleaned = str(item).strip()\n"
            "        if not cleaned:\n"
            "            continue\n"
            "        out.append(cleaned.lower())\n"
            "        total += len(cleaned)\n"
            "    return total, out\n"
        )
        _commit(self.repo_path, {
            "src/pkg/__init__.py": "",
            "src/pkg/orders.py": (
                "def summarize_orders(rows):\n" + clone_body + "\n"
                "def orphaned_dead_fn(x, y):\n"
                "    z = x + y\n"
                "    w = z * 3\n"
                "    return w - 1\n"
            ),
            "src/pkg/invoices.py": (
                "def summarize_invoices(rows):\n" + clone_body
            ),
            "tests/test_orders.py": (
                "import unittest\n"
                "from pkg.orders import summarize_orders\n\n"
                "class OrderTests(unittest.TestCase):\n"
                "    def test_orders(self):\n"
                "        self.assertEqual(summarize_orders([' A ', None, 'bb']), (3, ['a', 'bb']))\n"
            ),
            "tests/test_invoices.py": (
                "import unittest\n"
                "from pkg.invoices import summarize_invoices\n\n"
                "class InvoiceTests(unittest.TestCase):\n"
                "    def test_invoices(self):\n"
                "        self.assertEqual(summarize_invoices([' X ', '', 'yy']), (3, ['x', 'yy']))\n"
            ),
        }, "feat: cloned orders & invoices plus orphaned dead function")

        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo_path), "main", None, None, ("src",))

    def tearDown(self):
        self.tmp.cleanup()

    def test_propose_verify_refine_recovers_from_rejected_attempt(self):
        seen_feedback: list[list[dict]] = []

        def mock_proposer(ctx: dict) -> dict:
            seen_feedback.append(ctx["previous_attempts"])
            if not ctx["previous_attempts"]:
                # Attempt 1: intentionally buggy consolidation (upper instead of lower) -> breaks tests!
                return {
                    "rationale": "Attempt 1: delegate summarize_invoices with buggy transform",
                    "edits": [{
                        "op": "write",
                        "path": "src/pkg/invoices.py",
                        "content": (
                            "from pkg.orders import summarize_orders\n\n"
                            "def summarize_invoices(rows):\n"
                            "    total, items = summarize_orders(rows)\n"
                            "    return total, [x.upper() for x in items]\n"
                        ),
                    }],
                }
            # Attempt 2: sees REJECTED_TESTS_FAILED feedback and fixes delegation cleanly!
            return {
                "rationale": "Attempt 2: delegate cleanly without altering casing",
                "edits": [{
                    "op": "write",
                    "path": "src/pkg/invoices.py",
                    "content": (
                        "from pkg.orders import summarize_orders\n\n"
                        "def summarize_invoices(rows):\n"
                        "    return summarize_orders(rows)\n"
                    ),
                }],
            }

        with closing(sqlite3.connect(self.db)) as conn:
            res = run_agent_loop(
                Index(conn),
                scope="src",
                candidate_id="dedup-1",
                proposer=mock_proposer,
                max_attempts=3,
                record_db=self.db,
            )

        self.assertEqual(res["schema"], AGENT_LOOP_SCHEMA)
        self.assertEqual(res["status"], "CERTIFIED")
        self.assertTrue(res["certified"])
        self.assertEqual(res["attempts_used"], 2)
        self.assertEqual(res["attempts"][0]["verdict"], "REJECTED_TESTS_FAILED")
        self.assertEqual(res["attempts"][1]["verdict"], "CERTIFIED_SAFE")
        self.assertIsNotNone(res["certified_edits"])
        # Confirm Attempt 2 actually received Attempt 1's exact failure feedback
        self.assertEqual(len(seen_feedback), 2)
        self.assertEqual(seen_feedback[0], [])
        self.assertEqual(seen_feedback[1][0]["verdict"], "REJECTED_TESTS_FAILED")
        self.assertIn("FAIL", seen_feedback[1][0]["test_tail"])
        # Original working tree stays untouched
        self.assertEqual(_git(self.repo_path, "status", "--porcelain"), "")

    def test_exhausted_budget_never_emits_uncertified_edits(self):
        def always_broken(_ctx: dict) -> dict:
            return {
                "rationale": "Always broken syntax",
                "edits": [{"op": "write", "path": "src/pkg/invoices.py", "content": "def broken(:\n"}],
            }

        with closing(sqlite3.connect(self.db)) as conn:
            res = run_agent_loop(
                Index(conn),
                scope="src",
                candidate_id="dedup-1",
                proposer=always_broken,
                max_attempts=2,
            )

        self.assertEqual(res["status"], "EXHAUSTED_REJECTED")
        self.assertFalse(res["certified"])
        self.assertEqual(res["attempts_used"], 2)
        self.assertEqual(res["final_verdict"], "REJECTED_SYNTAX_ERROR")
        self.assertIsNone(res["certified_edits"])

    def test_cli_agent_loop_deterministic_dead_code(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = main(["--db", str(self.db), "agent-loop", "--scope", "src", "--candidate", "dead-1", "--record"])
        self.assertEqual(code, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["status"], "CERTIFIED")
        self.assertTrue(out["certified"])
        self.assertEqual(out["attempts_used"], 1)
        self.assertIn("verification_id", out["final_verification"])


    def test_mcp_explore_composite_code_navigation(self):
        server = McpServer(self.db, default_scope="src", read_only=True)
        response = server.handle_message({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "git_advisor_explore", "arguments": {
                "symbol": "summarize_invoices", "max_tokens": 2400,
            }},
        })
        self.assertFalse(response["result"]["isError"], response["result"])
        payload = response["result"]["structuredContent"]
        self.assertEqual(payload["schema"], "explore-v1")
        self.assertEqual(payload["targets"][0]["path"], "src/pkg/invoices.py")
        self.assertTrue(payload["snippets"])
        self.assertRegex(payload["snippets"][0]["text"], r"^\d+\t")
        self.assertIn("def summarize_invoices", payload["snippets"][0]["text"])
        self.assertLessEqual(payload["token_budget"]["tokens_est"], 2400)
        self.assertIn("blast_radius", payload)
        self.assertIn("minimal_tests", payload)

    def test_mcp_server_protocol_tools_framing_and_readonly_guard(self):
        # 1. Direct JSON-RPC framing test (both JSONL and Content-Length LSP framing)
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "git_advisor_optimize_structure", "arguments": {"scope": "src", "llm_context": True},
            }},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
                "name": "git_advisor_select_tests", "arguments": {"scope": "src", "touched_files": ["src/pkg/orders.py"]},
            }},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
                "name": "git_advisor_agent_loop", "arguments": {"scope": "src", "candidate_id": "dead-1", "record": True},
            }},
        ]
        in_bytes = b"".join(json.dumps(r).encode("utf-8") + b"\n" for r in reqs)
        out_buf = io.BytesIO()
        rc = serve_stdio(self.db, default_scope="src", read_only=False, stdin=io.BytesIO(in_bytes), stdout=out_buf)
        self.assertEqual(rc, 0)

        replies = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
        self.assertEqual(len(replies), 5)  # Notification produces no reply
        self.assertEqual(replies[0]["result"]["serverInfo"]["name"], "git-advisor")
        self.assertIn("instructions", replies[0]["result"])
        self.assertLessEqual(len(replies[0]["result"]["instructions"]) / 4, 250)
        tools = replies[1]["result"]["tools"]
        for tool in tools:
            self.assertIn("annotations", tool)
            self.assertIsInstance(tool["annotations"]["readOnlyHint"], bool)
        read_only_flags = {tool["name"]: tool["annotations"]["readOnlyHint"] for tool in tools}
        self.assertTrue(read_only_flags["git_advisor_advise"])
        self.assertFalse(read_only_flags["git_advisor_verify_refactor"])
        tool_names = [t["name"] for t in replies[1]["result"]["tools"]]
        self.assertEqual(
            tool_names,
            [
                "git_advisor_list_indexes", "git_advisor_sync", "git_advisor_advise", "git_advisor_explore",
                "git_advisor_optimize_structure", "git_advisor_select_tests", "git_advisor_gate",
                "git_advisor_verify_refactor", "git_advisor_agent_loop",
            ],
        )
        self.assertFalse(replies[2]["result"]["isError"])
        self.assertEqual(replies[3]["result"]["structuredContent"]["selected_tests"][0]["path"], "tests/test_orders.py")
        self.assertEqual(replies[4]["result"]["structuredContent"]["status"], "CERTIFIED")

        # 2. Multi-repo dynamic database switching with NO default --db + git_advisor_list_indexes
        dyn_server = McpServer(database=None, default_scope="src", read_only=False)
        listed = dyn_server.handle_message({
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "git_advisor_list_indexes", "arguments": {"root_dir": str(self.root)}},
        })
        self.assertFalse(listed["result"]["isError"])
        self.assertEqual(listed["result"]["structuredContent"]["count"], 1)
        found_db = listed["result"]["structuredContent"]["indexes"][0]["database"]

        switched = dyn_server.handle_message({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "git_advisor_select_tests", "arguments": {"database": found_db, "touched_files": ["src/pkg/invoices.py"]}},
        })
        self.assertFalse(switched["result"]["isError"])
        self.assertEqual(switched["result"]["structuredContent"]["selected_tests"][0]["path"], "tests/test_invoices.py")

        # include_snippets is opt-in on the MCP advise tool and returns numbered snippets inside llm_context
        with_snippets = dyn_server.handle_message({
            "jsonrpc": "2.0", "id": 71, "method": "tools/call",
            "params": {"name": "git_advisor_advise", "arguments": {
                "database": found_db, "intent": "summarize orders invoices", "include_snippets": True,
            }},
        })
        self.assertFalse(with_snippets["result"]["isError"])
        self.assertTrue(with_snippets["result"]["structuredContent"].get("snippets"))

        # Recoverable guidance for missing file and empty scope (isError False); bad argument type stays isError True
        missing_file = dyn_server.handle_message({
            "jsonrpc": "2.0", "id": 72, "method": "tools/call",
            "params": {"name": "git_advisor_advise", "arguments": {
                "database": str(self.root / "missing.sqlite"), "intent": "x",
            }},
        })
        self.assertFalse(missing_file["result"]["isError"])
        self.assertEqual(missing_file["result"]["structuredContent"]["status"], "not_indexed")
        empty_scope = dyn_server.handle_message({
            "jsonrpc": "2.0", "id": 73, "method": "tools/call",
            "params": {"name": "git_advisor_advise", "arguments": {
                "database": found_db, "scope": "nope", "intent": "x",
            }},
        })
        self.assertFalse(empty_scope["result"]["isError"])
        self.assertEqual(empty_scope["result"]["structuredContent"]["status"], "not_indexed")
        bad_type = dyn_server.handle_message({
            "jsonrpc": "2.0", "id": 74, "method": "tools/call",
            "params": {"name": "git_advisor_advise", "arguments": {"database": 123, "intent": "x"}},
        })
        self.assertTrue(bad_type["result"]["isError"])

        # Missing database when no default --db produces recoverable guidance (isError False)
        missing = dyn_server.handle_message({
            "jsonrpc": "2.0", "id": 8, "method": "tools/call",
            "params": {"name": "git_advisor_optimize_structure", "arguments": {}},
        })
        self.assertFalse(missing["result"]["isError"])
        guidance = missing["result"]["structuredContent"]
        self.assertEqual(guidance["status"], "missing_database")
        self.assertIn("git_advisor_list_indexes", guidance["guidance"])

        # list_indexes without root_dir defaults to the configured database's directory (not process cwd)
        default_server = McpServer(self.db, default_scope="src", read_only=True)
        default_listing = default_server.handle_message({
            "jsonrpc": "2.0", "id": 8, "method": "tools/call",
            "params": {"name": "git_advisor_list_indexes", "arguments": {}},
        })
        self.assertFalse(default_listing["result"]["isError"])
        self.assertEqual(default_listing["result"]["structuredContent"]["root_dir"],
                         str(self.db.parent.resolve()))

        # 3. Read-only mode exposes only read-only tools and blocks git_advisor_verify_refactor
        ro_server = McpServer(self.db, default_scope="src", read_only=True)
        self.assertEqual(len(ro_server.tools()), 6)
        blocked = ro_server.handle_message({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": {"name": "git_advisor_verify_refactor", "arguments": {"candidate_id": "dead-1"}},
        })
        self.assertTrue(blocked["result"]["isError"])
        self.assertIn("--read-only", blocked["result"]["content"][0]["text"])

        # 3. Real subprocess stdio test via `python -m git_advisor --db ... mcp-serve` with Content-Length framing
        init_body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode("utf-8")
        lsp_msg = f"Content-Length: {len(init_body)}\r\n\r\n".encode("ascii") + init_body
        proc = subprocess.run(
            [sys.executable, "-m", "git_advisor", "--db", str(self.db), "mcp-serve", "--scope", "src", "--read-only"],
            input=lsp_msg,
            capture_output=True,
            timeout=20,
            check=True,
        )
        self.assertIn(b"Content-Length:", proc.stdout)
        self.assertIn(b'"result":{}', proc.stdout)


if __name__ == "__main__":
    unittest.main()
