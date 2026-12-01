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
from git_advisor.advisor import LLM_PLAN_SCHEMA, STRUCTURE_OPT_SCHEMA, optimize_structure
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


class StructureOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo_path = self.root / "repo"
        self.repo_path.mkdir()
        _git(self.repo_path, "init", "-b", "main")
        _git(self.repo_path, "config", "user.name", "Test")
        _git(self.repo_path, "config", "user.email", "test@example.com")

        # Build a repo containing ALL THREE structural defects:
        # 1. Duplicate helper `normalize_email` in both `pkg/auth/utils.py` and `pkg/billing/helpers.py`
        # 2. Misplaced file `pkg/billing/token_store.py` whose imports & callers all live in `pkg/auth`
        # 3. Dependency cycle between `pkg/core/engine.py` and `pkg/core/scheduler.py`
        _commit(self.repo_path, {
            "pkg/auth/utils.py": "def strip_spaces(s):\n    return s.strip()\n\ndef normalize_email(raw):\n    return strip_spaces(raw).lower()\n",
            "pkg/auth/login.py": "from pkg.auth.utils import normalize_email\nfrom pkg.billing.token_store import load_token, save_token\n\ndef login_user(raw):\n    em = normalize_email(raw)\n    save_token(em)\n    return load_token(em)\n",
            "pkg/auth/session.py": "from pkg.auth.utils import normalize_email\nfrom pkg.billing.token_store import load_token\n\ndef check_user(raw):\n    return load_token(normalize_email(raw))\n",
            "pkg/billing/token_store.py": "from pkg.auth.utils import strip_spaces\n\ndef save_token(k):\n    return strip_spaces(k)\n\ndef load_token(k):\n    return strip_spaces(k)\n",
            "pkg/billing/helpers.py": "from pkg.auth.utils import strip_spaces\n\ndef normalize_email(raw):\n    return strip_spaces(raw).lower()\n",
            "pkg/billing/invoice.py": "from pkg.billing.helpers import normalize_email\n\ndef send_invoice(raw):\n    return normalize_email(raw)\n",
            "pkg/core/engine.py": "from pkg.core.scheduler import schedule_job\n\ndef run_engine():\n    return schedule_job()\n",
            "pkg/core/scheduler.py": "from pkg.core.engine import run_engine\n\ndef schedule_job():\n    return run_engine()\n",
        }, "feat: initial architecture with duplication, misplacement, and cycle")

        _commit(self.repo_path, {
            "pkg/auth/utils.py": "def strip_spaces(s):\n    return s.strip()\n\ndef normalize_email(raw):\n    return strip_spaces(raw).casefold()\n",
            "pkg/billing/helpers.py": "from pkg.auth.utils import strip_spaces\n\ndef normalize_email(raw):\n    return strip_spaces(raw).casefold()\n",
        }, "fix: casefold email normalization in both helpers")

        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo_path), "main", None, None, ())

    def tearDown(self):
        self.tmp.cleanup()

    def test_detects_duplicates_misplaced_files_and_cycles_and_ranks_outcomes(self):
        with closing(sqlite3.connect(self.db)) as connection:
            report = optimize_structure(Index(connection), horizon=2, include_llm_context=True)

        self.assertEqual(report["schema"], STRUCTURE_OPT_SCHEMA)
        self.assertEqual(len(report["packet_sha256"]), 64)
        self.assertGreaterEqual(report["summary"]["duplicate_candidates"], 1)
        self.assertGreaterEqual(report["summary"]["misplaced_files"], 1)
        self.assertGreaterEqual(report["summary"]["dependency_cycles"], 1)
        self.assertTrue(report["summary"]["pareto_optimal_ids"])
        self.assertIsNotNone(report["summary"]["recommended_first"])

        kinds = {c["kind"] for c in report["candidates"]}
        self.assertTrue({"duplicate_symbol", "misplaced_file", "dependency_cycle"}.issubset(kinds))

        # Duplicate detector should recommend keeping auth/utils.py (2 callers) and retiring billing/helpers.py (1 caller)
        dup = next(c for c in report["candidates"] if c["kind"] == "duplicate_symbol")
        self.assertEqual(dup["details"]["keep"]["path"], "pkg/auth/utils.py")
        self.assertEqual(dup["details"]["retire"]["path"], "pkg/billing/helpers.py")

        # Misplacement detector should recommend moving pkg/billing/token_store.py -> pkg/auth
        move = next(c for c in report["candidates"] if c["kind"] == "misplaced_file")
        self.assertEqual(move["details"]["path"], "pkg/billing/token_store.py")
        self.assertEqual(move["details"]["recommended_subsystem"], "pkg/auth")
        self.assertGreaterEqual(move["details"]["cross_boundary_edges_reduced"], 2)

        # Cycle detector should catch engine.py <-> scheduler.py
        cyc = next(c for c in report["candidates"] if c["kind"] == "dependency_cycle")
        self.assertEqual(set(cyc["details"]["files"]), {"pkg/core/engine.py", "pkg/core/scheduler.py"})

        # Compact LLM context is attached and token-counted
        self.assertIn("llm_context", report)
        self.assertGreater(report["llm_context"]["tokens_est"], 0)

    def test_cli_and_http_optimize_structure(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = main(["--db", str(self.db), "optimize-structure", "--horizon", "2", "--llm-context"])
        self.assertEqual(code, 0)
        compact = json.loads(buf.getvalue())
        self.assertEqual(compact["schema"], LLM_PLAN_SCHEMA)
        self.assertTrue(compact["top_actions"])

        server = Viewer(self.db, 0, forecast_only=True)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            req = Request(
                f"{server.url}/api/optimize-structure",
                data=json.dumps({"horizon": 2, "llm_context": True}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Origin": server.url, "Host": server.host},
                method="POST",
            )
            with urlopen(req, timeout=10) as response:
                api_res = json.loads(response.read().decode("utf-8"))
            self.assertEqual(api_res["schema"], LLM_PLAN_SCHEMA)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_v2_ast_clones_dead_code_guards_directional_moves_and_lazy_cycles(self):
        repo2 = self.root / "repo_v2"
        repo2.mkdir()
        _git(repo2, "init", "-b", "main")
        _git(repo2, "config", "user.name", "Test")
        _git(repo2, "config", "user.email", "test@example.com")

        clone_body = (
            "    total = 0\n"
            "    items = []\n"
            "    for entry in records:\n"
            "        if entry is None:\n"
            "            continue\n"
            "        val = str(entry).strip()\n"
            "        if not val:\n"
            "            continue\n"
            "        items.append(val.lower())\n"
            "        total += len(val)\n"
            "    return total, items\n"
        )
        warn_body = (
            "    import warnings\n"
            "    errors = []\n"
            "    for item in queue:\n"
            "        if item is None:\n"
            "            continue\n"
            "        try:\n"
            "            warnings.warn(UserWarning(str(item)))\n"
            "        except UserWarning as exc:\n"
            "            errors.append(exc)\n"
            "    if len(errors) == 1:\n"
            "        raise errors[0]\n"
            "    return errors\n"
        )

        _commit(repo2, {
            # Shared high-fan-in core library (must NOT be flagged as misplaced!)
            "src/io_util/saferepr.py": "def safe_fmt(x):\n    return repr(x)\n",
            # Entrypoint & re-export shim (must NOT be flagged as misplaced!)
            "src/pkg/__main__.py": "from src.sub_a.worker import run_a\nfrom src.sub_b.handler import run_b\n\nrun_a([])\nrun_b([])\n",
            "src/shim.py": "from src.io_util.saferepr import safe_fmt\n\n__all__ = ['safe_fmt']\n",
            # Different-name AST clones + genuinely dead function + decorator-aliased fixture + __all__ export
            "src/sub_a/worker.py": (
                "from src.io_util.saferepr import safe_fmt\n\n"
                "__all__ = ['exported_api']\n\n"
                "def fixture(name=None):\n"
                "    return lambda fn: fn\n\n"
                "def run_a(records):\n"
                "    emit_thread_warns(records)\n"
                "    return safe_fmt(collect_orders(records))\n\n"
                "def collect_orders(records):\n" + clone_body + "\n"
                "def emit_thread_warns(queue):\n" + warn_body + "\n"
                "def orphaned_dead_helper(a, b):\n"
                "    x = a + b\n"
                "    y = x * 2\n"
                "    return y - 1\n\n"
                "@fixture(name='LineMatcher')\n"
                "def LineMatcher_fixture():\n"
                "    x = 1\n"
                "    y = 2\n"
                "    return x + y\n\n"
                "def exported_api(v):\n"
                "    out = safe_fmt(v)\n"
                "    return out.upper()\n"
            ),
            # Second copy of both clones with DIFFERENT function names + lazy import back-edge
            "src/sub_b/handler.py": (
                "from src.io_util.saferepr import safe_fmt\n"
                "from src.sub_c.config import load_cfg\n\n"
                "def run_b(records):\n"
                "    emit_unraisable_warns(records)\n"
                "    return safe_fmt(gather_invoices(records)) + str(load_cfg())\n\n"
                "def gather_invoices(records):\n" + clone_body + "\n"
                "def emit_unraisable_warns(queue):\n" + warn_body + "\n"
                "def install_hook():\n"
                "    return True\n"
            ),
            # Lazy function-body import creating CALLS-only back-edge to sub_b (NOT a hard import cycle!)
            # Mirrors pytest's config/__init__.py: top-level `import src.io_util.saferepr` binds `src`,
            # while `src.sub_b.handler` is imported lazily inside load_cfg().
            "src/sub_b/__init__.py": "",
            "src/sub_c/config.py": (
                "import src.io_util.saferepr\n\n"
                "def load_cfg():\n"
                "    import src.sub_b.handler\n"
                "    return src.io_util.saferepr.safe_fmt(src.sub_b.handler.install_hook())\n"
            ),
            # Test referencing LineMatcher alias
            "tests/test_worker.py": (
                "def test_uses_alias(LineMatcher):\n"
                "    assert LineMatcher is not None\n"
            ),
        }, "feat: v2 fixture repo")

        db2 = self.root / "v2.sqlite"
        write_index(db2, Repository(repo2), "main", None, None, ("src",))
        with closing(sqlite3.connect(db2)) as conn:
            report = optimize_structure(Index(conn), scope="src", horizon=2, limit=20)

        self.assertEqual(report["analysis_mode"], "ast_and_graph")
        # 1. Both different-name AST clones caught; stack-sensitive clone flagged and ranked after safe clone
        dups = [c for c in report["candidates"] if c["kind"] == "duplicate_symbol"]
        dup_names = {(d["details"]["keep"]["name"], d["details"]["retire"]["name"]) for d in dups}
        self.assertTrue(
            any({"collect_orders", "gather_invoices"} == set(pair) for pair in dup_names),
            f"Expected different-name AST clone pair in {dup_names}",
        )
        warn_dup = next(
            (d for d in dups if {"emit_thread_warns", "emit_unraisable_warns"} == {d["details"]["keep"]["name"], d["details"]["retire"]["name"]}),
            None,
        )
        self.assertIsNotNone(warn_dup)
        self.assertTrue(warn_dup["details"]["stack_sensitive"])
        self.assertIsNotNone(warn_dup["details"]["behavioral_warning"])

        # 2. Dead-code detector finds ONLY orphaned_dead_helper (not LineMatcher_fixture or exported_api)
        dead = [c["details"]["name"] for c in report["candidates"] if c["kind"] == "dead_symbol"]
        self.assertEqual(dead, ["orphaned_dead_helper"])

        # 3. Directional misplacement protects high fan-in saferepr.py, __main__.py, and shim.py
        moved = [c["details"]["path"] for c in report["candidates"] if c["kind"] == "misplaced_file"]
        self.assertNotIn("src/io_util/saferepr.py", moved)
        self.assertNotIn("src/pkg/__main__.py", moved)
        self.assertNotIn("src/shim.py", moved)

        # 4. Lazy function-body import is NOT flagged as a hard import cycle, but noted in lazy_coupling_notes
        self.assertEqual(report["summary"]["dependency_cycles"], 0)
        self.assertGreaterEqual(report["summary"]["lazy_coupling_sccs"], 1)

    def test_parent_to_child_subpackage_cycle_guard(self):
        repo3 = self.root / "repo_parent_child"
        repo3.mkdir()
        _git(repo3, "init", "-b", "main")
        _git(repo3, "config", "user.name", "Test")
        _git(repo3, "config", "user.email", "test@example.com")

        # Parent-package shared leaf `pkg/snapshots.py` imported heavily by `pkg/advisor/*` AND by `pkg/index.py`
        # Moving it into `pkg/advisor` would invert layering and create a pkg <-> pkg/advisor cycle.
        _commit(repo3, {
            "pkg/__init__.py": "",
            "pkg/models.py": "class Graph:\n    pass\n",
            "pkg/snapshots.py": "from pkg.models import Graph\n\ndef load_graph():\n    return Graph()\n",
            "pkg/index.py": "from pkg.snapshots import load_graph\n\ndef open_index():\n    return load_graph()\n",
            "pkg/advisor/__init__.py": "",
            "pkg/advisor/a.py": "from pkg.snapshots import load_graph\n\ndef run_a():\n    return load_graph()\n",
            "pkg/advisor/b.py": "from pkg.snapshots import load_graph\n\ndef run_b():\n    return load_graph()\n",
            "pkg/advisor/c.py": "from pkg.snapshots import load_graph\n\ndef run_c():\n    return load_graph()\n",
        }, "feat: parent leaf imported by parent index and child advisor")

        db3 = self.root / "parent_child.sqlite"
        write_index(db3, Repository(repo3), "main", None, None, ("pkg",))
        with closing(sqlite3.connect(db3)) as conn:
            report = optimize_structure(Index(conn), scope="pkg")
        moved = [c["details"]["path"] for c in report["candidates"] if c["kind"] == "misplaced_file"]
        self.assertNotIn("pkg/snapshots.py", moved)


if __name__ == "__main__":
    unittest.main()
