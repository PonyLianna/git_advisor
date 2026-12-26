"""Regression tests for MCP cold-start DX, multi-scope/frozen audit, CloneDrift, PerfRule, and lineage parity tests."""

from contextlib import closing, redirect_stdout
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from git_advisor.application.audit import optimize_structure
from git_advisor.application.audit.rules.clone_drift import ast_contract_diff
from git_advisor.application.audit.rules.perf import detect_perf_hotspots
from git_advisor.application.test_selector import select_tests
from git_advisor.core.index import Index
from git_advisor.core.source import index_source
from git_advisor.interfaces.cli.main import _hoist_db_option, run as cli_run
from git_advisor.interfaces.mcp.server import McpServer


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


class McpColdStartAndCliTests(unittest.TestCase):
    def test_cli_hoists_db_option_after_subcommand(self):
        self.assertEqual(
            _hoist_db_option(["index", ".", "--db", "out.sqlite", "--limit", "5"]),
            ["--db", "out.sqlite", "index", ".", "--limit", "5"],
        )
        self.assertEqual(
            _hoist_db_option(["sync", ".", "--db=out.sqlite"]),
            ["--db=out.sqlite", "sync", "."],
        )

    def test_mcp_sync_and_list_indexes_discover_central_cache_from_foreign_cwd(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "demo_repo"
            cache_dir = root / "cache_indexes"
            foreign_cwd = root / "ide_install_dir"
            repo.mkdir()
            foreign_cwd.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.invalid")
            _commit(repo, {"pkg/app.py": "def run(x):\n    return x + 1\n"}, "feat: initial")

            with patch.dict(os.environ, {"GIT_ADVISOR_INDEX_CACHE_DIR": str(cache_dir)}):
                # CLI with --db AFTER subcommand succeeds
                custom_db = root / "after_flag.sqlite"
                rc = cli_run(["index", str(repo), "--db", str(custom_db), "--limit", "5"])
                self.assertEqual(rc, 0)
                self.assertTrue(custom_db.is_file())

                # MCP sync creates index in central cache without shell
                server = McpServer(None, preset="full", read_only=False, hot_reload=False)
                synced = server.call_tool("git_advisor_sync", {"repo_path": str(repo)})
                self.assertEqual(synced["mode"], "index")
                self.assertEqual(synced["freshness"], "current")
                db_path = Path(synced["database"])
                self.assertTrue(db_path.is_file())
                self.assertEqual(db_path.parent.resolve(), cache_dir.resolve())

                # Subsequent commit syncs incrementally
                _commit(repo, {"pkg/app.py": "def run(x):\n    return x + 2\n"}, "fix: increment")
                synced2 = server.call_tool("git_advisor_sync", {"repo_path": str(repo)})
                self.assertEqual(synced2["mode"], "sync")
                self.assertGreaterEqual(synced2["synced_commits"], 1)

                # From a foreign cwd, ListIndexesTool still discovers central cache & matches repo_path
                old_cwd = Path.cwd()
                try:
                    os.chdir(foreign_cwd)
                    listed = server.call_tool("git_advisor_list_indexes", {"repo_path": str(repo)})
                finally:
                    os.chdir(old_cwd)
                self.assertGreaterEqual(listed["count"], 1)
                self.assertEqual(Path(listed["matched_database"]).resolve(), db_path.resolve())

                # Read-only MCP blocks git_advisor_sync
                ro_server = McpServer(None, preset="full", read_only=True, hot_reload=False)
                with self.assertRaises(ValueError):
                    ro_server.call_tool("git_advisor_sync", {"repo_path": str(repo)})


    def test_mcp_sync_resolves_git_url_cache_target_by_repo_slug(self):
        from git_advisor.application.indexing import IndexingService

        with TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            with patch.dict(os.environ, {"GIT_ADVISOR_INDEX_CACHE_DIR": str(cache_dir)}), \
                 patch.object(IndexingService, "index", return_value={"schema": "index-v1"}) as indexed:
                server = McpServer(None, preset="review", read_only=False, hot_reload=False)
                synced = server.call_tool("git_advisor_sync", {
                    "repo_path": "https://github.com/org/sample-repo.git",
                })
                self.assertEqual(synced["mode"], "index")
                db_path = Path(synced["database"])
                self.assertEqual(db_path.parent.resolve(), cache_dir.resolve())
                self.assertIn("sample-repo-", db_path.name)
                self.assertNotIn("jepa_git", db_path.name)
                called_db = Path(indexed.call_args.kwargs["database"])
                self.assertEqual(called_db.resolve(), db_path.resolve())


    def test_indexing_degrades_gracefully_without_typescript_or_polyglot(self):
        from git_advisor.extractors.treesitter_universal import UniversalTreeSitterExtractor

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "ts_repo"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.invalid")
            _commit(repo, {
                "frontend/src/app.ts": "export function add(a: number, b: number): number {\n  return a + b;\n}\n",
            }, "feat: typescript file without node_modules")
            db = root / "idx.sqlite"
            with patch("git_advisor.extractors.base.inspect_typescript",
                       side_effect=ValueError("TypeScript is required for frontend analysis. Run `npm ci`.")):
                with patch.object(UniversalTreeSitterExtractor, "available", return_value=False):
                    result = index_source(db, str(repo), "HEAD", None, None, ())
            self.assertEqual(result["commits"], 1)
            with closing(sqlite3.connect(db)) as conn:
                conn.row_factory = sqlite3.Row
                idx = Index(conn)
                graph = idx.graph(idx.find(None))
            self.assertIn("typescript_parser_unavailable", str(graph.diagnostics))
            self.assertIn("frontend/src/app.ts", {node.path for node in graph.nodes.values()})


class AuditRulesAndLineageTests(unittest.TestCase):
    def test_clone_contract_diff_catches_literal_and_call_drift(self):
        src_old = (
            "def split_params(named_params):\n"
            "    adamw_group = []\n"
            "    muon_group = []\n"
            "    for name, p in named_params:\n"
            "        if 'bias' in name or 'delta_cells' in name:\n"
            "            adamw_group.append(p)\n"
            "        else:\n"
            "            muon_group.append(p)\n"
            "    return AdamW(adamw_group), Muon(muon_group)\n"
        )
        src_new = (
            "def split_params(named_params):\n"
            "    adamw_group = []\n"
            "    muon_group = []\n"
            "    for name, p in named_params:\n"
            "        if 'bias' in name:\n"
            "            adamw_group.append(p)\n"
            "        else:\n"
            "            muon_group.append(p)\n"
            "    return AdamW(adamw_group), Muon(muon_group)\n"
        )
        diff = ast_contract_diff(src_old, 1, "split_params", src_new, 1, "split_params")
        self.assertIsNotNone(diff)
        self.assertIn("'delta_cells'", diff["only_in_keep_literals"])

    def test_perf_rulepack_detects_all_four_static_hotspots(self):
        sources = {
            "core/hot.py": (
                "from concurrent.futures import ProcessPoolExecutor\n"
                "import torch\n\n"
                "def run_batch(items):\n"
                "    with ProcessPoolExecutor(max_workers=2) as pool:\n"
                "        return list(pool.map(str, items))\n\n"
                "def decode_step(cache, step_tensors):\n"
                "    compiled = torch.compile(lambda z: z)\n"
                "    out = cache\n"
                "    for t in step_tensors:\n"
                "        out = torch.cat([out, t], dim=1)\n"
                "    if out.any():\n"
                "        return compiled(out).item()\n"
                "    return 0\n"
            ),
        }
        hits = detect_perf_hotspots(sources)
        rules = {h["rule"] for h in hits}
        self.assertEqual(
            rules,
            {"process_pool_in_function", "torch_cat_in_loop", "gpu_cpu_sync_in_hot_path", "uncached_torch_compile"},
        )
        self.assertEqual(detect_perf_hotspots(sources, profile="off"), [])

    def test_multiscope_exclude_frozen_pin_and_lineage_parity_tests(self):
        donor_code = (
            "def route_groups(named_params, lr=1e-3, wd=0.01):\n"
            "    adam = []\n"
            "    muon = []\n"
            "    skipped = 0\n"
            "    for name, p in named_params:\n"
            "        if p is None:\n"
            "            skipped += 1\n"
            "            continue\n"
            "        if 'bias' in name or 'delta_cells' in name:\n"
            "            adam.append((name, p, lr))\n"
            "        else:\n"
            "            muon.append((name, p, wd))\n"
            "    total = len(adam) + len(muon)\n"
            "    return {'adam': adam, 'muon': muon, 'total': total, 'skipped': skipped}\n"
        )
        refactored_clone = (
            "def route_groups(named_params, lr=1e-3, wd=0.01):\n"
            "    adam = []\n"
            "    muon = []\n"
            "    skipped = 0\n"
            "    for name, p in named_params:\n"
            "        if p is None:\n"
            "            skipped += 1\n"
            "            continue\n"
            "        if 'bias' in name:\n"
            "            adam.append((name, p, lr))\n"
            "        else:\n"
            "            muon.append((name, p, wd))\n"
            "    total = len(adam) + len(muon)\n"
            "    return {'adam': adam, 'muon': muon, 'total': total, 'skipped': skipped}\n"
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "proj"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.invalid")
            pin_hash = "a" * 64
            _commit(
                repo,
                {
                    "scripts/week1_cb18.py": donor_code,
                    "src/core/optim.py": refactored_clone,
                    "tests/test_week1_cb18_duel.py": (
                        "import unittest\n"
                        "from scripts.week1_cb18 import route_groups\n\n"
                        "class DuelTests(unittest.TestCase):\n"
                        "    def test_delta_cells_routed_to_adam(self):\n"
                        "        adam, muon = route_groups([('delta_cells.w', 1)])\n"
                        "        self.assertEqual(len(adam), 1)\n"
                    ),
                    "docs/DOCS_VALIDATION.md": f"| `scripts/week1_cb18.py` | `{pin_hash}` |\n",
                },
                "feat: add donor, refactored clone, test, and sha256 validation pin",
            )
            db = root / "idx.sqlite"
            index_source(db, str(repo), "HEAD", None, None, ())

            with closing(sqlite3.connect(db)) as conn:
                conn.row_factory = sqlite3.Row
                idx = Index(conn)

                # 1. Multi-scope audit + auto-detected SHA-256 frozen archive + contract_diff
                plan = optimize_structure(idx, scopes=("src", "scripts"), include_llm_context=True)
                self.assertIn("scripts/week1_cb18.py", plan["frozen_paths_detected"])
                dedups = [c for c in plan["candidates"] if c["kind"] == "duplicate_symbol"]
                self.assertTrue(dedups, plan["candidates"])
                self.assertTrue(dedups[0]["details"].get("frozen_archive"))
                self.assertIsNotNone(dedups[0]["details"].get("contract_diff"))
                self.assertIn("frozen archive", dedups[0]["gain_summary"])

                # 2. Exclude scripts/** removes the donor clone pair
                filtered = optimize_structure(idx, scopes=("src", "scripts"), exclude=("scripts/**",))
                self.assertEqual([c for c in filtered["candidates"] if c["kind"] == "duplicate_symbol"], [])

                # CLI exposes the same multi-scope/exclude/frozen/profile flags.
                output = io.StringIO()
                with redirect_stdout(output):
                    rc = cli_run([
                        "--db", str(db), "optimize-structure", "--scopes", "src,scripts",
                        "--exclude", "scripts/**", "--frozen-paths", "scripts/week1_cb18.py",
                        "--profile", "off", "--limit", "5",
                    ])
                self.assertEqual(rc, 0)
                cli_plan = json.loads(output.getvalue())
                self.assertEqual(cli_plan["scopes"], ["src", "scripts"])
                self.assertEqual(cli_plan["summary"]["perf_hotspots"], 0)

                # 3. Clone-lineage test transfer surfaces donor's oracle test for refactored clone!
                sel = select_tests(idx, touched_files=["src/core/optim.py"])
                parity_paths = [item["path"] for item in sel["lineage_parity_tests"]]
                self.assertIn("tests/test_week1_cb18_duel.py", parity_paths)


if __name__ == "__main__":
    unittest.main()
