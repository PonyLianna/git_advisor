import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from benchmarks import collect_training_dataset as collector
from benchmarks import dataset_baseline, mega_polygon_audit
from git_advisor.core.git import Repository


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    def commit(files: dict, message: str) -> str:
        for rel, content in files.items():
            target = repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", message)
        return _git(repo, "rev-parse", "HEAD")
    commit({"src/pkg/__init__.py": "", "src/pkg/core.py": "def helper(x):\n    return x\n"}, "init package")
    commit({"src/pkg/core.py": "def helper(x):\n    if x is None:\n        return 0\n    return x + 1\n",
            "README.md": "# docs\n"}, "Fix NaN handling in helper")
    commit({"src/pkg/core.py": "def helper(x):\n    return 0 if x is None else x + 2\n"}, "fix(helper): improve null branch")
    commit({"src/pkg/gen_pb2.py": "# generated\n"}, "chore: regenerate protobuf")
    commit({"src/pkg/core.py": "def helper(x):\n    return 0 if x is None else x + 3\n"}, "Apply black formatting")
    commit({"src/pkg/core.py": "def helper(x):\n    return 0 if x is None else x + 4\n"}, "Handle helper overflow edge case")
    return repo


class DatasetAndPolygonTests(unittest.TestCase):
    def test_polygon_catalog_covers_cohorts_and_pilot(self):
        self.assertEqual(len(mega_polygon_audit.CATALOG), 72)
        self.assertEqual(len(mega_polygon_audit.PAIRS), 5)
        self.assertEqual({row[0] for row in mega_polygon_audit.CATALOG}, {"A", "B", "C"})
        pilot = mega_polygon_audit.selected_repos("pilot", {"A", "B", "C"}, None)
        self.assertEqual(len(pilot), 16)
        self.assertEqual(len(mega_polygon_audit.selected_pairs("pilot", None)), 2)
        full = mega_polygon_audit.selected_repos("full", {"A", "B", "C"}, None)
        self.assertEqual(len(full), 72)
        summary = mega_polygon_audit.summarize([
            {"repo": "a/b", "cohort": "A", "status": "ok", "index_ms": 10, "ipynb_files": 2,
             "explore": {"p50_ms": 5}, "gate_core": {"core_ms": 2}, "advise": {"commits": 1}},
            {"repo": "c/d", "cohort": "B", "status": "error", "error": "boom"},
            {"pair": "x -> y", "cohort": "D", "status": "ok"},
        ])
        self.assertEqual(summary["repos_total"], 2)
        self.assertEqual(summary["repos_ok"], 1)
        self.assertEqual(summary["by_cohort"]["D"], {"total": 1, "ok": 1})
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "results.jsonl"
            parser_summary = Path(tmp) / "summary.json"
            code = mega_polygon_audit.main([
                "--tier", "full", "--cohorts", "D", "--skip-pairs", "--resume",
                "--output", str(output), "--summary-out", str(parser_summary),
            ])
            self.assertEqual(code, 0)
            self.assertTrue(parser_summary.is_file())

    def test_collector_schema_causal_filtering_and_manifest(self):
        self.assertTrue(collector._is_formatter_commit("Apply black formatting", ["a.py"], 1))
        self.assertFalse(collector._is_formatter_commit("Fix black screen bug", ["a.py"], 1))
        issues = [
            {"commit_sha": "abc", "created_at": 200, "title": "too late", "body": "future"},
            {"commit_sha": "abc", "created_at": 50, "title": "causal", "body": "issue text https://x"},
            {"commit_sha": "other", "created_at": 10, "title": "other commit", "body": "x"},
        ]
        chosen = collector.select_causal_issue(issues, "abc", 100)
        self.assertEqual(chosen["title"], "causal")
        self.assertEqual(collector.select_causal_issue(issues, "abc", 40), {})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_repo(root)
            records = collector.collect_repo_records(
                Repository(repo, allow_lazy_fetch=False), repo_name="fixture/repo",
                language_primary="python", max_commits=30, candidate_limit=20,
                max_changed_files=30, issues=issues,
            )
            self.assertGreaterEqual(len(records), 2)
            for record in records:
                self.assertEqual(record["schema"], "change-prediction-example-v1")
                self.assertEqual(record["parent_sha"], record["parent_sha"])
                self.assertTrue(record["positives"])
                self.assertTrue(record["candidates"])
                for key in ("repo", "language_primary", "commit_sha", "parent_sha", "timestamp", "query", "positives", "candidates"):
                    self.assertIn(key, record)
                self.assertIn("candidate_edges", record)
                for candidate in record["candidates"]:
                    for key in ("path", "label", "role", "language", "bm25_score", "cochange_score",
                                "history_knn_score", "recency_days", "commit_freq_90d", "in_degree",
                                "out_degree", "graph_hop_from_top_bm25", "is_notebook", "symbol_summary",
                                "docstring_head", "in_retrieval_pool"):
                        self.assertIn(key, candidate)
                    if candidate["path"] in {p["path"] for p in record["positives"]}:
                        self.assertEqual(candidate["label"], 1)
            # Non-train splits must not receive forced oracle-positive candidates; edges remap cleanly.
            injected = [{
                "candidates": [
                    {"path": "a.py", "label": 1, "in_retrieval_pool": False},
                    {"path": "b.py", "label": 0, "in_retrieval_pool": True},
                    {"path": "c.py", "label": 1, "in_retrieval_pool": True},
                ],
                "candidate_edges": [[0, 2, "dependency"], [1, 2, "dependent"]],
            }]
            cleaned = collector._without_injected_positives(injected)
            self.assertEqual([c["path"] for c in cleaned[0]["candidates"]], ["b.py", "c.py"])
            self.assertEqual(cleaned[0]["candidate_edges"], [[0, 1, "dependent"]])
            self.assertFalse(any("black formatting" in record["query"]["commit_subject"].lower() for record in records))
            self.assertFalse(any("regenerate protobuf" in record["query"]["commit_subject"].lower() for record in records))
            out = root / "dataset"
            code = collector.main(["--repo", str(repo), "--repo-name", "fixture/repo", "--split", "train",
                                   "--commits-per-repo", "30", "--output-dir", str(out), "--val-fraction", "0"])
            self.assertEqual(code, 0)
            shard = out / "train" / "fixture__repo.jsonl"
            self.assertTrue(shard.is_file())
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["totals_by_split"]["train"], len(records))
            self.assertEqual(len(manifest["shards"][0]["sha256"]), 64)

    def test_dataset_baseline_evaluates_and_seals(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_repo(root)
            out = root / "dataset"
            self.assertEqual(collector.main(["--repo", str(repo), "--repo-name", "fixture/repo", "--split", "train",
                                             "--commits-per-repo", "30", "--output-dir", str(out), "--val-fraction", "0"]), 0)
            result = dataset_baseline.evaluate_dataset(out)
            self.assertEqual(result["schema"], "dataset-baseline-v1")
            bucket = result["splits"]["train"]
            self.assertIn("bm25_only", bucket)
            self.assertIn("hybrid_zero_shot", bucket)
            self.assertIsNotNone(bucket["bm25_only"]["pass_at_5"])
            sealed_dir = root / "sealed"
            code = dataset_baseline.main(["--dataset", str(out), "--sealed-dir", str(sealed_dir)])
            self.assertEqual(code, 0)
            self.assertEqual(len(list(sealed_dir.glob("*.json"))), 1)


if __name__ == "__main__":
    unittest.main()
