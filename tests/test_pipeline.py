from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from fixtures.pilot_repo import build
from git_advisor.core.git import Repository
from git_advisor.core.graph import DIMENSIONS, embedding_delta, graph_delta
from git_advisor.core.index import Index, write_index


class FixturePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        cls.repo_path = root / "fixture"
        cls.revisions = build(cls.repo_path)
        cls.database = root / "architecture.sqlite"
        cls.repo = Repository(cls.repo_path)
        cls.result = write_index(cls.database, cls.repo, "main", None, None, ())
        cls.connection = sqlite3.connect(cls.database)
        cls.addClassCleanup(cls.connection.close)
        cls.index = Index(cls.connection)

    def read(self, revision):
        return self.index.graph(self.index.find(self.revisions[revision]))

    def assert_edge(self, graph, source, relation, target):
        self.assertIn((source, relation, target), {
            (graph.nodes[edge.source].name, edge.relation, graph.nodes[edge.target].name)
            for edge in graph.edges.values()
        })

    def test_initial_path_to_table(self):
        graph = self.read("initial")
        endpoint = "POST /api/v1/customers/sync"
        for edge in (
            ("CustomerScreen", "CALLS", "sendCustomerSync"),
            ("sendCustomerSync", "SENDS", endpoint),
            (endpoint, "REQUESTS", endpoint),
            (endpoint, "HANDLED_BY", "sync_endpoint"),
            ("sync_endpoint", "CALLS", "sync_customer"),
            ("sync_customer", "CALLS", "save_customer"),
            ("save_customer", "USES_MODEL", "Customer"),
            ("Customer", "MAPS_TO", "customers"),
        ):
            self.assert_edge(graph, *edge)

    def test_connector_and_file_rename(self):
        before, after = self.read("connector"), self.read("move")
        self.assert_edge(before, "sync_customer", "CALLS", "fetch_customer")
        old_id = next(key for key, item in before.nodes.items() if item.name == "sync_customer")
        self.assertEqual(after.nodes[old_id].path, "backend/app/services/sync.py")
        self.assert_edge(after, "sync_endpoint", "CALLS", "sync_customer")
        data = json.loads(self.index.find(self.revisions["move"])["changes"])
        self.assertIn({"status": "R100", "previous_path": "backend/app/service.py",
                       "path": "backend/app/services/sync.py"}, data)
        deleted = graph_delta(self.read("rebind"), self.read("delete"))
        self.assertIn("fetch_customer", {node["name"] for node in deleted["removed_nodes"]})

    def test_route_rebinding_rechecks_unchanged_client(self):
        graph = self.read("route_change")
        self.assertFalse(any(edge.relation == "REQUESTS" for edge in graph.edges.values()))
        self.assertIn("unresolved_request", {diagnostic["kind"] for diagnostic in graph.diagnostics})
        graph = self.read("rebind")
        endpoint = "POST /api/v1/customers/import"
        self.assert_edge(graph, endpoint, "REQUESTS", endpoint)

    def test_formatting_control_and_trajectory(self):
        delta = graph_delta(self.read("delete"), self.read("format"))
        self.assertTrue(all(not group for group in delta.values()))
        before, after = [json.loads(self.index.find(self.revisions[key])["vector"]) for key in ("delete", "format")]
        self.assertEqual(embedding_delta(after, before), ([0] * DIMENSIONS, 0.0))
        result = subprocess.run([sys.executable, "-m", "git_advisor", "--db", str(self.database), "trajectory",
                                 "--scope", "frontend/src", "--hops", "3", "--structure"],
                                check=True, capture_output=True, text=True, encoding="utf-8")
        timeline = json.loads(result.stdout)
        snapshots = timeline["snapshots"]
        self.assertIsNone(snapshots[0]["delta_l2"])
        formatting = next(row for row in snapshots if row["sha"] == self.revisions["format"])
        self.assertEqual(formatting["delta_l2"], 0.0)
        self.assertEqual(formatting["structure_movement"]["delta"], [])
        self.assertIsNone(snapshots[0]["structure_movement"])
        reconstructed = {tuple(key) for key in timeline["structure"]["initial"]}
        for row in snapshots[1:]:
            for change in row["structure_movement"]["delta"]:
                coordinate = tuple(change["coordinate"])
                if change["value"] == 1:
                    self.assertNotIn(coordinate, reconstructed)
                    reconstructed.add(coordinate)
                else:
                    reconstructed.remove(coordinate)
        last = subprocess.run([sys.executable, "-m", "git_advisor", "--db", str(self.database), "embed", snapshots[-1]["sha"],
                               "--scope", "frontend/src", "--hops", "3", "--structure"],
                              check=True, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(reconstructed, {tuple(key) for key in json.loads(last.stdout)["structure"]["coordinates"]})

    def test_merge_first_parent_and_repeat_index(self):
        self.assertEqual(self.result["commits"], 9)
        self.assertNotIn(self.revisions["branch"], [row["sha"] for row in self.index.rows()])
        row = self.index.find(self.revisions["merge"])
        metadata = json.loads(row["commit_record"])
        self.assertEqual(metadata["parents"], [self.revisions["main"], self.revisions["branch"]])
        graph = self.index.graph(row)
        self.assert_edge(graph, "GET /api/v1/customers/status", "HANDLED_BY", "status")
        self.assertTrue(any(change["path"] == "backend/app/routes.py" for change in json.loads(row["changes"])))
        rerun = write_index(self.database, self.repo, "main", None, None, ())
        self.assertEqual((rerun["indexed"], rerun["reused"]), (0, 9))

    def test_resume_reuses_prefix_and_preserves_graph(self):
        with TemporaryDirectory() as folder:
            database = Path(folder) / "resumed.sqlite"
            write_index(database, self.repo, self.revisions["move"], None, None, ())
            result = write_index(database, self.repo, "main", None, None, ())
            self.assertEqual((result["indexed"], result["reused"]), (6, 3))
            with closing(sqlite3.connect(database)) as connection:
                resumed = Index(connection)
                self.assertEqual(self.index.find(None)["graph"], resumed.find(None)["graph"])


if __name__ == "__main__":
    unittest.main()
