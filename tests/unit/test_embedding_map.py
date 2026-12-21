"""Unit tests for the lightweight 2D PCA embedding map and drift norm builder."""

import json
import unittest

from unittest.mock import patch

from git_advisor.core import embedding_map
from git_advisor.core.embedding_map import build_embedding_map


class EmbeddingMapTests(unittest.TestCase):
    def test_empty_rows(self):
        result = build_embedding_map([])
        self.assertEqual(result["schema"], "embedding-map-v1")
        self.assertEqual(result["points"], [])
        self.assertEqual(result["explained_variance"], [0.0, 0.0])

    def test_single_snapshot_has_zero_drift_and_origin(self):
        rows = [
            {
                "sha": "aaa111",
                "position": 1,
                "vector": json.dumps([1.0, 2.0, 3.0]),
                "commit_record": json.dumps({"subject": "init", "timestamp": 100}),
            }
        ]
        result = build_embedding_map(rows)
        self.assertEqual(len(result["points"]), 1)
        pt = result["points"][0]
        self.assertEqual(pt["sha"], "aaa111")
        self.assertEqual(pt["subject"], "init")
        self.assertEqual(pt["drift"], 0.0)
        self.assertEqual(pt["x"], 0.0)
        self.assertEqual(pt["y"], 0.0)

    def test_multiple_snapshots_compute_pca_and_drift(self):
        rows = [
            {"sha": "c2", "position": 2, "vector": [3.0, 0.0, 0.0], "commit_record": {"subject": "step 2"}},
            {"sha": "c1", "position": 1, "vector": [0.0, 0.0, 0.0], "commit_record": {"subject": "step 1"}},
            {"sha": "c3", "position": 3, "vector": [3.0, 4.0, 0.0], "commit_record": {"subject": "step 3"}},
        ]
        result = build_embedding_map(rows)
        pts = result["points"]
        self.assertEqual([p["sha"] for p in pts], ["c1", "c2", "c3"])
        self.assertEqual(pts[0]["drift"], 0.0)
        self.assertEqual(pts[1]["drift"], 3.0)
        self.assertEqual(pts[2]["drift"], 4.0)
        self.assertAlmostEqual(sum(result["explained_variance"]), 1.0, places=3)

    def test_max_points_keeps_latest_snapshots(self):
        rows = [
            {"sha": f"s{i}", "position": i, "vector": [float(i), 0.0], "commit_record": {"subject": f"m{i}"}}
            for i in range(5)
        ]
        result = build_embedding_map(rows, max_points=2)
        self.assertEqual([p["sha"] for p in result["points"]], ["s3", "s4"])

    def test_pure_python_fallback_without_numpy(self):
        rows = [
            {"sha": "c1", "position": 1, "vector": [0.0, 2.0], "commit_record": {"subject": "a"}},
            {"sha": "c2", "position": 2, "vector": [4.0, 6.0], "commit_record": {"subject": "b"}},
        ]
        with patch.object(embedding_map, "np", None):
            result = build_embedding_map(rows)
        self.assertEqual(len(result["points"]), 2)
        self.assertEqual(result["points"][0]["x"], -2.0)
        self.assertEqual(result["points"][1]["x"], 2.0)
        self.assertGreater(result["points"][1]["drift"], 0.0)


if __name__ == "__main__":
    unittest.main()
