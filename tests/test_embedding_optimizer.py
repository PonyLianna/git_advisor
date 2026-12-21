from importlib.util import find_spec
import json
import sqlite3
import unittest

from git_advisor.graph import Graph
from git_advisor.index import Index


PATH = "app/main.py"
SHAS = [str(i) * 40 for i in range(5)]


def endpoint(name):
    return {"path": PATH, "kind": "function", "name": name}


def request(*plans):
    return {"base_sha": SHAS[3], "scope": "app", "task": {"id": "check", "intent": "Share a helper",
            "acceptance_checks": ["Preserve existing calls."]}, "alternatives": [
                {"id": key, "intent": key, "anchor": PATH, "planned_paths": [PATH], "focus": "both",
                 "declarations": [action]} for key, action in plans]}


@unittest.skipUnless(find_spec("numpy"), "requires the embeddings extra")
class EmbeddingOptimizerTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.addCleanup(self.connection.close)
        self.connection.executescript("""
            CREATE TABLE git_advisor_index (id INTEGER, settings TEXT);
            CREATE TABLE git_advisor_snapshots (position INTEGER, sha TEXT, commit_record TEXT, changes TEXT, graph TEXT);
            INSERT INTO git_advisor_index VALUES (1, '{}');
        """)
        graph = Graph()
        graph.add_node("file", "file", "main.py", PATH, 1)
        graph.add_node("entry", "function", "entry", PATH, 1)
        graph.add_node("work", "function", "work", PATH, 2)
        graph.add_edge("entry", "CALLS", "work", PATH, 1, "test")
        for position, sha in enumerate(SHAS):
            if position:
                key = f"helper{position}"
                graph.add_node(key, "function", key, PATH, position + 2)
                graph.add_edge("file", "CONTAINS", key, PATH, position + 2, "test")
            commit = {"sha": sha, "parents": SHAS[position - 1:position]}
            self.connection.execute("INSERT INTO git_advisor_snapshots VALUES (?, ?, ?, ?, ?)",
                                    (position, sha, json.dumps(commit), json.dumps([{"path": PATH}]),
                                     json.dumps(graph.as_record())))
        self.index = Index(self.connection)

    def test_past_only_projection_blocks_a_cycle_and_retains_exact_addition(self):
        from git_advisor.embedding_optimizer import optimize

        cycle = {"change": "add", "relation": "CALLS", "source": endpoint("work"), "target": endpoint("entry")}
        addition = {"change": "add", "node": endpoint("planned")}
        base = self.index.find(SHAS[3])["graph"]
        result = optimize(self.index, request(("cycle", cycle), ("additional", addition)))
        self.assertEqual(result["projection"]["reference_shas"], SHAS[:4])
        self.assertEqual(result["best"], ["additional"])
        self.assertIsNone(result["recommendation"]["preferred"])
        self.assertIn("only_one_projected_plan", result["recommendation"]["reasons"])
        blocked, projected = result["alternatives"]
        self.assertTrue(blocked["call_cycles"])
        self.assertEqual(projected["exact_delta"]["added_nodes"][0]["name"], "planned")
        self.assertEqual(projected["metrics"]["changed_facts"], 2)
        self.assertEqual(projected["forecast"]["support"], 3)
        self.assertEqual(projected["metrics"]["residual_median"], 0)
        self.assertEqual(self.index.find(SHAS[3])["graph"], base)

    def test_required_forecast_abstains_on_incomparable_evidence_and_future_goal_is_rejected(self):
        from git_advisor.embedding_optimizer import optimize

        data = request(("add", {"change": "add", "node": endpoint("planned")}),
                       ("remove", {"change": "remove", "node": endpoint("helper1")}))
        result = optimize(self.index, data, {"weights": {"residual_median": 1}})
        self.assertEqual(result["status"], "insufficient_history_for_objective")
        self.assertEqual(result["ranking"], [])
        with self.assertRaisesRegex(ValueError, "at or before"):
            optimize(self.index, data, {"target_sha": SHAS[4]})

    def test_boundary_dependency_requires_review_while_retaining_the_scored_order(self):
        from git_advisor.embedding_optimizer import optimize

        add_helper = {"change": "add", "node": endpoint("planned")}
        add_call = {"change": "add", "relation": "CALLS", "source": endpoint("entry"), "target": endpoint("helper1")}
        data = request(("helper", add_helper), ("call", add_call))
        controls = {"weights": {"embedding_distance": 0, "cross_file_additions": 0}}
        result = optimize(self.index, data, controls)
        self.assertEqual(result["recommendation"]["preferred"], "call")
        base = self.index.graph(self.index.find(SHAS[3]))
        base.add_node("library", "file", "shared.py", "lib/shared.py", 1)
        base.add_edge("work", "CALLS", "library", PATH, 2, "test")
        base.diagnostic(PATH, 3, "unresolved_route", "Dynamic route")
        self.connection.execute("UPDATE git_advisor_snapshots SET graph = ? WHERE sha = ?",
                                (json.dumps(base.as_record()), SHAS[3]))

        result = optimize(self.index, data, controls)
        self.assertEqual(result["best"], ["call"])
        self.assertIsNone(result["recommendation"]["preferred"])
        self.assertEqual(result["recommendation"]["reasons"], ["incomplete_graph_evidence"])
        evidence = result["alternatives"][0]["graph_evidence"]
        self.assertEqual(evidence["boundary_dependencies"][0]["target"], "lib/shared.py")
        self.assertEqual(evidence["diagnostics"][0]["line"], 3)

    def test_recommendation_uses_joint_weight_extremes(self):
        from git_advisor.embedding_optimizer import recommendation

        evidence = {"unrepresented_paths": [], "diagnostics": [], "boundary_dependency_count": 0}
        ranking = [{"id": "lead", "metrics": {"distance": 1, "count": 4}, "graph_evidence": evidence},
                   {"id": "other", "metrics": {"distance": 4, "count": 2}, "graph_evidence": evidence}]
        result = recommendation(ranking, ["lead"], {"distance": 1, "count": 1})
        self.assertEqual(result["score_gaps"][0]["minimum_gap"], -0.25)
        self.assertEqual(result["reasons"], ["ranking_sensitive_to_weights"])
        self.assertIsNone(result["preferred"])
