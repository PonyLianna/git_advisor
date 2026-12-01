from collections import Counter
from dataclasses import asdict
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from git_advisor.graph import Graph
from git_advisor.graph_actions import (Endpoint, NodeOperation, Operation, delta_footprint, footprint, parse_operation,
                                    parse_operations, project, projected_call_cycles, residual_history, score)
from git_advisor.structure_embedding import coordinates, displacement


class GraphActionTests(unittest.TestCase):
    def test_projected_cycle_includes_the_existing_same_file_and_cross_file_return_path(self):
        graph = Graph()
        a = graph.add_node("a", "function", "a", "app/mod.py", 1)
        b = graph.add_node("b", "function", "b", "app/mod.py", 5)
        c = graph.add_node("c", "function", "c", "lib/shared.py", 1)
        graph.add_edge(a, "CALLS", b, "app/mod.py", 2, "test")
        graph.add_edge(b, "CALLS", c, "app/mod.py", 6, "test")
        add = Operation("add", Endpoint.node(graph.nodes[c]), "CALLS", Endpoint.node(graph.nodes[a]))
        remove = Operation("remove", Endpoint.node(graph.nodes[b]), "CALLS", Endpoint.node(graph.nodes[c]))
        cycle, = projected_call_cycles(graph, (add,))
        self.assertEqual([(call["source"]["name"], call["target"]["name"]) for call in cycle["calls"]],
                         [("a", "b"), ("b", "c"), ("c", "a")])
        self.assertEqual([call["line"] for call in cycle["calls"] if call["origin"] == "indexed"], [2, 6])
        self.assertEqual(projected_call_cycles(graph, (add, remove)), [])
        self.assertEqual(projected_call_cycles(graph, (add, NodeOperation("remove", Endpoint.node(graph.nodes[b])))), [])

    def test_cycles_can_be_formed_jointly_without_reporting_unchanged_cycles(self):
        graph = Graph()
        a = graph.add_node("a", "function", "a", "app/mod.py", 1)
        b = graph.add_node("b", "function", "b", "app/mod.py", 3)
        graph.add_edge(a, "CALLS", b, "app/mod.py", 2, "test")
        graph.add_edge(b, "CALLS", a, "app/mod.py", 4, "test")
        new = Endpoint("app/mod.py", "function", "c")
        source = Endpoint.node(graph.nodes[b])
        out = Operation("add", source, "CALLS", new)
        back = Operation("add", new, "CALLS", source)
        self.assertEqual(projected_call_cycles(graph, (out,)), [])
        warnings = projected_call_cycles(graph, (NodeOperation("add", new), back, out))
        self.assertEqual(len(warnings), 1)
        self.assertEqual([step["origin"] for step in warnings[0]["calls"]], ["declared", "declared"])

    def test_project_and_score_a_new_helper_without_consuming_an_unrelated_call(self):
        before = Graph()
        file = before.add_node("repo", "file", "repo.py", "app/repo.py", 1)
        existing = before.add_node("save", "function", "save", "app/repo.py", 2)
        caller = before.add_node("handler", "function", "handler", "app/route.py", 1)
        new_helper = Endpoint("app/repo.py", "function", "normalize")
        call = Operation("add", new_helper, "CALLS", Endpoint.node(before.nodes[existing]))
        explicit = [asdict(NodeOperation("add", new_helper)), asdict(call), asdict(call)]
        projected = project(before, parse_operations(explicit), "app", ("app",))
        self.assertEqual(projected["declared_count"], 3)
        self.assertEqual([row["provenance"] for row in projected["facts"]],
                         ["explicit", "explicit", "containment_from_new_node"])

        after = Graph.from_record(before.as_record())
        helper = after.add_node("normalize", "function", "normalize", "app/repo.py", 8)
        after.add_edge(file, "CONTAINS", helper, "app/repo.py", 8, "test")
        after.add_edge(helper, "CALLS", existing, "app/repo.py", 9, "test")
        after.add_edge(caller, "CALLS", helper, "app/route.py", 4, "test")
        facts = tuple(parse_operation(row["operation"]) for row in projected["facts"])
        result = score(before, after, facts)
        self.assertEqual((result["total"], result["fulfilled"], result["residual"]), (4, 3, 1))
        observed = delta_footprint(displacement(coordinates(before), coordinates(after)))
        self.assertEqual(observed - footprint(facts), Counter({("add", "edge", "CALLS"): 1}))

    def test_reject_ambiguous_conflicting_and_outside_scope_operations(self):
        before = Graph()
        node = Endpoint("app/api.py", "function", "view")
        outside = Endpoint("tools/data.py", "function", "build")
        before.add_node("view1", node.kind, node.name, node.path, 2)
        before.add_node("view2", node.kind, node.name, node.path, 5)
        unused = Endpoint("app/api.py", "function", "unused")
        planned = (NodeOperation("remove", node), NodeOperation("add", outside),
                   NodeOperation("add", unused), NodeOperation("remove", unused))
        projected = project(before, planned, "app")
        self.assertEqual(projected["declared_count"], 0)
        self.assertEqual({row["reason"] for row in projected["rejected"]},
                         {"ambiguous_endpoint", "outside_scope", "conflicting_changes"})

    def test_removing_a_node_accounts_for_its_edges_and_flags_unfulfilled_facts(self):
        before = Graph()
        file = before.add_node("file", "file", "api.py", "api.py", 1)
        node = before.add_node("handler", "function", "handler", "api.py", 2)
        before.add_edge(file, "CONTAINS", node, "api.py", 2, "test")
        removal = NodeOperation("remove", Endpoint.node(before.nodes[node]))
        projected = project(before, (removal,))
        self.assertEqual(projected["facts"][-1]["provenance"], "incident_to_removed_node")
        result = score(before, before, tuple(parse_operation(row["operation"]) for row in projected["facts"]))
        self.assertEqual((result["fulfilled"], result["residual"], len(result["unmatched_operations"])), (0, 0, 2))

    def test_residual_history_requires_the_complete_signed_footprint(self):
        call = ("add", "edge", "CALLS")
        function = ("add", "node", "function")
        needed = Counter({call: 1, function: 1})
        samples = [("a", Counter({call: 1, function: 1})), ("b", Counter({call: 5, function: 1})),
                   ("c", Counter({call: 2, function: 1})), ("d", Counter({("remove", "edge", "CALLS"): 30}))]
        estimate = residual_history(needed, samples)
        self.assertEqual((estimate["support"], estimate["residual_median"], estimate["total_if_fulfilled"]), (3, 1, 3))
        self.assertEqual(residual_history(needed, samples[:2])["status"], "insufficient_analogues")

    @unittest.skipUnless(find_spec("numpy"), "requires the optional benchmark dependencies")
    def test_residual_replay_excludes_the_target_repository_from_transfer(self):
        from fixtures.benchmark_residual_transfer import replay
        from git_advisor.prospective import write_record

        shape = [["add", "edge", "CALLS", 1]]
        request = {"id": "held-out", "family": "flask", "primary_action": "add_call", "footprint": shape,
                   "context": [1., 1., 1., 1.], "budget": 3}
        training = []
        for family, residual in (("flask", 30), ("httpx", 2)):
            for slot in range(3):
                case_id = f"{family}-{slot}"
                training.append({"request": request | {"id": case_id, "family": family},
                                 "observed": {"id": case_id, "child": case_id, "family": family,
                                              "projected": 1, "matched": 1, "residual": residual,
                                              "extent": [["add", "edge", "CALLS", residual + 1]]}})
        with TemporaryDirectory() as temp:
            output = Path(temp)
            manifest = write_record(output / "training.json", {"rows": training})
            write_record(output / "requests.json", {"training_sha256": manifest["sha256"], "cases": [request]})
            replay(output)
            result = json.loads((output / "predictions.json").read_text(encoding="utf-8"))["rows"][0]
        self.assertEqual(result["local_type"]["median"], 30)
        self.assertEqual(result["transfer_type"]["median"], 2)
        self.assertEqual(result["masked_nearest"]["median"], 2)
        self.assertEqual(result["masked_nearest"]["references"], ["httpx-0", "httpx-1", "httpx-2"])
