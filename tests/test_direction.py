import unittest
from importlib.util import find_spec
from pathlib import Path

from git_advisor.direction import Change, action_tag, estimate, footprint, parse_plan
from git_advisor.graph import Graph
from git_advisor.native_graph import NativeGraph


class DirectionTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "requires the optional local experiment runtime")
    def test_containment_deductions_leave_unknown_relationships_and_global_residual_intact(self):
        from fixtures.collateral_edges import Endpoint, Operation, assess, containment_rules

        before = Graph()
        before.add_node("dir", "module", "src", "src", 1)
        before.add_node("caller-file", "file", "caller.c", "src/caller.c", 1)
        before.add_node("caller", "function", "caller", "src/caller.c", 2)
        before.add_node("outside", "function", "outside", "other/a.c", 1)
        before.add_node("dependent", "function", "dependent", "other/b.c", 1)
        before.add_edge("outside", "CALLS", "dependent", "other/a.c", 2, "fixture")
        file = Endpoint("src/helper.h", "file", "helper.h")
        function = Endpoint("src/helper.h", "function", "helper")
        rules = containment_rules(before, (file,), ((file, function),))
        self.assertEqual(len(rules), 2)
        self.assertTrue(all(op.relation == "CONTAINS" for op in rules))

        after = Graph(dict(before.nodes))
        after.add_node("helper-file", "file", "helper.h", "src/helper.h", 1)
        after.add_node("helper", "function", "helper", "src/helper.h", 2)
        after.add_edge("dir", "CONTAINS", "helper-file", "src/helper.h", 1, "fixture")
        after.add_edge("helper-file", "CONTAINS", "helper", "src/helper.h", 2, "fixture")
        after.add_edge("caller", "CALLS", "helper", "src/caller.c", 3, "fixture")
        after.add_edge("caller-file", "IMPORTS", "helper-file", "src/caller.c", 1, "fixture")
        call = Operation.fact("add", after, ("caller", "CALLS", "helper"))
        result = assess(before, after, frozenset({"src/caller.c", "src/helper.h"}), (call, *rules), noncontainment=True)
        self.assertEqual(set(result.fulfilled), {call, *rules})
        self.assertEqual(result.label.edits, {"add file IMPORTS file": 1})
        self.assertEqual(result.residual_types, {"add file IMPORTS file": 1, "remove function CALLS function": 1})
        self.assertEqual(result.residual_paths, {"src/caller.c", "src/helper.h", "other/a.c", "other/b.c"})

    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "requires the optional local experiment runtime")
    def test_declared_edges_remove_only_exact_realized_relationship_edits(self):
        from fixtures.collateral_edges import Endpoint, Operation, assess

        before = Graph()
        for name in ("main", "old", "declared", "surprise"):
            before.add_node(name, "file", name + ".py", name + ".py", 1)
        before.add_edge("main", "IMPORTS", "old", "main.py", 1, "test")
        after = Graph(dict(before.nodes))
        after.add_edge("main", "IMPORTS", "declared", "main.py", 1, "test")
        after.add_edge("main", "IMPORTS", "surprise", "main.py", 2, "test")
        requested = (Operation.fact("remove", before, ("main", "IMPORTS", "old")),
                     Operation.fact("add", after, ("main", "IMPORTS", "declared")))
        measured = assess(before, after, frozenset({"main.py"}), requested)
        self.assertEqual(measured.fulfilled, requested)
        self.assertEqual(measured.global_edits, 3)
        self.assertEqual(measured.label.edits, {"add file IMPORTS file": 1})
        self.assertEqual(measured.label.state["edge file IMPORTS file"], 2)

        after.add_node("overload", "file", "declared.py", "declared.py", 2)
        endpoint = Endpoint.node(after.nodes["overload"])
        self.assertEqual(endpoint, requested[1].target)
        ambiguous = assess(before, after, frozenset({"main.py"}), requested)
        self.assertEqual(ambiguous.ambiguous, (requested[1],))
        self.assertEqual(ambiguous.label.edits, {"add file IMPORTS file": 2})

    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "requires the optional local experiment runtime")
    def test_local_plan_scope_uses_parent_graph_and_preserves_same_type_rewires(self):
        from fixtures.local_jepa import observed, request

        before = Graph()
        before.add_node("source", "function", "run", "service.py", 1)
        before.add_node("old", "function", "old", "connector.py", 1)
        before.add_edge("source", "CALLS", "old", "service.py", 2, "test")
        local = request(before, "Switch to the new connector", ("service.py",))
        self.assertEqual(local.paths, {"service.py", "connector.py"})

        after = Graph(dict(before.nodes))
        after.add_node("new", "function", "new", "future_connector.py", 1)
        after.add_edge("source", "CALLS", "new", "service.py", 2, "test")
        after.add_node("outside", "function", "outside", "other.py", 1)
        after.add_edge("outside", "CALLS", "new", "other.py", 2, "test")
        label = observed(before, after, local.paths)
        self.assertEqual(label.global_edges, 3)
        self.assertEqual(label.edits, {"remove function CALLS function": 1, "add function CALLS function": 1})

    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "requires the optional temporal experiment runtime")
    def test_zero_ema_residual_is_persistence_even_when_encoder_states_differ(self):
        import numpy as np
        import torch

        from fixtures.temporal_models import FittedJEPA, HORIZONS, LATENT, LOOKBACK, TemporalJEPA

        network = TemporalJEPA(2, 0)
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.zero_()
            network.target[-1].bias.fill_(1.)
        model = FittedJEPA(network, np.ones((LATENT, 2)), "ordered", 11, 1., None, residual_target=True)
        context = np.zeros((2, LOOKBACK + 1, 2))
        actions = np.empty((2, 0))
        forecast, latent, parent = model.forecast(context, actions)
        np.testing.assert_array_equal(forecast, np.zeros((2, len(HORIZONS), 2)))
        np.testing.assert_array_equal(latent, np.broadcast_to(parent, latent.shape))

        base = torch.ones((2, 2))
        future = base[:, None, :].expand(-1, len(HORIZONS), -1)
        displacement = network.target_displacement(base, future)
        torch.testing.assert_close(displacement, torch.zeros_like(displacement), rtol=0, atol=0)

    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "requires the optional temporal experiment runtime")
    def test_temporal_controls_keep_the_parent_and_respect_the_cross_repository_cutoff(self):
        import numpy as np

        from fixtures.replay_temporal import Commit, Timeline, available_prefix, fresh_training
        from fixtures.temporal_models import HORIZONS, effective_rank, ridge_inputs

        states = np.array([[[0.], [2.], [7.], [8.], [12.]]])
        action = np.empty((1, 0))
        order = np.array([[3, 0, 2, 1]])
        ordered, shuffled, parent = (ridge_inputs(states, action, mode, order)[0]
                                     for mode in ("ordered", "shuffled", "parent"))
        np.testing.assert_array_equal(ordered[:2], shuffled[:2])
        np.testing.assert_array_equal(ordered[:2], parent[:2])
        np.testing.assert_array_equal(ordered[2:][order[0]], shuffled[2:])
        np.testing.assert_array_equal(parent[2:], np.zeros(4))

        commits = [Commit(str(i), i, True) for i in range(34)]
        commits[29] = Commit("29", 2, True)
        timeline = Timeline(Path("unused.sqlite"), commits, 33, [])
        cutoff = available_prefix(timeline, 27)
        self.assertEqual(cutoff, 27)
        self.assertTrue(fresh_training(timeline, cutoff))
        self.assertEqual(max(fresh_training(timeline, cutoff)) + max(HORIZONS), cutoff)
        self.assertEqual(effective_rank(np.zeros((5, 16))), 0.)
        self.assertAlmostEqual(effective_rank(1.e-25 * np.eye(5, dtype=np.float32)), 4.)

    @unittest.skipUnless(find_spec("numpy"), "requires the optional predictor dependency")
    def test_hurdle_interval_window_does_not_refit_the_gate_or_point_forecast(self):
        import numpy as np

        from git_advisor.impact_hurdle import fit_hurdle

        subjects = ["docs wording" if i % 2 else "add service adapter" for i in range(50)]
        counts = np.zeros((50, 2, 2))
        counts[::2, 0, 1] = 2
        forecast = fit_hurdle(subjects, counts).predict("add service adapter")
        changed = counts.copy()
        changed[-10:, 0, 1] = 100
        stressed = fit_hurdle(subjects, changed).predict("add service adapter")
        self.assertEqual(forecast["gate_calibration_cases"], 10)
        self.assertEqual(forecast["interval_calibration_cases"], 10)
        for key in ("movement_probability", "group_shares_if_moving", "size_point_estimate", "raw_size_interval"):
            self.assertEqual(forecast[key], stressed[key])
        self.assertEqual(stressed["size_interval"][1], 100)

    def test_exact_structure_distinguishes_a_same_type_rewire(self):
        from git_advisor.graph import embed
        from git_advisor.structure_embedding import coordinates, displacement, movement, orientation

        before = Graph()
        for name in ("source", "alpha", "beta"):
            before.add_node(name, "function", name, "module.py", 1)
        before.add_edge("source", "CALLS", "alpha", "module.py", 2, "test")
        after = Graph(dict(before.nodes))
        after.add_edge("source", "CALLS", "beta", "module.py", 2, "test")
        self.assertEqual(embed(before), embed(after))
        left, right = coordinates(before), coordinates(after)
        delta = displacement(left, right)
        self.assertEqual(len(delta), 2)
        self.assertEqual(movement(delta)["added"]["edge"], 1)
        self.assertAlmostEqual(orientation(displacement(right, left), delta)["angle_degrees"], 180, places=5)
        self.assertIsNone(orientation({}, delta)["angle_degrees"])

    def test_structural_benchmark_distinguishes_equal_motif_directions(self):
        from git_advisor.graph import DIMENSIONS
        from git_advisor.structure_benchmark import Step, coverage, find_origins

        left = ("node", "function", "module:alpha")
        right = ("node", "function", "module:beta")
        padding = [0] * (DIMENSIONS - 1)
        files = {"module.py"}
        steps = [
            Step({"sha": "a", "subject": "Add alpha"}, [1] + padding, {left: 1}, files),
            Step({"sha": "b", "subject": "Add beta"}, [1] + padding, {right: 1}, files),
            Step({"sha": "c", "subject": "Remove alpha"}, [-1] + padding, {left: -1}, files),
            Step({"sha": "d", "subject": "Rewire"}, [0] + padding, {left: 1, right: -1}, files),
        ]

        measured = coverage(steps)
        self.assertEqual(measured["exact_only"], 1)
        self.assertEqual(measured["direction_collision_population"], 3)
        self.assertEqual(measured["motif_moves_with_repeated_direction"], 2)
        self.assertEqual(measured["exact_moves_with_repeated_direction"], 0)
        ranks = find_origins(steps, 0, 0, 2, lookback=2, width=1)
        self.assertEqual(ranks["exact"]["status"], "unique_first")
        self.assertEqual(ranks["exact"]["leading_ranges"], [["a", "a"]])
        self.assertEqual(ranks["motifs"]["status"], "tied_first")
        self.assertEqual(ranks["paths"]["status"], "tied_first")
        self.assertEqual(find_origins(steps, 0, 0, 2, lookback=1, width=1)["exact"]["status"], "outside_search")

    @unittest.skipUnless(find_spec("numpy"), "requires the optional embedding dependency")
    def test_replay_freezes_reference_and_reports_a_complete_return(self):
        import numpy as np

        from git_advisor.anomaly import compare_followup, departure, references

        values = np.array([[0., 0.], [1., 0.], [2., 0.], [3., 0.], [3., 5.], [4., 1.], [3., 0.]])
        reference, support = references(np.diff(values, axis=0))[3]
        self.assertEqual(support, 3)
        offsets = values - values[3]
        initial = offsets[4]
        self.assertEqual(departure(initial, reference)["heading_degrees"], 90.)
        partial = compare_followup(values, offsets, reference, initial, 5)
        self.assertLess(partial["after"]["heading_degrees"], partial["before"]["heading_degrees"])
        restored = compare_followup(values, offsets, reference, initial, 6)
        self.assertEqual(restored["after"]["distance"], 0.)
        self.assertIsNone(restored["after"]["heading_degrees"])

    def test_direction_keeps_sign_and_uses_action_and_scope(self):
        addition = footprint([{"status": "A", "path": "engine/driver.c"}], "engine", [])
        removal = footprint([{"status": "D", "path": "engine/driver.c"}], "engine", [])
        events = [Change(n, str(n), "Add driver", "feat", "commit_tag", addition) for n in range(1, 4)]
        events.append(Change(4, "4", "Remove driver", "refactor", "commit_tag", removal))
        self.assertEqual(estimate(removal, events, 4, "feat")["score"], -1)
        self.assertIsNone(estimate(addition, events, 4, "refactor")["score"])
        self.assertEqual(action_tag({"action": "leds", "subject": "leds: Add a driver"}), ("feat", "subject_verb"))
        self.assertEqual(footprint([{"status": "A", "path": "docs/guide.md"}], "engine", []), {})
        with self.assertRaises(ValueError):
            parse_plan({"action": "feat", "changes": [{"status": "A", "path": "../other.txt"}]})

    def test_native_graph_uses_include_and_direct_call_evidence(self):
        adapter = NativeGraph()
        if not adapter.parsers:
            self.skipTest("requires the optional native syntax adapters")
        sources = {
            "include/driver.h": b"static inline int sample(void) { return 1; }",
            "src/driver.c": b"#include <driver.h>\nint activate(void) { return sample(); }",
            "src/panel.cpp": b"class Panel { void refresh() { activate(); } void activate() {} };",
        }
        graph = Graph()
        for path in sources:
            graph.add_node(path, "file", path, path, 1)
        adapter.link(graph, {path: path for path in sources}, {
            path: adapter.inspect(path, path, data) for path, data in sources.items()
        })
        links = {(graph.nodes[edge.source].name, edge.relation, graph.nodes[edge.target].name)
                 for edge in graph.edges.values()}
        self.assertIn(("src/driver.c", "IMPORTS", "include/driver.h"), links)
        self.assertIn(("activate", "CALLS", "sample"), links)
        self.assertIn(("Panel::refresh", "CALLS", "Panel::activate"), links)

    def test_native_function_identity_ignores_concrete_trailing_return_style(self):
        from git_advisor.native_graph import extract

        adapter = NativeGraph()
        if not adapter.parsers:
            self.skipTest("requires the optional native syntax adapters")
        parser = adapter.parsers["cpp"]
        prefix = b"int read(int x) { return x; }\nint read(double x) { return 1; }"
        suffix = b"auto read(int x) -> int { return x; }\nint read(double x) { return 1; }"
        left, right = (parser.parse(source).root_node for source in (prefix, suffix))
        self.assertNotEqual(extract(left, normalize_returns=False).functions, extract(right, normalize_returns=False).functions)
        self.assertEqual(extract(left).functions, extract(right).functions)
        self.assertEqual(len({row[1] for row in extract(right).functions}), 2)
        templates = parser.parse(b"template<class T> auto read(T x) -> decltype(x.valid()) { return x.valid(); }").root_node
        self.assertTrue(extract(templates).functions)
        self.assertEqual(extract(templates).functions, extract(templates, normalize_returns=False).functions)
