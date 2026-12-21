import unittest
from importlib.util import find_spec
from pathlib import Path

from git_advisor.direction import Change, action_tag, estimate, footprint, parse_plan
from git_advisor.graph import Graph
from git_advisor.native_graph import NativeGraph


class DirectionTests(unittest.TestCase):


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
