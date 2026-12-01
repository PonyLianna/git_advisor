import unittest

from fixtures.benchmark_llm_pairs import added_architecture_findings, forecast_stratum
from fixtures.verify_prospective_residual import transfer_comparison
from git_advisor.graph import Graph


def plan(name, declared, residual):
    forecast = {"status": "insufficient_analogues"} if residual is None else {
        "status": "available", "residual_median": residual,
    }
    return {"id": name, "projected": {"declared_count": declared}, "forecasts": {"transferred_type": forecast}}


class TransferComparisonTests(unittest.TestCase):
    def test_abstains_when_a_plan_lacks_support(self):
        result = transfer_comparison([plan("known", 2, 4), plan("unknown", 3, None)])
        self.assertEqual(result["status"], "insufficient_analogues")
        self.assertEqual(result["unsupported"], ["unknown"])
        self.assertIsNone(result["choice"])

    def test_abstains_when_total_estimates_tie(self):
        result = transfer_comparison([plan("first", 2, 4), plan("second", 3, 3)])
        self.assertEqual(result, {"status": "tied", "choice": None, "margin": 0})

    def test_chooses_unique_minimum_total_even_if_declared_count_is_larger(self):
        result = transfer_comparison([plan("fewer_declared", 2, 4), plan("lower_total", 3, 1)])
        self.assertEqual(result, {"status": "decisive", "choice": "lower_total", "margin": 2})


class PairedBenchmarkTests(unittest.TestCase):
    def test_opposite_strict_rankings_use_total_edit_counts(self):
        left = {"declared_facts": 1, "residual_estimates": {"history": 6, "jepa": 1.2}}
        right = {"declared_facts": 2, "residual_estimates": {"history": 4, "jepa": 1.3}}
        result = forecast_stratum([left, right])
        self.assertEqual(result, {"status": "strict_disagreement", "predicted_a_minus_b": {"history": 1, "jepa": -1.1}})
        self.assertEqual(forecast_stratum([left, left])["status"], "tie_or_unavailable")
        left["residual_estimates"]["history"] = None
        self.assertEqual(forecast_stratum([left, right])["status"], "tie_or_unavailable")

    def test_observed_architecture_checks_additions_and_retained_return_paths(self):
        before = Graph()
        before.add_node("a", "function", "a", "a.py", 1)
        before.add_node("b", "function", "b", "b.py", 2)
        before.add_edge("a", "CALLS", "b", "a.py", 5, "fixture")
        after = Graph.from_record(before.as_record())
        after.add_edge("b", "CALLS", "a", "b.py", 6, "fixture")
        after.add_edge("b", "IMPORTS", "a", "b.py", 1, "fixture")
        self.assertEqual(added_architecture_findings(before, after),
                         {"new_cross_file_imports": [["b.py", "a.py"]], "new_calls_in_cycles": [["b.py::b", "a.py::a"]]})
        after.edges.pop(("a", "CALLS", "b"))
        self.assertEqual(added_architecture_findings(before, after)["new_calls_in_cycles"], [])
