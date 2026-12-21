from contextlib import closing
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from fixtures.pilot_repo import build
from git_advisor.git import Repository
from git_advisor.graph import DIMENSIONS, embedding_delta, graph_delta
from git_advisor.index import Index, write_index
from git_advisor.jepa_data import Attachment, learning_module, plans_by_revision, transitions
from git_advisor.placement import Proposal, evaluate
from git_advisor.source import cache_documents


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

    @unittest.skipUnless(find_spec("numpy"), "requires the optional predictor dependency")
    def test_prospective_forecast_uses_the_tip_and_scores_the_frozen_record(self):
        from git_advisor import prospective

        base_sha = self.revisions["main"]
        successor_sha = self.revisions["merge"]
        successor = self.index.find(successor_sha)
        committed = datetime.fromtimestamp(json.loads(successor["commit_record"])["timestamp"], timezone.utc)
        captured = committed - timedelta(seconds=1)
        request = {"case_id": "route-status", "base_sha": base_sha, "kind": "plan", "source": "fixture://plan-v1",
                   "available_at": captured.isoformat(), "intent": "Expose customer sync status.",
                   "planned_paths": ["tools/status.py", "backend/app/routes.py"]}
        with self.assertRaisesRegex(ValueError, "current indexed tip"):
            prospective.forecast(self.index, request, ".", 3, 2)

        with closing(sqlite3.connect(":memory:")) as early, TemporaryDirectory() as temp:
            self.connection.backup(early)
            early.execute("DELETE FROM git_advisor_snapshots WHERE position >= ?", (successor["position"],))
            with patch.object(prospective, "datetime", wraps=datetime) as clock:
                clock.now.return_value = captured
                forecast = prospective.forecast(Index(early), request, ".", 3, 2)
            path = Path(temp) / "forecast.json"
            saved = prospective.write_record(path, forecast)
            with self.assertRaises(FileExistsError):
                prospective.write_record(path, forecast)
            self.assertNotIn(successor_sha, path.read_text(encoding="utf-8"))

            manifest = Path(temp) / "outcomes.json"
            outcome = {"forecast": path.name, "forecast_sha256": saved["sha256"], "revision": successor_sha}
            manifest.write_text(json.dumps([outcome]), encoding="utf-8")
            with patch.object(prospective, "datetime", wraps=datetime) as clock:
                clock.now.return_value = captured
                with self.assertRaisesRegex(ValueError, "at or before scoring"):
                    prospective.score(self.index, manifest)
            with patch.object(prospective, "datetime", wraps=datetime) as clock:
                clock.now.return_value = committed + timedelta(seconds=1)
                report = prospective.score(self.index, manifest)
            self.assertEqual((report["case_count"], report["movers"]), (1, 1))
            self.assertEqual(report["outside_path_detection"]["flagged"], 1)
            self.assertEqual(report["metrics"]["hurdle"]["interval_covered"]["cases"], 1)
            self.assertEqual(report["metrics"]["stationary"]["movement_brier"], {"mean": 1., "cases": 1})
            self.assertIsNone(report["metrics"]["stationary"]["group_share_error"]["mean"])

            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prospective.score(self.index, manifest)

    @unittest.skipUnless(find_spec("numpy"), "requires the optional predictor dependency")
    def test_forecast_only_viewer_does_not_expose_repository_changes(self):
        from git_advisor.prospective import record_bytes
        from git_advisor.viewer import Viewer

        before = self.database.read_bytes()
        with Viewer(self.database, 0, forecast_only=True) as viewer:
            thread = Thread(target=viewer.serve_forever, daemon=True)
            thread.start()

            def call(path, body=None):
                request = Request(viewer.url + path)
                if body is not None:
                    request.data = json.dumps(body).encode()
                    request.add_header("Content-Type", "application/json")
                    request.add_header("Origin", viewer.url)
                with urlopen(request, timeout=5) as response:
                    return response.read()

            try:
                context = json.loads(call("/api/forecast/context"))
                self.assertEqual(context["base_sha"], self.revisions["merge"])
                request = {"case_id": "status", "base_sha": context["base_sha"], "kind": "plan",
                           "source": "fixture://status", "available_at": "2025-01-01T00:00:00Z",
                           "intent": "Add a customer status check", "planned_paths": ["backend/app/routes.py"]}
                data = call("/api/forecast", {"request": request, "clusters": 2})
                forecast = json.loads(data)
                self.assertEqual(data, record_bytes(forecast))
                self.assertEqual(forecast["request"], request)
                self.assertNotIn("observed", forecast)
                request["base_sha"] = self.revisions["main"]
                for route, body, status in (("/api/forecast", {"request": request}, 400),
                                            ("/api/graph", None, 404), ("/api/train-jepa", {}, 404),
                                            ("/api/connect", {}, 404), ("/api/reuse", {}, 404),
                                            ("/api/planning/compare", {}, 404), ("/api/planning/decision", {}, 404)):
                    with self.assertRaises(HTTPError) as rejected:
                        call(route, body)
                    self.assertEqual(rejected.exception.code, status)
                    rejected.exception.close()
            finally:
                viewer.shutdown()
                thread.join()
        self.assertEqual(self.database.read_bytes(), before)

    @unittest.skipUnless(find_spec("numpy"), "requires the optional predictor dependency")
    def test_planning_compares_on_one_base_and_keeps_the_pre_edit_choice(self):
        from git_advisor.viewer import Viewer

        database = self.database
        before = database.read_bytes()
        base_sha = self.revisions["main"]
        checks = ["Confirm the existing sync response."]
        repository = "backend/app/repository.py"
        request = {"base_sha": base_sha, "scope": "backend/app",
                   "task": {"id": "sync-review", "intent": "Keep customer sync behavior.", "acceptance_checks": checks},
                   "alternatives": [
                       {"id": "reuse", "intent": "Save the customer with the existing repository helper.",
                        "anchor": repository, "planned_paths": [repository], "focus": "dependent",
                        "reuse": {"intent": "Save customer", "positional": 1},
                        "declarations": [{"change": "add", "node": {"path": repository, "kind": "function", "name": "new_save_helper"}}]},
                       {"id": "adapter", "intent": "Introduce an adapter for the sync endpoint.",
                        "anchor": "backend/app/routes.py", "planned_paths": ["backend/app/adapter.py"], "focus": "dependency"}]}
        with Viewer(database, 0) as viewer:
            thread = Thread(target=viewer.serve_forever, daemon=True)
            thread.start()

            def call(path, value=None):
                data = None if value is None else json.dumps(value).encode()
                headers = {"Content-Type": "application/json", "Origin": viewer.url}
                with urlopen(Request(viewer.url + path, data=data, headers=headers), timeout=10) as response:
                    return json.load(response)

            try:
                comparison = call("/api/planning/compare", request)
                packet = comparison["packet"]
                self.assertNotIn(self.revisions["merge"], json.dumps(packet))
                common = packet["forecast"]["common"]
                self.assertEqual(common["base_graph_sha256"], packet["repository"]["base_graph_sha256"])
                self.assertEqual(common["training_transitions"], self.index.find(base_sha)["position"])
                reuse, adapter = packet["alternatives"]
                self.assertEqual(reuse["reuse"]["evidence"]["candidates"][0]["name"], "save_customer")
                self.assertEqual(reuse["impact"]["modules"][0]["evidence"][0]["direction"], "dependent")
                self.assertEqual(reuse["declared_structure"]["declared_count"], 2)
                self.assertEqual(reuse["forecast"]["residual_forecast"]["file_budget"], 1)
                self.assertEqual(adapter["declared_paths"][0]["status"], "absent_at_base")
                self.assertEqual(adapter["forecast"]["request"]["base_sha"], base_sha)
                decision = {"packet_id": comparison["packet_id"], "choice": "reuse",
                            "rationale": "The helper accepts the existing argument.", "next_checks": checks}
                path = "/api/planning/decision"
                saved = call(path, decision)
                self.assertEqual(call(path, decision), saved)
                for invalid in ("unknown", "adapter"):
                    with self.assertRaises(HTTPError) as error:
                        call(path, decision | {"choice": invalid})
                    self.assertEqual(error.exception.code, 400)
                    error.exception.close()
                self.assertEqual(call("/api/planning/packet?id=" + comparison["packet_id"])["decision"], saved)
                early = call("/api/planning/compare", request | {"base_sha": self.revisions["initial"]})["packet"]
                self.assertEqual(early["forecast"]["status"], "unavailable")
                self.assertEqual(early["alternatives"][0]["reuse"]["status"], "available")
                self.assertEqual(early["alternatives"][0]["declared_structure"]["declared_count"], 2)
            finally:
                viewer.shutdown()
                thread.join()
        self.assertEqual(database.read_bytes(), before)

    @unittest.skipUnless(find_spec("numpy"), "requires the optional predictor dependency")
    def test_paired_comparison_keeps_failed_choices_and_requires_the_registered_suite(self):
        from git_advisor import paired, prospective

        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        suite = "a" * 64
        identity = {"first_revision": "root", "extractor": "fixture", "paths": []}
        with TemporaryDirectory() as temp:
            root = Path(temp)

            def save(filename, record):
                path = root / filename
                written = prospective.write_record(path, record)
                return {"file": filename, "sha256": written["sha256"]}

            forecasts = []
            for candidate, estimate in (("a", 7), ("b", 2)):
                forecasts.append(save(candidate + "-forecast.json", {
                    "schema": prospective.FORECAST_SCHEMA, "captured_at": start.isoformat(), "index": identity,
                    "scope": ".", "depth": 3, "base_graph_sha256": "graph", "assignment": {},
                    "request": {"base_sha": "base", "case_id": candidate, "intent": "Add adapter", "planned_paths": ["api.py"]},
                    "predictions": {method: {"size_point_estimate": estimate}
                                    for method in ("text_retrieval", "structural_ridge", "hurdle")},
                }))
            save("register.json", {"task_id": "adapter", "validation_suite_sha256": suite, "forecasts": forecasts})
            with patch.object(paired, "datetime", wraps=datetime) as clock:
                clock.now.return_value = start + timedelta(seconds=1)
                decision = save("decision.json", paired.decide(root / "register.json"))

            outcomes = []
            committed = (start + timedelta(seconds=2)).isoformat()
            for candidate, forecast, passed in zip(("a", "b"), forecasts, (True, False), strict=True):
                revision = "commit-" + candidate
                report = save(candidate + "-score.json", {"schema": prospective.REPORT_SCHEMA, "index": identity, "cases": [{
                    "case_id": candidate, "scope": ".", "base_sha": "base", "revision": revision,
                    "captured_at": start.isoformat(), "outcome_committed_at": committed,
                    "forecast_sha256": forecast["sha256"], "changed_facts": 3 if passed else 0,
                }]})
                outcomes.append({"report": report, "validation": {"revision": revision, "suite_sha256": suite,
                                 "passed": passed, "elapsed_seconds": .1, "completed_at": committed}})
            save("pair.json", {"decision": decision, "outcomes": outcomes})
            comparison = paired.compare(root / "pair.json")
            self.assertEqual(comparison["policies"]["paths_only"]["regret_facts"], 0)
            self.assertFalse(comparison["policies"]["structural_ridge"]["passed"])
            self.assertIsNone(comparison["policies"]["structural_ridge"]["regret_facts"])
            outcomes[0]["validation"]["suite_sha256"] = "b" * 64
            save("wrong-suite.json", {"decision": decision, "outcomes": outcomes})
            with self.assertRaisesRegex(ValueError, "registered suite"):
                paired.compare(root / "wrong-suite.json")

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

    def test_placement_ranks_connector_precedent_and_applies_rule(self):
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "placement-proposal.json"
        proposal = Proposal.parse(json.loads(fixture.read_text(encoding="utf-8")))
        report = evaluate(self.index, None, proposal)
        service, browser = report["candidates"]
        self.assertFalse(service["blocked"])
        self.assertEqual(service["anchor"]["path"], "backend/app/services/sync.py")
        self.assertEqual(service["precedents"][0]["sha"], self.revisions["connector"])
        self.assertTrue(any(change["target"] and change["target"]["name"] == "fetch_customer"
                            for change in service["precedents"][0]["changes"]))
        self.assertTrue(browser["blocked"])
        self.assertEqual(browser["concerns"][0]["code"], "prohibited_dependency")
        self.assertEqual(browser["matching_commits"], 0)
        self.assertIsNone(browser["score"])

    def test_placement_limits_precedents_to_earlier_commits_and_flags_missing_contract(self):
        proposal = Proposal.parse({
            "intent": "Add CRM customer sync", "component_type": "CRM connector",
            "candidates": ["backend/app/services/sync.py::sync_customer", "frontend/src/screen.tsx::CustomerScreen"],
            "contracts": ["POST /api/v1/customers/import"],
        })
        report = evaluate(self.index, self.revisions["move"], proposal)
        self.assertEqual(report["history_transitions"], 1)
        self.assertEqual([finding["code"] for finding in report["concerns"]], ["missing_contract"])
        self.assertEqual(report["candidates"][0]["evidence"], "limited")
        self.assertEqual([match["sha"] for match in report["candidates"][0]["precedents"]],
                         [self.revisions["connector"]])
        self.assertFalse(report["candidates"][1]["blocked"])

    @unittest.skipUnless(find_spec("numpy"), "requires the optional predictor dependency")
    def test_predictor_round_trip_and_subject_only_scope_controls(self):
        model_module = learning_module()
        model = model_module.train(self.index, None, ".", [])
        stats = model.metadata["evaluation"]
        self.assertEqual((stats["training_samples"], stats["holdout_samples"]), (6, 2))
        self.assertEqual(stats["holdout_from"], self.revisions["main"])
        self.assertEqual(stats["training_provenance"], {"commit_subject": 6})
        self.assertEqual(set(stats["controls"]), {"conditioned", "no_change", "state_only", "tag_only",
                                                   "shuffled_actions", "retrieval"})
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "fixture.jepa.npz"
            model_module.save(model, destination)
            loaded = model_module.load(destination)
        proposal = Proposal.parse({
            "intent": "Add CRM customer sync", "component_type": "CRM connector",
            "candidates": ["backend/app/services/sync.py::sync_customer", "frontend/src/screen.tsx::CustomerScreen"],
            "dependencies": [{"target": "backend/app/repository.py::save_customer", "relation": "CALLS"}],
        })
        forecast = model_module.forecast(self.index, None, proposal, loaded)
        self.assertTrue(forecast["advisory"])
        left, right = forecast["candidates"]
        self.assertEqual(len(left["predicted_after"]), DIMENSIONS)
        self.assertEqual(left["delta"], right["delta"])
        for item in (left, right):
            self.assertTrue(item["declared_links"])
            declared = {(link["direction"], link["relation"], link["target"]) for link in item["declared_links"]}
            inferred = {(link["direction"], link["relation"], link["target"]) for link in item["attachments"]}
            self.assertFalse(declared & inferred)
        with self.assertRaisesRegex(ValueError, "earlier than"):
            model_module.forecast(self.index, self.revisions["move"], proposal, loaded)

    @unittest.skipUnless(find_spec("numpy"), "requires the optional predictor dependency")
    def test_historical_plan_resolves_before_and_labeled_ranking_is_held_out(self):
        action = {"revision": self.revisions["connector"], "intent": "Fetch customers from the CRM source",
                  "component_type": "CRM connector", "anchor": "backend/app/service.py::sync_customer"}
        data = transitions(self.index, None, ".", plans_by_revision(self.index, [action]))
        first = data[0]
        self.assertEqual(first.parent, self.revisions["initial"])
        self.assertEqual(first.action.provenance, "supplied_plan")
        self.assertNotIn(Attachment("incoming", "CALLS", first.action.anchor.id), first.attachments)
        invalid = action | {"anchor": "fetch_customer"}
        with self.assertRaisesRegex(ValueError, "before-state node"):
            transitions(self.index, None, ".", plans_by_revision(self.index, [invalid]))

        model_module = learning_module()
        model = model_module.train(self.index, None, ".", [action])
        group = {"revision": self.revisions["main"], "acceptable": ["backend/app/routes.py"], "proposal": {
            "intent": "Add a customer sync status endpoint", "component_type": "status route", "kind": "endpoint",
            "candidates": ["backend/app/routes.py", "frontend/src/screen.tsx"],
        }}
        result = model_module.evaluate_plans(self.index, [group], model)
        self.assertEqual(result["labeled_groups"], 1)
        self.assertEqual(set(result["top_1_acceptable"]), {"historical_placement", "forecast_alignment"})
        with self.assertRaisesRegex(ValueError, "holdout period"):
            model_module.evaluate_plans(self.index, [group | {"revision": self.revisions["connector"]}], model)

        pinned = group | {"observed": self.revisions["merge"]}
        observed = model_module.benchmark_plans(self.index, [pinned], [], ".", 1.0)
        self.assertEqual(observed["trained_through"], self.revisions["main"])
        self.assertEqual(observed["plan_ranking"]["identical_candidate_forecasts"], 1)
        self.assertEqual(observed["plan_ranking"]["cases"][0]["observed"], self.revisions["merge"])
        self.assertIn("architecture_direction", observed["plan_ranking"]["methods"])
        with self.assertRaisesRegex(ValueError, "indexed first-parent successor"):
            model_module.benchmark_plans(self.index, [pinned | {"observed": self.revisions["main"]}], [], ".", 1.0)
        with self.assertRaisesRegex(ValueError, "at or before the first evaluation base"):
            model_module.benchmark_plans(self.index, [pinned], [action | {"revision": self.revisions["merge"]}], ".", 1.0)

    @unittest.skipUnless(find_spec("numpy"), "requires the optional predictor dependency")
    def test_pca_replays_only_heldout_steps_in_the_observed_basis(self):
        import numpy as np

        from git_advisor.embedding_space import describe, snapshots

        model = learning_module().train(self.index, None, ".", [])
        result = describe(self.index, ".", model)
        observed = {point["sha"]: point for point in result["points"]}
        self.assertEqual(len(observed), 9)
        self.assertEqual(observed[self.revisions["format"]]["xy"], observed[self.revisions["delete"]]["xy"])
        self.assertEqual([point["sha"] for point in result["forecasts"]], [self.revisions["main"], self.revisions["merge"]])
        self.assertEqual(result["forecasts"][-1]["parent"], self.revisions["main"])
        self.assertTrue(all(len(point["xy"]) == 2 for point in result["forecasts"]))
        self.assertTrue(all(point["xyz"][:2] == point["xy"] for point in result["points"] + result["forecasts"]))
        self.assertEqual(len(result["trajectory"]["axes"]), 3)
        self.assertIsNone(result["points"][0]["rolling_variance"])
        self.assertIsNone(result["points"][0]["parent"])
        self.assertEqual(observed[self.revisions["format"]]["delta_norm"], 0)
        self.assertEqual(observed[self.revisions["format"]]["projected_delta_norm"], 0)
        _, vectors = snapshots(self.index, ".")
        for previous, current in zip(result["points"], result["points"][1:]):
            self.assertEqual(current["parent"], previous["sha"])
            self.assertLessEqual(current["projected_delta_norm"], current["delta_norm"] + 1e-10)
        window = result["trajectory"]["variance_window"]
        self.assertAlmostEqual(result["points"][-1]["rolling_variance"], np.var(vectors[-window:], axis=0).sum())
        self.assertGreater(sum(result["explained_variance"]), 0)
        with self.assertRaisesRegex(ValueError, "did not match"):
            describe(self.index, "absent/path")

    @unittest.skipUnless(find_spec("numpy"), "requires the optional predictor dependency")
    def test_proposed_forecast_exports_a_base_only_projection_and_separate_actual(self):
        import numpy as np

        from git_advisor.embedding_space import predict_space, snapshots
        from git_advisor.jepa_data import Action

        model = learning_module().train(self.index, None, ".", [])
        base = self.revisions["main"]
        result = predict_space(self.index, base, model, Action("feat", "Add a CRM connector"))
        prediction = result["prediction"]
        actual = prediction["next_observed"]
        candidate = prediction["candidates"][0]
        _, past = snapshots(self.index, ".", base)
        np.testing.assert_allclose(result["center"], past.mean(axis=0))
        self.assertEqual(result["points"][-1]["sha"], base)
        self.assertEqual(actual["sha"], self.revisions["merge"])
        self.assertNotIn(actual["sha"], {point["sha"] for point in result["points"]})
        self.assertEqual(len(candidate["delta"]), DIMENSIONS)
        axes, center = np.asarray(result["trajectory"]["axes"]), np.asarray(result["center"])
        expected = np.asarray(prediction["base_vector"]) + candidate["delta"]
        np.testing.assert_allclose(candidate["predicted_after"], expected)
        np.testing.assert_allclose(candidate["xyz"], axes @ (expected - center))
        np.testing.assert_allclose(candidate["xyz_delta"], axes @ candidate["delta"])
        np.testing.assert_allclose(actual["xyz"], axes @ (actual["vector"] - center))
        self.assertAlmostEqual(candidate["actual_rmse"], np.sqrt(np.mean((expected - actual["vector"]) ** 2)))
        self.assertIsNone(predict_space(self.index, actual["sha"], model, Action("feat", "New change"))
                          ["prediction"]["next_observed"])

    @unittest.skipUnless(find_spec("numpy"), "requires the optional predictor dependency")
    def test_exact_forecast_keeps_future_coordinates_out_of_the_projection(self):
        import numpy as np

        from git_advisor.structure_embedding import coordinates, displacement
        from git_advisor.structure_forecast import build, run_backtest

        base = self.revisions["main"]
        result = build(self.index, base, ".", "feat", "Add a repository connector")
        forecast = result["prediction"]
        actual = forecast["next_observed"]
        base_facts = coordinates(self.index.graph(self.index.find(base)))
        after_facts = coordinates(self.index.graph(self.index.find(self.revisions["merge"])))
        actual_delta = displacement(base_facts, after_facts)
        expected = {tuple(fact["coordinate"]): fact["value"] for fact in forecast["candidates"][0]["delta"]}
        self.assertTrue(all(-1 <= value <= 1 and (key in base_facts) == (value < 0) for key, value in expected.items()))
        self.assertEqual(result["points"][-1]["sha"], base)
        self.assertEqual(actual["sha"], self.revisions["merge"])
        self.assertEqual(actual["actual_changed"], len(actual_delta))
        self.assertAlmostEqual(actual["l2"], np.linalg.norm(
            [expected.get(key, 0) - actual_delta.get(key, 0) for key in expected.keys() | actual_delta.keys()]))
        self.assertLessEqual(actual["projected_l2"], actual["l2"] + 1e-10)
        past_facts = set()
        for row in self.index.rows():
            past_facts.update(coordinates(self.index.graph(row)))
            if row["sha"] == base:
                break
        unseen = actual_delta.keys() - past_facts
        self.assertTrue(unseen)
        self.assertEqual(actual["unseen_actual"], len(unseen))
        self.assertFalse(unseen & {tuple(key) for key in result["projection_coordinates"]})
        self.assertNotIn("next_observed", result["llm_review"])
        self.assertTrue(run_backtest(self.index, ".")["trials"])

    @unittest.skipUnless(find_spec("numpy"), "requires the optional predictor dependency")
    def test_backtest_uses_disjoint_holdouts_and_pools_the_same_errors(self):
        from math import sqrt

        from git_advisor.benchmark import backtest

        report = backtest(self.index, None, ".", [])
        ordered = [row["sha"] for row in self.index.rows()]
        trials = report["trials"]
        self.assertEqual(len(trials), len({trial["sha"] for trial in trials}))
        for trial in trials:
            fold = report["folds"][trial["fold"] - 1]
            self.assertLess(ordered.index(fold["trained_through"]), ordered.index(trial["sha"]))
        rmse = sqrt(sum(trial["models"]["no_change"]["rmse"] ** 2 for trial in trials) / len(trials))
        self.assertAlmostEqual(report["pooled"]["no_change"]["delta_rmse"], rmse)

    @unittest.skipUnless(find_spec("numpy"), "requires the optional embedding dependency")
    def test_document_and_module_space_round_trip(self):
        from git_advisor.project_space import build, locate

        space = build(self.index, None)
        self.assertTrue(space["documents_cached"])
        guide = "doc:docs/customer-sync.md"
        service = "module:backend/app/services"
        links = {(edge["source"], edge["relation"], edge["target"]): edge for edge in space["links"]}
        reference = links[guide, "REFERENCES", service]
        self.assertIn({"path": "docs/customer-sync.md", "line": 3}, reference["evidence"])
        self.assertIn(("doc:README.md", "LINKS_TO", guide), links)
        self.assertTrue(all(len(entity["xyz"]) == 3 for entity in space["entities"]))
        saved = json.loads(json.dumps(space))
        matches = locate(saved, "fetch CRM contacts for customer sync")
        self.assertEqual(matches["documents"][0]["id"], guide)
        self.assertIn(service, [item["id"] for item in matches["placements"][:3]])

    @unittest.skipUnless(find_spec("numpy"), "requires the optional embedding dependency")
    def test_project_clusters_use_full_vectors_and_track_crossing_links(self):
        from git_advisor.project_clusters import cluster
        from git_advisor.project_space import build

        space = build(self.index, None)
        groups = cluster(space, 3)
        assignment = groups["assignment"]
        self.assertEqual(set(assignment), {node["id"] for node in space["entities"]})
        self.assertEqual(len(groups["groups"]), 3)
        self.assertEqual(sum(group["modules"] + group["documents"] for group in groups["groups"]), len(assignment))
        for node in space["entities"]:
            node["xyz"] = [0, 0, 0]
        self.assertEqual(cluster(space, 3), groups)
        links = [link for link in space["links"] if link["relation"] not in {"CONTAINS", "DOCUMENTS"}]
        crossing = sum(assignment[link["source"]] != assignment[link["target"]] for link in links)
        self.assertEqual(groups["links"]["all"], {"inside": len(links) - crossing, "crossing": crossing, "total": len(links)})
        with self.assertRaises(ValueError):
            cluster(space, len(assignment) + 1)

    @unittest.skipUnless(find_spec("numpy"), "requires the optional embedding dependency")
    def test_bubble_forecast_uses_a_base_map_for_signed_exact_movement(self):
        from git_advisor.bubble_forecast import BubbleMap, benchmark, forecast
        from git_advisor.jepa_data import Action
        from git_advisor.structure_embedding import coordinates, displacement

        region = BubbleMap({"scope": ".", "depth": 3},
                           {"assignment": {"module:a": 1, "module:b": 2}}, [{}, {}, {}])
        new = ("node", "new", "function", "handler", "new_group/api.py")
        edge = ("edge", "a", "CALLS", "b")
        delta = region.movement({edge: -1, new: 1}, {"a": 1, "b": 2}, {"new": 0})
        self.assertEqual(delta.tolist(), [[1., 0., 0.], [0., .5, .5]])

        base = self.revisions["main"]
        result = forecast(self.index, base, ".", 3, 3, Action("feat", "Add a status route"))
        observed = result["observed"]
        before = coordinates(self.index.graph(self.index.find(base)))
        after = coordinates(self.index.graph(self.index.find(self.revisions["merge"])))
        self.assertEqual(result["clustering"]["revision"], base)
        self.assertEqual(observed["revision"], self.revisions["merge"])
        self.assertEqual(observed["changed_facts"], len(displacement(before, after)))
        self.assertAlmostEqual(sum(group["share"] for group in result["groups"]), 1)
        self.assertNotIn(observed["revision"], json.dumps(result["llm_review"]))
        replay = benchmark(self.index, ".", 3, 3, .6)
        positions = {row["sha"]: row["position"] for row in self.index.rows()}
        self.assertTrue(replay["trials"])
        self.assertTrue(all(positions[row["parent"]] >= positions[replay["map_revision"]] for row in replay["trials"]))

    @unittest.skipUnless(find_spec("numpy"), "requires the optional embedding dependency")
    def test_group_motion_freezes_encoder_and_holdout_map(self):
        from git_advisor.group_motion import benchmark, build

        base = self.revisions["main"]
        report = build(self.index, base, ".", 3, 3, 12, include_vectors=True)
        self.assertEqual(report["map_revision"], base)
        self.assertEqual(report["frames"][-1]["revision"], base)
        self.assertNotIn(self.revisions["merge"], json.dumps(report))
        formatting = next(frame for frame in report["frames"] if frame["revision"] == self.revisions["format"])
        self.assertTrue(any(group["retained"] for group in formatting["groups"]))
        for group in formatting["groups"]:
            self.assertEqual((group["entered"], group["left"]), (0, 0))
            self.assertAlmostEqual(group["centroid_shift"] or 0, 0)
            self.assertAlmostEqual(group["shared_shift"] or 0, 0)
        replay = benchmark(self.index, ".", 3, 3, .6)
        trial = replay["trials"][-1]
        selected = benchmark(self.index, ".", 3, 3, .6, selection={trial["revision"]: trial["parent"]})
        self.assertEqual(selected["trials"], [trial])
        self.assertIn("motion", trial["methods"])
        ablated = benchmark(self.index, ".", 3, 3, .6, ablation=True)
        for original, extended in zip(replay["trials"], ablated["trials"], strict=True):
            self.assertEqual(original["revision"], extended["revision"])
            self.assertEqual(original["methods"], {key: extended["methods"][key] for key in original["methods"]})
        self.assertIn("retained_centroid", ablated["methods"])
        self.assertIn("individual_motion", ablated["methods"])
        self.assertIn("membership_turnover", ablated["methods"])
        with self.assertRaisesRegex(ValueError, "strictly after"):
            benchmark(self.index, ".", 3, 3, .6, selection={replay["map_revision"]: "outside-holdout"})

    @unittest.skipUnless(find_spec("numpy"), "requires the optional embedding dependency")
    def test_group_motion_distinguishes_turnover_from_member_drift(self):
        import numpy as np

        from git_advisor.group_motion import Member, measure

        before = {"stationary": Member(1, np.array([1., 0., 0.])),
                  "transfer": Member(1, np.array([0., 1., 0.]))}
        after = {**before, "transfer": Member(0, before["transfer"].vector)}
        groups, transfers, _ = measure(before, after, 2, {"center": np.zeros(3), "axes": np.eye(3)}, True)
        self.assertEqual(groups[1]["shared_shift"], 0)
        self.assertAlmostEqual(groups[1]["centroid_shift"], 2 ** -.5)
        self.assertEqual(groups[1]["centroid_delta"], [.5, -.5, 0.])
        self.assertEqual(transfers, [{"from": 1, "to": 0, "members": 1}])

    @unittest.skipUnless(find_spec("numpy"), "requires the optional embedding dependency")
    def test_group_size_comparison_scores_models_on_the_same_correct_commits(self):
        from git_advisor.group_motion import compare_sizes

        def case(revision, actual, base_hit, motion_hit):
            return {"revision": revision, "actual_facts": actual, "actual_shares": [.75, .25],
                    "methods": {"grouped": {"group": 0 if base_hit else 1, "hit": base_hit,
                                            "estimated_facts": 4, "shares": [.5, .5]},
                                "motion": {"group": 0 if motion_hit else 1, "hit": motion_hit,
                                           "estimated_facts": 6, "shares": [.5, .5]}}}

        report = {"schema": "group-motion-benchmark-v1", "scope": ".", "map_revision": "train", "through": "tip",
                  "methods": {"grouped": {}, "motion": {}},
                  "trials": [case("shared", 8, True, True), case("base", 4, True, False),
                             case("motion", 24, False, True), case("stationary", 0, False, False)]}
        result = compare_sizes(report, "grouped")
        self.assertEqual(result["moving"], 3)
        self.assertEqual(result["methods"]["grouped"]["correct_leading_group"]["mean_actual_facts"], 6)
        self.assertEqual(result["methods"]["motion"]["correct_leading_group"]["mean_actual_facts"], 16)
        pair = result["paired"]["motion"]
        self.assertEqual((pair["both_correct"], pair["baseline_only"], pair["variant_only"]), (1, ["base"], ["motion"]))
        self.assertEqual(pair["total_size_on_shared_hits"]["motion"]["size_mae"], 2)
        self.assertEqual(pair["leading_group_size_on_shared_hits"]["motion"]["mean_actual_facts"], 6)
        self.assertEqual(pair["leading_group_size_on_shared_hits"]["motion"]["mean_predicted_facts"], 3)

    @unittest.skipUnless(find_spec("numpy"), "requires the optional embedding dependency")
    def test_load_documents_for_legacy_and_scoped_graphs(self):
        from git_advisor.project_space import build

        before = build(self.index, self.revisions["initial"], "backend/app")
        self.assertFalse(before["documents_cached"])
        received = cache_documents(self.database, self.revisions["initial"])
        self.assertEqual(received["documents"], 2)
        after = build(self.index, self.revisions["initial"], "backend/app")
        self.assertTrue(after["documents_cached"])
        self.assertTrue(any(edge["source"] == "doc:docs/customer-sync.md" and edge["relation"] == "REFERENCES"
                            for edge in after["links"]))


if __name__ == "__main__":
    unittest.main()
