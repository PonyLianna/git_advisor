from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from git_advisor.__main__ import main
from git_advisor.llm_review import make_context, read, save, verified_context, verify_response
from git_advisor.planning import PlanningLog


def fixture_packet():
    base = "a" * 40
    alternatives = [{"id": key, "intent": f"Use {key}", "anchor": "package/a.py"} for key in ("local", "shared")]
    return {
        "schema": "planning-evidence-v1",
        "repository": {"base_sha": base, "base_graph_sha256": "b" * 64, "index": {"extractor": "fixture"},
                       "diagnostics": [], "diagnostic_count": 0},
        "request": {"base_sha": base, "scope": "package", "task": {"id": "task", "intent": "Share parsing",
                    "acceptance_checks": ["Preserve existing results"]}, "alternatives": alternatives},
        "forecast": {"status": "available", "common": {"schema": "fixture-forecast", "training_movers": 4,
                                                       "training_transitions": 10}},
        "alternatives": [{"id": plan["id"], "declared_paths": [{"path": "package/a.py", "status": "indexed"}],
                          "impact": {"status": "available", "modules": []}, "reuse": {"status": "not_requested"},
                          "forecast": {"predictions": {"hurdle": {"size_point_estimate": 3}}}}
                         for plan in alternatives],
    }


def fixture_response(context):
    return {**{key: context[key] for key in ("packet_id", "context_id", "base_sha")},
            "schema": "llm-review-response-v1", "model": "fixture", "choice": "local",
            "claims": [{"kind": "declaration", "alternative_id": "local", "text": "The plan edits package/a.py.",
                        "evidence_ids": ["local:declared-paths"]}],
            "next_checks": ["Run the existing parser tests"], "assumptions": []}


class LlmReviewTests(unittest.TestCase):
    def test_projected_cycle_can_be_cited_as_risk(self):
        packet = fixture_packet()
        warning = {"kind": "new_call_cycle", "calls": [{"origin": "declared"}]}
        packet["alternatives"][0]["projected_call_cycles"] = [warning]
        context = make_context({"packet": packet, "packet_id": "fixture"}, "graph")
        response = fixture_response(context)
        response.update(choice=None, claims=[{"kind": "risk", "alternative_id": "local", "text": "Potential new cycle.",
                                             "evidence_ids": ["local:call-cycle-1"]}])
        result = verify_response(context, response)
        self.assertEqual(result["cited_evidence"][0]["data"], warning)

    def test_wrong_base_choice_or_citation_is_rejected(self):
        context = make_context({"packet": fixture_packet(), "packet_id": "fixture"})
        changes = (
            ("base", lambda response: response.update(base_sha="c" * 40), "pinned base SHA"),
            ("choice", lambda response: response.update(choice="missing"), "known alternative"),
            ("uncited winner", lambda response: response.update(choice="shared"), "recommended alternative"),
            ("citation", lambda response: response["claims"][0].update(evidence_ids=["invented"]), "Unknown evidence"),
            ("wrong plan", lambda response: response["claims"][0].update(evidence_ids=["shared:declared-paths"]),
             "different alternative"),
            ("wrong kind", lambda response: response["claims"][0].update(evidence_ids=["local:forecast"]), "declaration claim"),
        )
        for label, alter, message in changes:
            with self.subTest(label=label):
                response = fixture_response(context)
                alter(response)
                with self.assertRaisesRegex(ValueError, message):
                    verify_response(context, response)

    def test_context_is_bound_to_the_saved_packet_and_profile(self):
        with TemporaryDirectory() as directory:
            log = PlanningLog(Path(directory) / "index.planning.sqlite")
            saved = log.save(fixture_packet())
            full = make_context(saved)
            graph = make_context(saved, "graph")
            self.assertNotEqual(full["context_id"], graph["context_id"])
            self.assertIn("local:forecast", {item["id"] for item in full["evidence"]})
            self.assertNotIn("local:forecast", {item["id"] for item in graph["evidence"]})
            self.assertEqual(verified_context(log, graph), graph)
            altered = deepcopy(graph)
            altered["evidence"][1]["data"]["paths"][0]["path"] = "invented.py"
            with self.assertRaisesRegex(ValueError, "frozen planning evidence"):
                verified_context(log, altered)

    def test_impact_budget_limits_paths_and_binds_citations(self):
        with TemporaryDirectory() as directory:
            log = PlanningLog(Path(directory) / "index.planning.sqlite")
            packet = fixture_packet()
            for plan in packet["alternatives"]:
                plan["impact"]["modules"] = [{"path": f"package/module{i}.py"} for i in range(6)]
                plan["projected_call_cycles"] = [{"kind": "new_call_cycle"}]
            saved = log.save(packet)
            full = make_context(saved)
            compact = make_context(saved, impact_budget=2)
            empty = make_context(saved, impact_budget=0)
            self.assertEqual(make_context(saved, impact_budget=5), full)
            self.assertEqual(verified_context(log, compact), compact)
            self.assertEqual(verified_context(log, empty), empty)
            self.assertNotEqual(full["context_id"], compact["context_id"])
            self.assertEqual(compact["impact_budget"], 2)
            ids = {row["id"] for row in compact["evidence"] if row["kind"] == "dependency_path"}
            self.assertEqual(ids, {"local:path-1", "local:path-2", "shared:path-1", "shared:path-2"})
            self.assertEqual(empty["evidence"], [row for row in full["evidence"] if row["kind"] != "dependency_path"])
            with self.assertRaisesRegex(ValueError, "frozen planning evidence"):
                verified_context(log, compact | {"impact_budget": 3})
            with self.assertRaisesRegex(ValueError, "match the context ID"):
                verify_response(compact, fixture_response(full))
            response = fixture_response(compact)
            response["claims"][0].update(kind="impact", evidence_ids=["local:path-3"])
            with self.assertRaisesRegex(ValueError, "Unknown evidence"):
                verify_response(compact, response)

    def test_cli_runs_an_adapter_and_leaves_the_developer_decision_open(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            db = root / "index.sqlite"
            log = PlanningLog(db.with_suffix(".planning.sqlite"))
            saved = log.save(fixture_packet())
            context_path = root / "context.json"
            response_path = root / "response.json"
            report_path = root / "report.json"
            cli = ["--db", str(db), "llm-review"]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(cli + ["export", "--packet-id", saved["packet_id"], "--impact-budget", "0",
                                             "--output", str(context_path)]), 0)
            self.assertEqual(read(context_path)["impact_budget"], 0)
            save(response_path, fixture_response(read(context_path)))
            adapter = root / "adapter.py"
            adapter.write_text(
                "import json, pathlib, sys\n"
                "context = json.load(sys.stdin)\n"
                "response = json.loads(pathlib.Path(sys.argv[1]).read_bytes())\n"
                "assert context['context_id'] == response['context_id']\n"
                "json.dump(response, sys.stdout)\n", encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(cli + ["run", "--output", str(report_path), str(context_path), "--", sys.executable,
                                              str(adapter), str(response_path)]), 0)
            report = read(report_path)
            self.assertEqual(report["recommendation"], "local")
            self.assertEqual(report["reference_validation"], "passed")
            self.assertEqual(report["cited_evidence"][0]["id"], "local:declared-paths")
            self.assertIsNone(log.read(saved["packet_id"])["decision"])
