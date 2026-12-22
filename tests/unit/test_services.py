"""Fast service-contract unit tests using InMemoryUoW and stubbed domain engines."""

import time
import unittest
from unittest.mock import patch

from git_advisor.application.advise import AdviseService
from git_advisor.application.audit.service import AuditService
from git_advisor.application.gate import GateService
from git_advisor.application.indexing import IndexingService
from git_advisor.application.test_selector import TestSelectorService
from git_advisor.application.verifier import VerifyService
from git_advisor.domain.contracts import UnitOfWork
from git_advisor.domain.contracts import AuditRule
from git_advisor.infrastructure.db.memory import InMemoryUoW


class ServiceContractTests(unittest.TestCase):
    def setUp(self):
        self.index = object()
        self.uow = InMemoryUoW(index=self.index, settings={"source_name": "/tmp/repo"})
        self.factory = lambda: self.uow

    def test_in_memory_uow_satisfies_runtime_protocol(self):
        self.assertIsInstance(self.uow, UnitOfWork)
        self.assertIs(self.uow.index, self.index)
        with self.factory() as uow:
            self.assertIs(uow, self.uow)

    def test_advise_service_injects_uow_index_and_validates_args(self):
        marker = {"schema": "advisory-packet-v1"}
        with patch("git_advisor.application.advise.advise", return_value=marker) as engine:
            result = AdviseService(self.factory).advise("fix token", scope="src", top_k=3)
        self.assertIs(result, marker)
        args, kwargs = engine.call_args
        self.assertIs(args[0], self.index)
        self.assertEqual(args[1], "fix token")
        self.assertEqual(kwargs["scope"], "src")
        self.assertEqual(kwargs["top_k"], 3)

    def test_explore_service_injects_uow_index_and_forwards_query(self):
        from git_advisor.application.explore import ExploreService

        marker = {"schema": "explore-v1"}
        with patch("git_advisor.application.explore.explore", return_value=marker) as engine:
            result = ExploreService(self.factory).explore(
                symbol="helper", max_tokens=1200, databases=("other.sqlite",), workspace="ws.json",
            )
        self.assertIs(result, marker)
        args, kwargs = engine.call_args
        self.assertIs(args[0], self.index)
        self.assertEqual(kwargs["symbol"], "helper")
        self.assertEqual(kwargs["max_tokens"], 1200)
        self.assertEqual(kwargs["databases"], ("other.sqlite",))
        self.assertEqual(kwargs["workspace"], "ws.json")

    def test_gate_and_test_selector_services(self):
        with patch("git_advisor.application.gate.gate", return_value={"verdict": "PASS"}) as engine:
            result = GateService(self.factory).gate(staged=True, files=("a.py",), threshold=4)
        self.assertEqual(result["verdict"], "PASS")
        self.assertIs(engine.call_args.args[0], self.index)
        self.assertEqual(engine.call_args.kwargs["files"], ("a.py",))
        with patch("git_advisor.application.test_selector.select_tests", return_value={"selected_tests": []}) as engine:
            TestSelectorService(self.factory).select(touched_files=("a.py",), limit=2)
        self.assertIs(engine.call_args.args[0], self.index)
        self.assertEqual(engine.call_args.kwargs["touched_files"], ("a.py",))

    def test_verify_service_records_through_uow_repository(self):
        report = {"verdict": "CERTIFIED_SAFE", "certified": True, "packet_sha256": "f" * 32,
                  "base_sha": "a" * 40, "scope": ".", "kind": "dead_symbol"}
        with patch("git_advisor.application.verifier.verify_refactor", return_value=dict(report)):
            result = VerifyService(self.factory).verify(candidate_id="dead-1", record=True)
        self.assertIn("verification_id", result)
        self.assertEqual(len(self.uow.verifications.list()), 1)

    def test_indexing_service_uses_source_adapter(self):
        with patch("git_advisor.core.source.index_source", return_value={"commits": 2}) as engine:
            result = IndexingService(self.factory).index("/tmp/repo", limit=2, database="/tmp/x.sqlite")
        self.assertEqual(result, {"commits": 2})
        self.assertEqual(engine.call_args.args[1], "/tmp/repo")

    def test_audit_service_register_extension_point(self):
        rule = type("Rule", (), {"kind": "custom", "analyze": lambda self, context: [{"x": 1}]})()
        service = AuditService(self.factory)
        service.register(rule)
        self.assertIn("custom", [item.kind for item in service.rules])
        self.assertIsInstance(rule, AuditRule)

    def test_all_service_unit_work_is_under_five_seconds(self):
        started = time.perf_counter()
        with patch("git_advisor.application.gate.gate", return_value={"verdict": "PASS"}):
            for _ in range(50):
                GateService(self.factory).gate(staged=False)
        self.assertLess(time.perf_counter() - started, 5.0)


if __name__ == "__main__":
    unittest.main()
