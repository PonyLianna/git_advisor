"""Unit tests for pure domain contracts, normalization, and envelopes (no I/O)."""

import time
import unittest

from pydantic import ValidationError

from git_advisor.domain.entities import CommitRecord, FreshnessReport, GraphNode, Workspace
from git_advisor.domain.envelope import ResponseEnvelope, build_envelope, confidence_tier
from git_advisor.domain.normalization import PathNormalizer, SecretRedactor, TextNormalizer


class DomainNormalizationTests(unittest.TestCase):
    def test_path_normalizer_windows_and_guards(self):
        self.assertEqual(PathNormalizer.normalize(r".\src\app\utils.py"), "src/app/utils.py")
        self.assertEqual(PathNormalizer.normalize("//src//app/"), "src/app")
        self.assertEqual(PathNormalizer.normalize(""), ".")
        self.assertTrue(PathNormalizer.under("src/app/x.py", "src"))
        self.assertFalse(PathNormalizer.under("src2/x.py", "src"))
        with self.assertRaises(ValueError):
            PathNormalizer.normalize("../escape.py")
        with self.assertRaises(ValueError):
            PathNormalizer.relative(".")

    def test_text_normalizer_camel_and_unicode(self):
        self.assertEqual(TextNormalizer.words("HTMLParser saveOrder"), ["html", "parser", "save", "order"])
        self.assertIn("cafe", TextNormalizer.words("Café"))
        self.assertEqual(TextNormalizer.split_identifiers("parseHTTPResponse"), "parse http response")

    def test_secret_redactor(self):
        raw = "token=ghp_" + "a" * 24 + " key=sk-" + "b" * 20 + " Bearer abcdefghijkl"
        cleaned = SecretRedactor.redact(raw)
        self.assertNotIn("ghp_aaaa", cleaned)
        self.assertNotIn("sk-bbbb", cleaned)
        self.assertNotIn("abcdefghijkl", cleaned)
        self.assertIn("[REDACTED]", cleaned)

    def test_frozen_entities_and_validation(self):
        node = GraphNode(id="n1", kind="function", name="run", path="src/a.py", line=3)
        with self.assertRaises(ValidationError):
            node.name = "other"  # type: ignore[misc]
        commit = CommitRecord(sha="a" * 40, tree="t", parents=(), author_timestamp=1, timestamp=2, subject="x")
        self.assertEqual(commit.parents, ())
        report = FreshnessReport(commits_behind=2)
        self.assertTrue(report.stale)
        self.assertEqual(Workspace(target="C:/repo").target, "C:/repo")


class DomainEnvelopeTests(unittest.TestCase):
    def test_envelope_model_and_builder(self):
        start = time.perf_counter()
        envelope = ResponseEnvelope[dict](schema_version="response-envelope-v1", data={"ok": True})
        payload = envelope.to_dict()
        self.assertEqual(payload["schema"], "response-envelope-v1")
        self.assertEqual(payload["data"], {"ok": True})
        built = build_envelope(
            confidence_gate={"status": "confident", "reasons": []},
            grounding_confidence="high", problem_risk={"level": "low"},
        )
        self.assertEqual(built["schema"], "response-envelope-v1")
        self.assertEqual(built["confidence_tier"], "high")
        self.assertNotIn("freshness", built)
        self.assertNotIn("data", built)
        stale = build_envelope(confidence_gate={"status": "caution", "reasons": ["x"]}, grounding_confidence="low",
                               freshness={"commits_behind": 2}, suggested_next_calls=[{"tool": "git_advisor_advise"}])
        self.assertEqual(stale["confidence_tier"], "low")
        self.assertEqual(stale["freshness"]["commits_behind"], 2)
        self.assertEqual(stale["suggested_next_calls"][0]["tool"], "git_advisor_advise")
        self.assertLess(time.perf_counter() - start, 1.0)

    def test_tiers_cover_all_values(self):
        observed = {
            confidence_tier(confidence_gate={"status": "confident", "reasons": []}, grounding_confidence="high"),
            confidence_tier(confidence_gate={"status": "caution", "reasons": ["x"]}, grounding_confidence="high"),
            confidence_tier(confidence_gate={"status": "caution", "reasons": ["x", "y"]}, grounding_confidence="low"),
            confidence_tier(confidence_gate={"status": "abstain", "reasons": ["x"]}, grounding_confidence="none"),
            confidence_tier(confidence_gate={}, grounding_confidence="none"),
        }
        self.assertEqual(observed, {"high", "medium", "low", "speculative"})


if __name__ == "__main__":
    unittest.main()
