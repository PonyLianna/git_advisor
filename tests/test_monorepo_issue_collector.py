"""Unit tests for Stage 1 causal anti-leakage logic in benchmarks/collect_monorepo_issues.py."""

import unittest

from benchmarks.collect_monorepo_issues import (
    _extract_vscode_issue_nums,
    _rollback_jbs_field,
    compose_causal_text,
    parse_iso_timestamp,
)


class CausalIssueCollectorTests(unittest.TestCase):
    def test_jbs_changelog_rollback_restores_pre_commit_description(self):
        commit_ts = parse_iso_timestamp("2026-10-15T12:00:00Z")
        histories = [
            {
                "created": "2026-10-10T09:00:00.000+0000",
                "items": [{"field": "description", "fromString": "v0", "toString": "v1 pre-fix"}],
            },
            {
                "created": "2026-10-16T08:00:00.000+0000",
                "items": [{"field": "description", "fromString": "v1 pre-fix", "toString": "v2 fixed in phaseX.cpp"}],
            },
            {
                "created": "2026-10-17T08:00:00.000+0000",
                "items": [{"field": "description", "fromString": "v2 fixed in phaseX.cpp", "toString": "v3"}],
            },
        ]
        restored, rolled_back = _rollback_jbs_field("v3", "description", histories, commit_ts)
        self.assertTrue(rolled_back)
        self.assertEqual(restored, "v1 pre-fix")

        # No post-commit edits -> keep current text untouched
        kept, rb2 = _rollback_jbs_field("v1 pre-fix", "description", histories[:1], commit_ts)
        self.assertFalse(rb2)
        self.assertEqual(kept, "v1 pre-fix")

    def test_extract_vscode_issue_nums_excludes_trailing_pr_number(self):
        nums = _extract_vscode_issue_nums(
            "Fix terminal scroll flicker (#245100)",
            "Fixes #244890\nRelated to #244891",
        )
        self.assertEqual(nums, [244890, 244891])
        self.assertNotIn(245100, nums)

        # Bare PR suffix with no issue link -> returns empty list
        self.assertEqual(_extract_vscode_issue_nums("Refactor quick open (#245200)", ""), [])

    def test_compose_causal_text_includes_components_labels_and_comments(self):
        txt = compose_causal_text(
            "C2 crash in loop unrolling",
            "Crash reproduces with -XX:+StressLCM",
            ["regression", "tier1"],
            ["hotspot/compiler"],
            ["Stack trace shows PhaseIdealLoop::split_if"],
        )
        self.assertIn("hotspot/compiler", txt)
        self.assertIn("regression", txt)
        self.assertIn("PhaseIdealLoop::split_if", txt)


if __name__ == "__main__":
    unittest.main()
