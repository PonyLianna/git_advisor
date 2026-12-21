"""Backward-compatibility checks for legacy import paths and CLI subcommands."""

import subprocess
import sys
import unittest

from git_advisor.cli import main as cli_main


class ImportCompatibilityTests(unittest.TestCase):
    def test_legacy_module_paths_alias_canonical_modules(self):
        from git_advisor.advise import advise as legacy_advise
        from git_advisor.advisor.advise import advise as canonical_advise
        from git_advisor.advisor.structure_audit import detect_cycles as legacy_cycles
        from git_advisor.advisor.audit import detect_cycles as canonical_cycles
        from git_advisor.core.git import Repository as canonical_repo
        from git_advisor.extractors.base import Extractor as canonical_extractor
        from git_advisor.git import Repository as legacy_repo
        from git_advisor.extract import Extractor as legacy_extractor
        from git_advisor.research.jepa_data import Action as canonical_action
        from git_advisor.jepa_data import Action as legacy_action

        self.assertIs(legacy_advise, canonical_advise)
        self.assertIs(legacy_cycles, canonical_cycles)
        self.assertIs(legacy_repo, canonical_repo)
        self.assertIs(legacy_extractor, canonical_extractor)
        self.assertIs(legacy_action, canonical_action)

    def test_legacy_paths_are_isolated_from_research_package(self):
        import git_advisor.jepa as legacy
        import git_advisor.research.jepa as canonical
        self.assertIs(legacy, canonical)

    def test_cli_parser_accepts_every_documented_command(self):
        cases = [
            ["index", "repo"],
            ["census", "repo"],
            ["view"],
            ["history"],
            ["inventory"],
            ["placement", "proposal.json"],
            ["train-jepa"],
            ["benchmark-jepa"],
            ["benchmark-plans", "cases.json"],
            ["prospective-capture", "request.json", "--output", "out.json"],
            ["prospective-score", "outcomes.json", "--output", "out.json"],
            ["prospective-decide", "manifest.json", "--output", "out.json"],
            ["prospective-compare", "manifest.json", "--output", "out.json"],
            ["llm-review", "export", "--request", "req.json", "--output", "out.json"],
            ["optimize-embedding", "request.json"],
            ["embedding-space"],
            ["project-space"],
            ["project-fit", "space.json", "intent"],
            ["project-clusters", "space.json"],
            ["benchmark-clusters", "space.json"],
            ["compare-group-sizes", "report.json"],
            ["forecast-bubble", "intent"],
            ["benchmark-bubbles"],
            ["group-motion"],
            ["benchmark-group-motion"],
            ["change-direction", "plan.json"],
            ["graph-direction"],
            ["benchmark-direction"],
            ["anomaly-replay"],
            ["benchmark-structure"],
            ["benchmark-structure-forecast"],
            ["forecast", "proposal.json"],
            ["advise", "intent"],
            ["mine-outcomes"],
            ["benchmark-outcomes"],
            ["optimize-structure"],
            ["verify-refactor"],
            ["select-tests"],
            ["agent-loop"],
            ["gate", "--staged"],
            ["report"],
            ["mcp-serve"],
            ["graph"],
            ["diff", "before", "after"],
            ["embed"],
            ["trajectory"],
            ["install", "--target", "claude"],
        ]
        for argv in cases:
            with self.subTest(command=argv[0]):
                parsed = cli_main.arguments(["--db", "index.sqlite", *argv])
                self.assertEqual(parsed.command, argv[0])

    def test_package_import_does_not_require_numpy_or_tree_sitter(self):
        result = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.modules['numpy'] = None; sys.modules['tree_sitter'] = None; "
             "import git_advisor; print('ok')"],
            capture_output=True, text=True, check=False, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)


if __name__ == "__main__":
    unittest.main()
