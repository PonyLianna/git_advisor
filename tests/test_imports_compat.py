"""Compatibility checks for live legacy module aliases and product CLI entry point."""

import subprocess
import sys
import unittest


class ImportCompatibilityTests(unittest.TestCase):
    def test_legacy_module_paths_alias_canonical_modules(self):
        import importlib
        import warnings

        from git_advisor.advise import advise as legacy_advise
        from git_advisor.application.advise import advise as canonical_advise
        from git_advisor.core.git import Repository as canonical_repo
        from git_advisor.extractors.base import Extractor as canonical_extractor
        from git_advisor.git import Repository as legacy_repo
        from git_advisor.extract import Extractor as legacy_extractor

        self.assertIs(legacy_advise, canonical_advise)
        self.assertIs(legacy_repo, canonical_repo)
        self.assertIs(legacy_extractor, canonical_extractor)

        old_advise_path = "git_advisor." + "advisor.advise"
        old_audit_path = "git_advisor." + "advisor.structure_audit"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            legacy_advisory_advise = importlib.import_module(old_advise_path)
            legacy_structure_audit = importlib.import_module(old_audit_path)
        self.assertIs(legacy_advisory_advise, importlib.import_module("git_advisor.application.advise"))
        self.assertIs(legacy_advisory_advise.advise, canonical_advise)
        self.assertIs(legacy_structure_audit, importlib.import_module("git_advisor.application.audit"))
        self.assertTrue(any(issubclass(item.category, DeprecationWarning) for item in caught))

    def test_removed_research_and_legacy_cli_modules_are_gone(self):
        base = "git_advisor"
        removed = (".".join((base, "research")), ".".join((base, "cli")),
                   ".".join((base, "advisor", "mcp_server")), ".".join((base, "advisor", "envelope")),
                   ".".join((base, "viewer", "app")))
        for name in removed:
            with self.assertRaises(ModuleNotFoundError, msg=name):
                __import__(name)

    def test_cli_help_lists_product_commands(self):
        result = subprocess.run([sys.executable, "-m", "git_advisor", "--help"], capture_output=True,
                                text=True, check=False, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("index", "advise", "optimize-structure", "select-tests", "verify-refactor",
                        "agent-loop", "gate", "report", "mcp-serve", "install", "view", "trajectory"):
            self.assertIn(command, result.stdout)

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
