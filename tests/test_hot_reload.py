import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from git_advisor.interfaces.mcp.hot_reload import ModuleReloader
from git_advisor.interfaces.mcp.server import McpServer


class ModuleReloaderTests(unittest.TestCase):
    def test_reloads_changed_module_and_loaded_dependents(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "reload_demo"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            core_file = pkg / "core.py"
            core_file.write_text("def version():\n    return 1\n", encoding="utf-8")
            (pkg / "consumer.py").write_text(
                "from reload_demo.core import version\n\ndef report():\n    return version()\n",
                encoding="utf-8",
            )
            sys.path.insert(0, str(root))
            importlib.invalidate_caches()
            try:
                core = importlib.import_module("reload_demo.core")
                consumer = importlib.import_module("reload_demo.consumer")
                reloader = ModuleReloader("reload_demo", pkg)
                self.assertEqual(reloader.refresh(), [])
                self.assertEqual(consumer.report(), 1)

                core_file.write_text(
                    "def version():\n    return 2\n\ndef added():\n    return 42\n",
                    encoding="utf-8",
                )
                changed = reloader.refresh()
                self.assertIn("reload_demo.core", changed)
                self.assertIn("reload_demo.consumer", changed)
                self.assertEqual(core.version(), 2)
                self.assertEqual(core.added(), 42)
                self.assertEqual(consumer.report(), 2)
                self.assertEqual(reloader.refresh(), [])
            finally:
                sys.path.remove(str(root))
                for name in list(sys.modules):
                    if name == "reload_demo" or name.startswith("reload_demo."):
                        sys.modules.pop(name, None)
                importlib.invalidate_caches()

    def test_evicts_deleted_module(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "reload_delete_demo"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            extra = pkg / "extra.py"
            extra.write_text("VALUE = 1\n", encoding="utf-8")
            sys.path.insert(0, str(root))
            importlib.invalidate_caches()
            try:
                module = importlib.import_module("reload_delete_demo.extra")
                self.assertEqual(module.VALUE, 1)
                reloader = ModuleReloader("reload_delete_demo", pkg)
                extra.unlink()
                reloader.refresh()
                self.assertNotIn("reload_delete_demo.extra", sys.modules)
            finally:
                sys.path.remove(str(root))
                for name in list(sys.modules):
                    if name == "reload_delete_demo" or name.startswith("reload_delete_demo."):
                        sys.modules.pop(name, None)
                importlib.invalidate_caches()


class McpServerHotReloadTests(unittest.TestCase):
    def test_server_checks_for_code_changes_before_tools_and_calls(self):
        class StubReloader:
            def __init__(self):
                self.calls = 0

            def refresh(self):
                self.calls += 1
                return []

        server = McpServer(None, hot_reload=False)
        stub = StubReloader()
        server._reloader = stub
        server.tools()
        with self.assertRaises(ValueError):
            server.call_tool("missing_tool", {})
        self.assertEqual(stub.calls, 2)


if __name__ == "__main__":
    unittest.main()
