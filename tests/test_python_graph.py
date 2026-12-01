import ast
import unittest

from git_advisor.graph import Graph
from git_advisor.python_graph import PythonGraph


def links(sources: dict) -> set[tuple]:
    graph = Graph()
    files = {path: graph.add_node(path, "file", path, path, 1) for path in sources}
    PythonGraph(graph, files, {path: ast.parse(code) for path, code in sources.items()}).build()
    return {(graph.nodes[edge.source].name, edge.relation, graph.nodes[edge.target].name)
            for edge in graph.edges.values()}


class PythonImportResolutionTests(unittest.TestCase):
    def test_standard_library_alias_does_not_bind_to_nested_facade(self):
        relationships = links({
            "src/pkg/json/__init__.py": "import json as _json\nfrom .provider import convert\n"
            "def loads(value):\n    return convert(_json.loads(value))\n",
            "src/pkg/json/provider.py": "def convert(value):\n    return value\n",
            "caller.py": "import json as external\ndef parse(value):\n    return external.loads(value)\n",
        })
        self.assertIn(("loads", "CALLS", "convert"), relationships)
        self.assertNotIn(("loads", "CALLS", "loads"), relationships)
        self.assertNotIn(("parse", "CALLS", "loads"), relationships)
        self.assertNotIn(("caller.py", "IMPORTS", "src/pkg/json/__init__.py"), relationships)

    def test_explicit_import_root_module_can_use_standard_library_name(self):
        relationships = links({
            "src/json/__init__.py": "def loads(value):\n    return value\n",
            "src/caller.py": "import json as local\ndef parse(value):\n    return local.loads(value)\n",
        })
        self.assertIn(("parse", "CALLS", "loads"), relationships)

