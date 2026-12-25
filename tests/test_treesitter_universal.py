import builtins
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from git_advisor.core.git import Repository
from git_advisor.core.index import Index, write_index
from git_advisor.extractors.treesitter_universal import (
    LANGUAGE_SPECS,
    UniversalTreeSitterExtractor,
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


class FallbackTests(unittest.TestCase):
    def test_missing_tree_sitter_dependency_softly_skips_universal_extractor(self):
        real_import = builtins.__import__

        def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name.startswith("tree_sitter"):
                raise ImportError("simulated missing polyglot extra")
            return real_import(name, globals, locals, fromlist, level)

        with mock.patch("builtins.__import__", side_effect=blocked_import):
            extractor = UniversalTreeSitterExtractor()
            self.assertFalse(extractor.available())
            result = extractor.extract({"path": "src/main.go", "text": "package main\nfunc main() {}\n"})
            self.assertFalse(result["available"])
            self.assertEqual(result["symbols"], [])
            self.assertTrue(extractor.supports("src/main.go"))
            self.assertFalse(extractor.supports("src/app.py"))


@unittest.skipUnless(UniversalTreeSitterExtractor().available(), "install the polyglot extra")
class UniversalExtractionTests(unittest.TestCase):
    def setUp(self):
        self.extractor = UniversalTreeSitterExtractor()

    def test_spec_table_covers_at_least_twenty_languages(self):
        self.assertGreaterEqual(len(LANGUAGE_SPECS), 20)
        required = {"go", "rust", "java", "javascript", "csharp", "ruby", "kotlin",
                    "typescript", "tsx", "php", "swift", "scala", "dart", "elixir",
                    "lua", "zig", "bash", "c", "cpp", "hcl", "sql"}
        self.assertTrue(required.issubset(LANGUAGE_SPECS))
        for language, spec in LANGUAGE_SPECS.items():
            self.assertTrue(spec.extensions, language)
            self.assertTrue(spec.parser, language)
            self.assertTrue(spec.functions or spec.methods or spec.classes, language)

    def test_go_declarations_imports_calls(self):
        facts = self.extractor.extract({
            "path": "cmd/main.go",
            "text": ('package main\nimport "fmt"\n'
                     'func Hello(x int) string { return fmt.Sprintf("%d", x) }\n'
                     'type Greeter struct {}\n'
                     'func (g *Greeter) Run(x int) string { return fmt.Sprintf("%d", x) }\n'
                     'func main() { Hello(1) }\n'),
        })
        self.assertEqual(facts["language"], "go")
        self.assertTrue({"Hello", "Greeter", "Run", "main"}.issubset({s["name"] for s in facts["symbols"]}))
        self.assertEqual(facts["imports"][0]["module"], "fmt")
        self.assertIn(("main", "Hello"), {(c["caller"], c["callee"]) for c in facts["calls"]})

    def test_rust_declarations_imports_calls(self):
        facts = self.extractor.extract({
            "path": "src/main.rs",
            "text": ('use std::fmt;\nstruct Greeter {}\n'
                     'impl Greeter { fn hello(&self, x: i32) -> String { format!("{}", x) } }\n'
                     'fn main() { let g = Greeter {}; g.hello(1); }\n'),
        })
        names = {s["name"] for s in facts["symbols"]}
        self.assertTrue({"Greeter", "hello", "main"}.issubset(names))
        self.assertEqual(facts["imports"][0]["module"], "std::fmt")
        self.assertIn(("main", "hello"), {(c["caller"], c["callee"]) for c in facts["calls"]})

    def test_java_declarations_imports_calls_inheritance(self):
        facts = self.extractor.extract({
            "path": "src/Main.java",
            "text": ('import java.util.List;\nclass Greeter extends Base {\n'
                     '  public String hello(int x) { return helper(x); }\n}\n'
                     'class Main { void run() { new Greeter().hello(1); } }\n'),
        })
        self.assertEqual(facts["language"], "java")
        self.assertIn("hello", {s["name"] for s in facts["symbols"]})
        self.assertEqual(facts["imports"][0]["module"], "java.util.List")
        self.assertIn({"child": "Greeter", "base": "Base", "line": 2}, facts["inherits"])
        self.assertIn(("run", "hello"), {(c["caller"], c["callee"]) for c in facts["calls"]})

    def test_javascript_declarations_imports_calls_inheritance(self):
        facts = self.extractor.extract({
            "path": "src/main.js",
            "text": ('import { x } from "./util.js";\n'
                     'class Greeter extends Base { hello(v) { return x(v); } }\n'
                     'function main() { new Greeter().hello(1); }\n'),
        })
        self.assertEqual(facts["language"], "javascript")
        self.assertIn("hello", {s["name"] for s in facts["symbols"]})
        self.assertEqual(facts["imports"][0]["module"], "./util.js")
        self.assertTrue(facts["imports"][0]["relative"])
        self.assertEqual(facts["inherits"][0]["base"], "Base")
        self.assertIn(("main", "hello"), {(c["caller"], c["callee"]) for c in facts["calls"]})

    def test_csharp_declarations_imports_calls_inheritance(self):
        facts = self.extractor.extract({
            "path": "src/Main.cs",
            "text": ('using System;\n'
                     'class Greeter : Base { public string Hello(int x) { return helper(x); } }\n'
                     'class Main { void Run() { new Greeter().Hello(1); } }\n'),
        })
        self.assertEqual(facts["language"], "csharp")
        self.assertIn("Greeter", {s["name"] for s in facts["symbols"]})
        self.assertEqual(facts["imports"][0]["module"], "System")
        self.assertEqual(facts["inherits"][0]["base"], "Base")
        self.assertIn(("Run", "Hello"), {(c["caller"], c["callee"]) for c in facts["calls"]})

    def test_ruby_declarations_imports_calls_inheritance(self):
        facts = self.extractor.extract({
            "path": "src/main.rb",
            "text": ('require_relative "helper"\nclass Greeter < Base\n'
                     '  def hello(x)\n    helper(x)\n  end\nend\n'
                     'def main\n  Greeter.new.hello(1)\nend\n'),
        })
        self.assertEqual(facts["language"], "ruby")
        self.assertIn("Greeter", {s["name"] for s in facts["symbols"]})
        self.assertEqual(facts["imports"][0]["module"], "./helper")
        self.assertTrue(facts["imports"][0]["relative"])
        self.assertEqual(facts["inherits"][0]["base"], "Base")
        self.assertIn(("main", "hello"), {(c["caller"], c["callee"]) for c in facts["calls"]})

    def test_vue_sfc_extracts_typescript_script_block_with_line_numbers(self):
        facts = self.extractor.extract({
            "path": "frontend/src/App.vue",
            "text": (
                "<template>\n  <div>hello</div>\n</template>\n\n"
                "<script setup lang=\"ts\">\n"
                "import { helper } from \"./util\";\n"
                "function greet(name: string) {\n"
                "  return helper(name);\n"
                "}\n"
                "</script>\n"
            ),
        })
        self.assertEqual(facts["language"], "vue")
        sym = next(s for s in facts["symbols"] if s["name"] == "greet")
        self.assertEqual(sym["line"], 7)
        self.assertEqual(facts["imports"][0]["module"], "./util")
        self.assertIn(("greet", "helper"), {(c["caller"], c["callee"]) for c in facts["calls"]})

    def test_polyglot_paths_route_to_universal_extractor(self):
        extractor = UniversalTreeSitterExtractor()
        for path in ("src/main.go", "src/lib.rs", "src/Main.java", "web/app.js",
                     "app/Main.cs", "lib/task.rb", "frontend/src/App.vue"):
            self.assertTrue(extractor.supports(path))
        self.assertEqual(extractor.extract({
            "path": "src/main.go", "text": "package main\nfunc main() {}\n",
        })["language"], "go")


@unittest.skipUnless(UniversalTreeSitterExtractor().available(), "install the polyglot extra")
class UniversalIndexIntegrationTests(unittest.TestCase):
    def test_multilingual_repository_indexes_cross_file_edges(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "polyglot"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.com")
            files = {
                "go/pkg/util/util.go": "package util\nfunc Helper(x int) int { return x + 1 }\n",
                "go/cmd/main.go": ('package main\n'
                                    'import "example.com/demo/pkg/util"\n'
                                    'func main() { util.Helper(1) }\n'),
                "rust/src/util.rs": "pub fn helper(x: i32) -> i32 { x + 1 }\n",
                "rust/src/main.rs": ("use crate::util::helper;\n"
                                     "fn main() { helper(1); }\n"),
                "java/src/com/example/Base.java": "package com.example;\npublic class Base {}\n",
                "java/src/com/example/Util.java": (
                    "package com.example;\n"
                    "public class Util { public int Helper(int x) { return x + 1; } }\n"),
                "java/src/com/example/Main.java": (
                    "package com.example;\n"
                    "import com.example.Util;\n"
                    "public class Main extends Base { void Run() { Util.Helper(1); } }\n"),
            }
            for path, content in files.items():
                target = repo / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "multilingual fixture")
            database = root / "polyglot.sqlite"
            repository = Repository(repo)
            write_index(database, repository, "main", None, None, ())
            with closing(sqlite3.connect(database)) as connection:
                index = Index(connection)
                graph = index.graph(index.find(repository.resolve("main")))
            edges = {
                (graph.nodes[edge.source].name, edge.relation, graph.nodes[edge.target].name, edge.method)
                for edge in graph.edges.values()
            }
            self.assertIn(("main.go", "IMPORTS", "util.go", "treesitter-go"), edges)
            self.assertIn(("main", "CALLS", "Helper", "treesitter-go"), edges)
            self.assertIn(("main.rs", "IMPORTS", "util.rs", "treesitter-rust"), edges)
            self.assertIn(("main", "CALLS", "helper", "treesitter-rust"), edges)
            self.assertIn(("Main.java", "IMPORTS", "Util.java", "treesitter-java"), edges)
            self.assertIn(("Main", "INHERITS", "Base", "treesitter-java"), edges)
            self.assertIn(("Run", "CALLS", "Helper", "treesitter-java"), edges)


if __name__ == "__main__":
    unittest.main()
