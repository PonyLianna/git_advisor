import ast
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest

from git_advisor.application.advise import _build_snippets
from git_advisor.application.audit.dead_code import detect_dead_code
from git_advisor.application.audit.misplacement import _is_non_architectural_path, detect_misplacements
from git_advisor.application.explore import explore
from git_advisor.application.gate import gate
from git_advisor.application.risk_model import structural_risk_axes
from git_advisor.core import documents
from git_advisor.core.census import classify_file, language_of
from git_advisor.core.git import Repository
from git_advisor.core.index import Index, write_index
from git_advisor.domain.notebook import is_notebook_noise_change, parse_notebook, render_virtual_snippet


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _notebook(language: str = "python") -> dict:
    base64_image = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M/wHwAF" * 80
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# Training\n", "Use `Trainer` from `mypkg.model` to fit data.\n"],
        },
        {
            "cell_type": "code",
            "execution_count": 1,
            "metadata": {},
            "source": [
                "%matplotlib inline\n",
                "from mypkg.model import Trainer, helper\n",
                "import mypkg.model as model\n",
                "print('loaded')\n",
            ],
            "outputs": [
                {"output_type": "display_data", "data": {"image/png": base64_image, "text/plain": "<Figure>"}},
                {"output_type": "stream", "name": "stdout", "text": ["loaded\n"]},
            ],
        },
        {
            "cell_type": "code",
            "execution_count": 2,
            "metadata": {},
            "source": ["!pip install mypkg\n", "trainer?\n"],
            "outputs": [],
        },
        {
            "cell_type": "code",
            "execution_count": 3,
            "metadata": {},
            "source": ["%%bash\n", "echo hello\n", "ls -la\n"],
            "outputs": [],
        },
        {
            "cell_type": "code",
            "execution_count": 4,
            "metadata": {},
            "source": [
                "def train_epoch(trainer: Trainer, data):\n",
                "    cleaned = helper(data)\n",
                "    return trainer.fit(cleaned)\n",
                "\n",
                "await train_epoch(Trainer(), [1, 2])\n",
            ],
            "outputs": [],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["Summary of **training**.\n"],
        },
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": language, "name": "python3"},
            "language_info": {"name": language},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-b", "main")
        _git(self.repo, "config", "user.name", "Test")
        _git(self.repo, "config", "user.email", "test@example.com")
        files = {
            "src/mypkg/__init__.py": "from mypkg.model import Trainer, helper\n",
            "src/mypkg/model.py": (
                "class Trainer:\n"
                "    def fit(self, data):\n"
                "        return list(data)\n\n"
                "def helper(x):\n"
                "    return x\n"
            ),
            "notebooks/train.ipynb": json.dumps(_notebook()),
            "notebooks/other.ipynb": json.dumps(_notebook()),
            "notebooks/.ipynb_checkpoints/train-checkpoint.ipynb": json.dumps(_notebook()),
            "tests/test_model.py": (
                "import unittest\n"
                "from mypkg.model import helper\n\n"
                "class ModelTests(unittest.TestCase):\n"
                "    def test_helper(self):\n"
                "        self.assertEqual(helper(1), 1)\n"
            ),
        }
        for rel, content in files.items():
            target = self.repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", "feat: notebook fixture")
        self.sha = _git(self.repo, "rev-parse", "HEAD")
        self.raw = (self.repo / "notebooks/train.ipynb").read_text(encoding="utf-8")
        self.db = self.root / "index.sqlite"
        write_index(self.db, Repository(self.repo), "main", None, None, ())

    def tearDown(self):
        self.tmp.cleanup()

    def test_domain_parser_cleans_magics_await_and_maps_cells(self):
        nb = parse_notebook(self.raw)
        self.assertTrue(nb.is_python)
        self.assertEqual(nb.language, "python")
        parsed = ast.parse(nb.python_source)
        self.assertTrue(any(isinstance(n, ast.FunctionDef) and n.name == "train_epoch" for n in parsed.body))
        self.assertIn("pass  # %matplotlib inline", nb.python_source)
        self.assertIn("pass  # !pip install mypkg", nb.python_source)
        self.assertIn("pass  # trainer?", nb.python_source)
        self.assertIn("# echo hello", nb.python_source)
        self.assertIn("__jupyter_await__(train_epoch(Trainer(), [1, 2]))", nb.python_source)
        self.assertIn("# %%bash", nb.python_source)
        self.assertFalse(any(line.strip() == "%%bash" for line in nb.python_source.splitlines()))
        lines = nb.python_source.splitlines()
        def_line = next(i for i, line in enumerate(lines, 1) if line.startswith("def train_epoch"))
        self.assertEqual(nb.line_map[def_line], (5, 1))
        rendered = render_virtual_snippet(nb, def_line, def_line + 2)
        self.assertTrue(rendered.startswith("# cell 5\n1\tdef train_epoch(trainer: Trainer, data):"))
        self.assertIn("2\t    cleaned = helper(data)", rendered)
        self.assertIn("# Training", nb.markdown)
        self.assertIn("Summary of **training**.", nb.markdown)
        self.assertNotIn("image/png", nb.markdown)
        self.assertNotIn("iVBORw0KGgo", nb.markdown)
        self.assertNotIn("from mypkg.model", nb.markdown)
        self.assertEqual(parse_notebook({"cells": [], "metadata": {"kernelspec": {"language": "R"}}}).is_python, False)

    def test_index_graph_cross_imports_and_markdown_documents(self):
        with closing(sqlite3.connect(self.db)) as connection:
            connection.row_factory = sqlite3.Row
            index = Index(connection)
            base = index.find(None)
            graph = index.graph(base)
            notebook_path = "notebooks/train.ipynb"
            symbols = {(n.path, n.kind, n.name) for n in graph.nodes.values() if n.path == notebook_path}
            self.assertIn((notebook_path, "file", "train.ipynb"), symbols)
            self.assertIn((notebook_path, "function", "train_epoch"), symbols)
            imports = [e for e in graph.edges.values()
                       if e.source.startswith(f"file:{notebook_path}") and e.relation == "IMPORTS"]
            self.assertTrue(any(graph.nodes[e.target].path == "src/mypkg/model.py" for e in imports))
            calls = [e for e in graph.edges.values()
                     if e.relation == "CALLS" and e.source in graph.nodes and e.target in graph.nodes
                     and graph.nodes[e.source].path == notebook_path
                     and graph.nodes[e.target].path == "src/mypkg/model.py"]
            self.assertTrue(calls)
            self.assertFalse(any(d["path"] == notebook_path and d["kind"] == "syntax_error"
                                 for d in graph.diagnostics))
            facts = index.cross_imports(base["sha"])
            self.assertIn((notebook_path, "mypkg.model"), {(row["path"], row["module"]) for row in facts})
            body_by_path = documents.read(connection, base["sha"])
            body = body_by_path["notebooks/train.ipynb"]
            self.assertIn("# Training", body)
            self.assertIn("Summary of **training**.", body)
            self.assertNotIn("image/png", body)
            self.assertNotIn("iVBORw0KGgo", body)
            self.assertNotIn("from mypkg.model", body)

    def test_explore_advise_and_blast_radius_use_clean_notebook_code(self):
        with closing(sqlite3.connect(self.db)) as connection:
            connection.row_factory = sqlite3.Row
            index = Index(connection)
            result = explore(index, query="notebooks/train.ipynb:train_epoch", max_tokens=2200)
            self.assertEqual(result["targets"][0]["path"], "notebooks/train.ipynb")
            self.assertEqual(result["targets"][0]["symbol"], "train_epoch")
            snippet = result["snippets"][0]
            self.assertEqual(snippet["cell"], 5)
            self.assertIn("# cell 5", snippet["text"])
            self.assertIn("def train_epoch(trainer: Trainer, data):", snippet["text"])
            self.assertNotIn("image/png", snippet["text"])
            self.assertNotIn("iVBORw0KGgo", snippet["text"])
            self.assertNotIn('"cells"', snippet["text"])

            helper_result = explore(index, symbol="helper", max_tokens=2200)
            blast_paths = {item["path"] for item in helper_result["blast_radius"]["files"]}
            self.assertIn("notebooks/train.ipynb", blast_paths)

            base = index.find(None)
            snippets, _truncation = _build_snippets(
                index, base["sha"],
                [{"path": "notebooks/train.ipynb", "matched_symbols": ["train_epoch"]}],
                1,
            )
            self.assertEqual(len(snippets), 1)
            self.assertIn("# cell 5", snippets[0]["text"])
            self.assertIn("def train_epoch", snippets[0]["text"])
            self.assertNotIn("iVBORw0KGgo", snippets[0]["text"])
            self.assertNotIn('"cells"', snippets[0]["text"])

    def test_census_audit_and_risk_axes_handle_notebooks(self):
        self.assertEqual(language_of("notebooks/train.ipynb"), "jupyter")
        self.assertEqual(classify_file("notebooks/train.ipynb").role, "code")
        checkpoint = classify_file("notebooks/.ipynb_checkpoints/train-checkpoint.ipynb")
        self.assertEqual(checkpoint.role, "generated")
        self.assertEqual(checkpoint.recommended_exclude, "**/.ipynb_checkpoints/**")
        self.assertTrue(_is_non_architectural_path("notebooks/train.ipynb"))
        with closing(sqlite3.connect(self.db)) as connection:
            connection.row_factory = sqlite3.Row
            index = Index(connection)
            base = index.find(None)
            graph = index.graph(base)
            self.assertEqual(detect_dead_code(graph, {"notebooks/train.ipynb": self.raw}, {"notebooks/train.ipynb": self.raw}), [])
            self.assertFalse(any(item["path"].endswith(".ipynb") for item in detect_misplacements(graph, None)))
            axes = structural_risk_axes(index, ["notebooks/train.ipynb"])
            self.assertNotIn("unsupported_language", {item["reason"] for item in axes["unused_axes"]})
            self.assertFalse(axes["incomplete_walk"])

    def test_per_cell_isolation_multiline_await_and_triple_strings(self):
        nl = chr(10)
        triple = chr(34) * 3
        payload = {
            "cells": [
                {"cell_type": "code", "source": ["TEMPLATE = " + triple + nl, "%s" + nl, "!not_a_shell_escape" + nl, triple + nl, "print(TEMPLATE)" + nl], "outputs": []},
                {"cell_type": "code", "source": ["%%time" + nl, "import math" + nl, "print(math.pi)" + nl], "outputs": []},
                {"cell_type": "code", "source": [
                    "result = await client.fetch(" + nl,
                    "    'https://example.com'" + nl,
                    ")" + nl,
                    "print(result)" + nl,
                ], "outputs": []},
                {"cell_type": "code", "source": ["def broken(x):" + nl, "    return (x" + nl], "outputs": []},
                {"cell_type": "code", "source": ["from mypkg.model import helper" + nl, "VALUE = helper(1)" + nl], "outputs": []},
            ],
            "metadata": {"kernelspec": {"language": "python"}},
        }
        nb = parse_notebook(json.dumps(payload))
        self.assertTrue(nb.cell_errors)
        self.assertTrue(any("cell 4" in error for error in nb.cell_errors))
        tree = ast.parse(nb.python_source)
        self.assertTrue(any(isinstance(node, ast.ImportFrom) and node.module == "mypkg.model" for node in ast.walk(tree)))
        self.assertFalse(any(isinstance(node, ast.FunctionDef) and node.name == "broken" for node in ast.walk(tree)))
        self.assertIn("%s" + nl, nb.python_source)
        self.assertNotIn("pass  # %s", nb.python_source)
        self.assertIn("!not_a_shell_escape", nb.python_source)
        self.assertIn("result = __jupyter_await__(client.fetch(", nb.python_source)
        self.assertIn("    'https://example.com'" + nl + "))", nb.python_source)
        self.assertIn("# broken cell 4", nb.python_source)
        self.assertIn("VALUE = helper(1)", nb.python_source)
        value_line = next(line for line, text in enumerate(nb.python_source.splitlines(), 1) if text.startswith("VALUE = helper"))
        self.assertEqual(nb.line_map[value_line], (5, 2))

    def test_notebook_oid_cache_and_size_limit(self):
        from unittest.mock import patch
        from git_advisor import extractors as _extractors  # noqa: F401
        import git_advisor.extractors.base as base_module

        with TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.com")
            notebook = repo / "notebooks" / "train.ipynb"
            notebook.parent.mkdir(parents=True)
            notebook.write_text(json.dumps(_notebook()), encoding="utf-8")
            module_path = repo / "src" / "mypkg" / "model.py"
            module_path.parent.mkdir(parents=True)
            module_path.write_text("def helper(x):\n    return x\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "add notebook")
            module_path.write_text("def helper(x):\n    return x + 1\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "change helper")
            module_path.write_text("def helper(x):\n    return x + 2\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "change helper again")
            calls = []
            real_parse = base_module.parse_notebook_tree

            def counting_parse(raw):
                calls.append(1)
                return real_parse(raw)

            database = Path(tmp) / "index.sqlite"
            with patch.object(base_module, "parse_notebook_tree", side_effect=counting_parse):
                write_index(database, Repository(repo), "main", None, None, ())
            self.assertEqual(len(calls), 1)

            small_database = Path(tmp) / "small.sqlite"
            with patch.object(base_module, "MAX_NOTEBOOK_BYTES", 64):
                write_index(small_database, Repository(repo), "main", None, None, ())
            with closing(sqlite3.connect(small_database)) as connection:
                connection.row_factory = sqlite3.Row
                index = Index(connection)
                graph = index.graph(index.find(None))
                self.assertTrue(any(d["path"] == "notebooks/train.ipynb" and d["kind"] == "notebook_too_large"
                                    for d in graph.diagnostics))
                self.assertFalse(any(n.path == "notebooks/train.ipynb" and n.kind == "function"
                                     for n in graph.nodes.values()))

    def test_notebook_noise_only_commit_is_filtered_from_history(self):
        with TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.com")
            notebook = repo / "notebooks" / "train.ipynb"
            notebook.parent.mkdir(parents=True)
            initial = _notebook()
            notebook.write_text(json.dumps(initial), encoding="utf-8")
            model = repo / "src" / "mypkg" / "model.py"
            model.parent.mkdir(parents=True)
            model.write_text("def helper(x):\n    return x\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "initial notebook and model")
            first_sha = _git(repo, "rev-parse", "HEAD")
            before_text = notebook.read_text(encoding="utf-8")

            noisy = json.loads(before_text)
            noisy["cells"][1]["execution_count"] = 99
            noisy["cells"][1]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": ["changed output\n"]}]
            notebook.write_text(json.dumps(noisy), encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "rerun notebook only")
            noise_sha = _git(repo, "rev-parse", "HEAD")
            noise_text = notebook.read_text(encoding="utf-8")
            self.assertTrue(is_notebook_noise_change(before_text, noise_text))

            semantic = json.loads(noise_text)
            semantic["cells"][4]["source"][0] = "def train_epoch(trainer: Trainer, data, epochs=2):\n"
            notebook.write_text(json.dumps(semantic), encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "change notebook code")
            code_sha = _git(repo, "rev-parse", "HEAD")
            code_text = notebook.read_text(encoding="utf-8")
            self.assertFalse(is_notebook_noise_change(noise_text, code_text))

            database = Path(tmp) / "index.sqlite"
            write_index(database, Repository(repo), "main", None, None, ())
            with closing(sqlite3.connect(database)) as connection:
                connection.row_factory = sqlite3.Row
                rows = {row["sha"]: json.loads(row["changes"]) for row in connection.execute(
                    "SELECT sha, changes FROM git_advisor_snapshots ORDER BY position"
                )}
            self.assertEqual(rows[first_sha][0]["path"], "notebooks/train.ipynb")
            self.assertEqual(rows[noise_sha], [])
            self.assertEqual([item["path"] for item in rows[code_sha]], ["notebooks/train.ipynb"])

    def test_gate_accepts_notebook_change_without_breaking_api(self):
        notebook_path = self.repo / "notebooks/train.ipynb"
        payload = json.loads(notebook_path.read_text(encoding="utf-8"))
        payload["cells"][4]["source"][0] = "def train_epoch(trainer: Trainer, data, epochs=3):\n"
        notebook_path.write_text(json.dumps(payload), encoding="utf-8")
        with closing(sqlite3.connect(self.db)) as connection:
            connection.row_factory = sqlite3.Row
            index = Index(connection)
            result = gate(index, files=["notebooks/train.ipynb"], repo_path_override=self.repo, worktree=self.repo)
            self.assertEqual(result["breaking_api"]["count"], 0)
            self.assertNotIn("unsupported_language", {item["reason"] for item in result["risk_axes"]["unused_axes"]})
            self.assertNotEqual(result["verdict"], "BLOCK")


if __name__ == "__main__":
    unittest.main()
