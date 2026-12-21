from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from git_advisor.__main__ import main
from git_advisor.git import Repository
from git_advisor.graph import Graph
from git_advisor.index import Index, write_index
from git_advisor.scip_overlay import apply_scip_overlay, parse_scip


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _varint(value: int) -> bytes:
    value &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _tag(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _bytes_field(field: int, payload: bytes) -> bytes:
    return _tag(field, 2) + _varint(len(payload)) + payload


def _occurrence(line: int, symbol: str, roles: int) -> bytes:
    packed = b"".join(_varint(value) for value in (line, 0, line, 5))
    return (_bytes_field(1, packed) + _bytes_field(2, symbol.encode("utf-8"))
            + _tag(3, 0) + _varint(roles))


def _document(path: str, occurrences: list[bytes]) -> bytes:
    return _bytes_field(1, path.encode("utf-8")) + b"".join(_bytes_field(2, item) for item in occurrences)


def _scip_index(documents: dict[str, list[bytes]]) -> bytes:
    # scip.proto: field 1 = Metadata, field 2 = repeated Document
    metadata = _bytes_field(3, b"file:///repo")
    return _bytes_field(1, metadata) + b"".join(
        _bytes_field(2, _document(path, occurrences)) for path, occurrences in documents.items()
    )


def _typed_single_line_occurrence(line: int, symbol: str, roles: int) -> bytes:
    single = _tag(1, 0) + _varint(line) + _tag(2, 0) + _varint(0) + _tag(3, 0) + _varint(6)
    return _bytes_field(8, single) + _bytes_field(2, symbol.encode("utf-8")) + _tag(3, 0) + _varint(roles)


SYMBOL = "scip-python python pkg 0.0 src/a.py/`helper`()."


class ScipOverlayTests(unittest.TestCase):
    def _repo(self, root: Path) -> Path:
        repo = root / "repo"
        repo.mkdir()
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.name", "Test")
        _git(repo, "config", "user.email", "test@example.com")
        _commit(repo, {
            "src/a.py": "def helper():\n    return 1\n",
            "src/b.py": "def caller():\n    value = 1\n    return helper()\n",
        }, "feat: helper and caller")
        return repo

    def test_parse_scip_wire_format(self):
        data = _scip_index({
            "src/a.py": [_occurrence(0, SYMBOL, 1)],
            "src/b.py": [_occurrence(2, SYMBOL, 0)],
        })
        documents = parse_scip(data)
        self.assertEqual(sorted(documents), ["src/a.py", "src/b.py"])
        self.assertTrue(documents["src/a.py"][0].is_definition)
        self.assertEqual(documents["src/b.py"][0].start_line, 2)
        self.assertFalse(documents["src/b.py"][0].is_definition)

    def test_tip_overlay_adds_scip_edges_and_scip_guard_blocks_downgrade(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = self._repo(root)
            scip_path = root / "index.scip"
            scip_path.write_bytes(_scip_index({
                "src/a.py": [_occurrence(0, SYMBOL, 1)],
                "src/b.py": [_occurrence(2, SYMBOL, 0)],
            }))
            db = root / "index.sqlite"
            write_index(db, Repository(repo), "main", None, None, (), scip=scip_path)
            with closing(sqlite3.connect(db)) as connection:
                index = Index(connection)
                graph = index.graph(index.find(None))
                scip_edges = [edge for edge in graph.edges.values() if edge.method == "scip"
                              and edge.relation == "REFERENCES"]
                self.assertTrue(scip_edges)
                self.assertEqual(graph.nodes[scip_edges[0].target].name, "helper")
                self.assertEqual(graph.nodes[scip_edges[0].source].name, "caller")
                self.assertEqual(index.settings()["scip_covered_files"], 2)

            with self.assertRaises(ValueError) as caught:
                write_index(db, Repository(repo), "main", None, None, ())
            self.assertIn("--allow-scip-downgrade", str(caught.exception))
            write_index(db, Repository(repo), "main", None, None, (), allow_scip_downgrade=True)
            with closing(sqlite3.connect(db)) as connection:
                index = Index(connection)
                graph = index.graph(index.find(None))
                self.assertEqual(index.settings()["scip_covered_files"], 0)
                self.assertFalse([edge for edge in graph.edges.values() if edge.method == "scip"])

    def test_cli_index_accepts_scip_and_allow_downgrade(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = self._repo(root)
            scip_path = root / "index.scip"
            scip_path.write_bytes(_scip_index({
                "src/a.py": [_occurrence(0, SYMBOL, 1)],
                "src/b.py": [_occurrence(2, SYMBOL, 0)],
            }))
            db = root / "cli.sqlite"
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                self.assertEqual(main(["--db", str(db), "index", str(repo), "--scip", str(scip_path)]), 0)
            buf = io.StringIO()
            with patch("sys.stdout", buf), patch("sys.stderr", io.StringIO()):
                self.assertEqual(main(["--db", str(db), "index", str(repo)]), 1)
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                self.assertEqual(main(["--db", str(db), "index", str(repo), "--allow-scip-downgrade"]), 0)

    def test_fallback_symbol_node_for_language_without_ast_extractor(self):
        graph = Graph()
        main_file = graph.add_node("file:main.go", "file", "main.go", "main.go", 1)
        util_file = graph.add_node("file:util.go", "file", "util.go", "util.go", 1)
        symbol = "scip-clang cpp go 0.0 main.go/`Helper`()."
        documents = parse_scip(_scip_index({
            "main.go": [_occurrence(0, symbol, 1)],
            "util.go": [_occurrence(0, symbol, 0)],
        }))
        stats = apply_scip_overlay(graph, documents)
        self.assertEqual(stats["scip_fallback_nodes"], 1)
        symbols = [node for node in graph.nodes.values() if node.kind == "symbol"]
        self.assertEqual([node.name for node in symbols], ["Helper"])
        scip_edges = [edge for edge in graph.edges.values() if edge.method == "scip"
                      and edge.relation == "REFERENCES"]
        self.assertTrue(scip_edges)
        self.assertEqual(scip_edges[0].source, util_file)
        self.assertEqual(scip_edges[0].target, symbols[0].id)
        self.assertTrue(any(edge.method == "scip-definition" and edge.source == main_file
                            for edge in graph.edges.values()))

    def test_typed_range_and_scip_sha256_rebuilds_same_commit(self):
        typed = parse_scip(_scip_index({
            "src/a.py": [_typed_single_line_occurrence(0, SYMBOL, 1)],
            "src/b.py": [_typed_single_line_occurrence(2, SYMBOL, 0)],
        }))
        self.assertEqual(typed["src/b.py"][0].start_line, 2)
        self.assertTrue(typed["src/a.py"][0].is_definition)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = self._repo(root)
            db = root / "rehash.sqlite"
            scip_v1 = root / "v1.scip"
            scip_v1.write_bytes(_scip_index({
                "src/a.py": [_occurrence(0, SYMBOL, 1)],
                "src/b.py": [],
            }))
            write_index(db, Repository(repo), "main", None, None, (), scip=scip_v1)
            with closing(sqlite3.connect(db)) as connection:
                index = Index(connection)
                edges_v1 = [e for e in index.graph(index.find(None)).edges.values() if e.method == "scip"]
                self.assertEqual(edges_v1, [])
                hash_v1 = index.settings().get("scip_sha256")
                self.assertTrue(hash_v1)

            # Same commit & same number of covered files (2), but new SCIP edges -> must rebuild tip
            scip_v2 = root / "v2.scip"
            scip_v2.write_bytes(_scip_index({
                "src/a.py": [_occurrence(0, SYMBOL, 1)],
                "src/b.py": [_occurrence(2, SYMBOL, 0)],
            }))
            result = write_index(db, Repository(repo), "main", None, None, (), scip=scip_v2)
            self.assertEqual(result["reused"], 0)
            with closing(sqlite3.connect(db)) as connection:
                index = Index(connection)
                edges_v2 = [e for e in index.graph(index.find(None)).edges.values() if e.method == "scip"]
                self.assertEqual(len(edges_v2), 1)
                self.assertNotEqual(index.settings().get("scip_sha256"), hash_v1)


if __name__ == "__main__":
    unittest.main()
