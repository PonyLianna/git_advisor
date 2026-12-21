"""Zero-dependency SCIP protobuf wire-reader and graph overlay."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re

from git_advisor.core.graph import Graph


AST_LANGUAGES = frozenset({".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"})
NON_SYMBOL_KINDS = frozenset({"file", "module", "endpoint", "request", "table", "symlink", "submodule"})
PREFERRED_KINDS = ("function", "method", "class", "orm_model", "router", "application", "symbol")


@dataclass(frozen=True)
class Occurrence:
    start_line: int
    start_char: int
    end_line: int
    end_char: int
    symbol: str
    roles: int

    @property
    def is_definition(self) -> bool:
        return bool(self.roles & 0x1)


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    for _ in range(10):
        if pos >= len(data):
            raise ValueError("Truncated protobuf varint in SCIP file.")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7
    raise ValueError("Malformed protobuf varint in SCIP file.")


def _fields(data: bytes) -> list[tuple[int, int, object]]:
    fields: list[tuple[int, int, object]] = []
    pos, size = 0, len(data)
    while pos < size:
        tag, pos = _read_varint(data, pos)
        number, wire = tag >> 3, tag & 7
        if number == 0:
            raise ValueError("Invalid protobuf field number 0 in SCIP file.")
        if wire == 0:
            value, pos = _read_varint(data, pos)
        elif wire == 1:
            if pos + 8 > size:
                raise ValueError("Truncated fixed64 in SCIP file.")
            value, pos = data[pos:pos + 8], pos + 8
        elif wire == 2:
            length, pos = _read_varint(data, pos)
            if pos + length > size:
                raise ValueError("Truncated length-delimited field in SCIP file.")
            value, pos = data[pos:pos + length], pos + length
        elif wire == 5:
            if pos + 4 > size:
                raise ValueError("Truncated fixed32 in SCIP file.")
            value, pos = data[pos:pos + 4], pos + 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire} in SCIP file.")
        fields.append((number, wire, value))
    return fields


def _signed_int32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value & 0x80000000 else value


def _packed_ints(data: bytes) -> list[int]:
    values, pos = [], 0
    while pos < len(data):
        value, pos = _read_varint(data, pos)
        values.append(_signed_int32(value))
    return values


def _parse_range(raw: list[int]) -> tuple[int, int, int, int]:
    if len(raw) == 3:
        return raw[0], raw[1], raw[0], raw[2]
    if len(raw) >= 4:
        return raw[0], raw[1], raw[2], raw[3]
    return 0, 0, 0, 0


def _parse_single_line_range(data: bytes) -> tuple[int, int, int, int]:
    line = start_char = end_char = 0
    for number, _wire, value in _fields(data):
        if isinstance(value, bytes):
            continue
        if number == 1:
            line = _signed_int32(int(value))
        elif number == 2:
            start_char = _signed_int32(int(value))
        elif number == 3:
            end_char = _signed_int32(int(value))
    return line, start_char, line, end_char


def _parse_multi_line_range(data: bytes) -> tuple[int, int, int, int]:
    start_line = start_char = end_line = end_char = 0
    for number, _wire, value in _fields(data):
        if isinstance(value, bytes):
            continue
        if number == 1:
            start_line = _signed_int32(int(value))
        elif number == 2:
            start_char = _signed_int32(int(value))
        elif number == 3:
            end_line = _signed_int32(int(value))
        elif number == 4:
            end_char = _signed_int32(int(value))
    return start_line, start_char, end_line, end_char


def _parse_occurrence(data: bytes) -> Occurrence:
    range_values: list[int] = []
    typed_range: tuple[int, int, int, int] | None = None
    symbol = ""
    roles = 0
    for number, wire, value in _fields(data):
        if number == 1:
            if isinstance(value, bytes):
                range_values.extend(_packed_ints(value))
            else:
                range_values.append(_signed_int32(int(value)))
        elif number == 2 and isinstance(value, bytes):
            symbol = value.decode("utf-8", errors="replace")
        elif number == 3 and not isinstance(value, bytes):
            roles = _signed_int32(int(value))
        elif number == 8 and isinstance(value, bytes):
            typed_range = _parse_single_line_range(value)
        elif number == 9 and isinstance(value, bytes):
            typed_range = _parse_multi_line_range(value)
    start_line, start_char, end_line, end_char = typed_range if typed_range is not None else _parse_range(range_values)
    return Occurrence(start_line, start_char, end_line, end_char, symbol, roles)


def parse_scip(data: bytes) -> dict[str, list[Occurrence]]:
    """Parse a SCIP Index into {relative_path: [Occurrence, ...]}."""
    documents: dict[str, list[Occurrence]] = {}
    for number, wire, value in _fields(data):
        # scip.proto: Index.metadata = 1, Index.documents = 2, Index.external_symbols = 3
        if number != 2 or not isinstance(value, bytes):
            continue
        relative_path = ""
        occurrences: list[Occurrence] = []
        for doc_field, doc_wire, doc_value in _fields(value):
            if doc_field == 1 and isinstance(doc_value, bytes):
                relative_path = doc_value.decode("utf-8", errors="replace").replace("\\", "/")
                relative_path = relative_path.removeprefix("./").lstrip("/")
            elif doc_field == 2 and isinstance(doc_value, bytes):
                occurrences.append(_parse_occurrence(doc_value))
        if relative_path:
            documents.setdefault(relative_path, []).extend(occurrences)
    return documents


def read_scip(path: Path) -> dict[str, list[Occurrence]]:
    return parse_scip(Path(path).read_bytes())


def fallback_symbol_name(symbol: str) -> str:
    descriptor = symbol.split(" ")[-1]
    parts = [part for part in re.split(r"[/.#():`]", descriptor) if part]
    return (parts[-1] if parts else symbol)[:80]


def _preference(node) -> tuple[int, str]:
    try:
        rank = PREFERRED_KINDS.index(node.kind)
    except ValueError:
        rank = len(PREFERRED_KINDS)
    return rank, node.id


def apply_scip_overlay(graph: Graph, documents: dict[str, list[Occurrence]]) -> dict:
    """Add compiler-verified REFERENCES edges (and fallback symbol nodes) to a snapshot graph."""
    file_nodes = {node.path: node.id for node in graph.nodes.values() if node.kind == "file"}
    nodes_by_path: dict[str, list] = {}
    for node in graph.nodes.values():
        if node.kind not in NON_SYMBOL_KINDS:
            nodes_by_path.setdefault(node.path, []).append(node)

    definitions: dict[str, str] = {}
    fallback_nodes = 0

    def node_at(path: str, line: int) -> str | None:
        matches = [node for node in nodes_by_path.get(path, ()) if node.line == line]
        if not matches:
            return None
        return min(matches, key=_preference).id

    for path, occurrences in documents.items():
        file_node = file_nodes.get(path)
        for occurrence in occurrences:
            if not occurrence.is_definition:  # Definition role bit 0x1
                continue
            line = occurrence.start_line + 1
            key = node_at(path, line)
            if key is None and file_node is not None and PurePosixPath(path).suffix.casefold() not in AST_LANGUAGES:
                name = fallback_symbol_name(occurrence.symbol)
                if not name:
                    continue
                key = f"{file_node}::{name}@{line}"
                graph.add_node(key, "symbol", name, path, line)
                graph.add_edge(file_node, "CONTAINS", key, path, line, "scip-definition")
                nodes_by_path.setdefault(path, []).append(graph.nodes[key])
                fallback_nodes += 1
            if key is not None:
                definitions.setdefault(occurrence.symbol, key)

    added = 0
    for path, occurrences in documents.items():
        file_node = file_nodes.get(path)
        if file_node is None:
            continue
        path_nodes = sorted(nodes_by_path.get(path, ()), key=lambda node: (node.line, node.id))
        for occurrence in occurrences:
            if occurrence.is_definition:
                continue
            target = definitions.get(occurrence.symbol)
            if target is None or target not in graph.nodes:
                continue
            line = occurrence.start_line + 1
            same_line = [node for node in path_nodes if node.line == line]
            if same_line:
                caller = min(same_line, key=_preference).id
            else:
                earlier = [node for node in path_nodes if node.line <= line]
                caller = earlier[-1].id if earlier else file_node
            if caller == target:
                continue
            edge_key = (caller, "REFERENCES", target)
            if edge_key in graph.edges:
                continue
            graph.add_edge(caller, "REFERENCES", target, path, line, "scip")
            added += 1

    return {"scip_covered_files": len(documents), "scip_edges_added": added,
            "scip_fallback_nodes": fallback_nodes}
