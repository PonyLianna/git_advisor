"""C and C++ syntax evidence for the shared graph schema."""

from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import blake2b
from importlib.metadata import version
import posixpath
from pathlib import PurePosixPath
import re

from git_advisor.core.git import decode
from git_advisor.core.graph import Graph


C_SUFFIXES = {".c", ".h"}
CPP_SUFFIXES = {".cc", ".cpp", ".cxx", ".c++", ".hh", ".hpp", ".hxx", ".h++", ".ipp", ".inl"}
NAME = re.compile(r"(?:::)?[^\W\d]\w*(?:::[^\W\d]\w*)*")
TYPES = {"class_specifier", "struct_specifier", "union_specifier"}


def language(path: str) -> str | None:
    suffix = PurePosixPath(path).suffix
    if suffix == ".C" or suffix.casefold() in CPP_SUFFIXES:
        return "cpp"
    if suffix.casefold() in C_SUFFIXES:
        return "c"
    return None


@dataclass
class Facts:
    types: list[tuple[str, str, int]] = field(default_factory=list)
    functions: list[tuple[str, str, str, int]] = field(default_factory=list)
    includes: list[tuple[str, bool, int]] = field(default_factory=list)
    calls: list[tuple[str, str, str, int]] = field(default_factory=list)
    partial: bool = False


def walk(node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.named_children))


def name_of(node) -> str | None:
    if node is not None:
        name = re.sub(r"\s*::\s*", "::", decode(node.text))
        if NAME.fullmatch(name):
            return name
    return None


def function_signature(definition, declarator, name, normalize_returns: bool) -> bytes:
    start = len(name.text)
    source = declarator.text
    trailing = next((child for child in declarator.named_children if child.type == "trailing_return_type"), None)
    if normalize_returns and trailing is not None:
        ancestor = definition.parent
        while ancestor is not None and ancestor.type != "template_declaration":
            ancestor = ancestor.parent
        # Return-type substitution can distinguish template overloads.
        if ancestor is None:
            return re.sub(rb"\s+", b"", source[start:trailing.start_byte - declarator.start_byte]
                          + source[trailing.end_byte - declarator.start_byte:])
    return re.sub(rb"\s+", b"", source[start:])


def extract(root, *, normalize_returns: bool = True) -> Facts:
    facts = Facts(partial=root.has_error)
    stack = [(root, "")]
    while stack:
        node, owner = stack.pop()
        field = node.child_by_field_name
        line = node.start_point.row + 1
        if node.type == "preproc_include":
            path = field("path")
            if path and path.type in {"string_literal", "system_lib_string"}:
                facts.includes.append((decode(path.text)[1:-1], path.type == "string_literal", line))
        elif node.type in TYPES | {"namespace_definition"} and field("body") is not None:
            name = name_of(field("name"))
            if name:
                qualified = f"{owner}::{name}" if owner else name
                if node.type in TYPES:
                    facts.types.append((qualified, owner, line))
                owner = qualified
        elif node.type == "function_definition":
            declarator = field("declarator")
            while declarator is not None and declarator.type != "function_declarator":
                declarator = declarator.child_by_field_name("declarator")
            if declarator is None:
                continue
            name_node = declarator.child_by_field_name("declarator")
            name = name_of(name_node)
            parameters = declarator.child_by_field_name("parameters")
            if name and parameters is not None:
                qualified = f"{owner}::{name}" if owner else name.lstrip(":")
                # Include the parameter tokens and qualifiers to keep overloads distinct.
                signature = function_signature(node, declarator, name_node, normalize_returns)
                key = blake2b(signature, digest_size=8).hexdigest()
                facts.functions.append((qualified, key, qualified.rpartition("::")[0], line))
                body = field("body")
                if body is not None:
                    for expression in walk(body):
                        if expression.type == "call_expression":
                            target = name_of(expression.child_by_field_name("function"))
                            if target:
                                facts.calls.append((qualified, key, target, expression.start_point.row + 1))
            continue
        stack.extend((child, owner) for child in reversed(node.named_children))
    return facts


class NativeGraph:
    def __init__(self):
        self.parsers = {}
        self.identity = ""
        self.cache: dict[tuple[str, str, bool], Facts] = {}
        try:
            from tree_sitter import Language, Parser
            import tree_sitter_c
            import tree_sitter_cpp
        except ImportError:
            return
        self.parsers = {"c": Parser(Language(tree_sitter_c.language())), "cpp": Parser(Language(tree_sitter_cpp.language()))}
        versions = (version(package) for package in ("tree-sitter", "tree-sitter-c", "tree-sitter-cpp"))
        self.identity = "+native-v2/" + "/".join(versions)

    def inspect(self, path: str, oid: str, data: bytes) -> Facts:
        dialect = language(path)
        shared_header = PurePosixPath(path).suffix.casefold() == ".h"
        key = dialect, oid, shared_header
        if key not in self.cache:
            root = self.parsers[dialect].parse(data).root_node
            if shared_header and root.has_error:
                alternative = self.parsers["cpp"].parse(data).root_node
                if not alternative.has_error:
                    root = alternative
            self.cache[key] = extract(root)
        return self.cache[key]

    def link(self, graph: Graph, files: dict[str, str], native: dict[str, Facts]) -> None:
        functions = defaultdict(list)
        includes = defaultdict(list)
        for path, facts in native.items():
            file = files[path]
            types = {name: f"{file}::native-type:{name}" for name, _, _ in facts.types}
            if facts.partial:
                graph.diagnostic(path, 1, "native_partial_parse", "Some constructs were recovered during syntax parsing.")
            for name, owner, line in facts.types:
                graph.add_node(types[name], "class", name, path, line)
                graph.add_edge(types.get(owner, file), "CONTAINS", types[name], path, line, "tree-sitter-native")
            for name, signature, owner, line in facts.functions:
                key = f"{file}::native-function:{name}:{signature}"
                graph.add_node(key, "function", name, path, line)
                graph.add_edge(types.get(owner, file), "CONTAINS", key, path, line, "tree-sitter-native")
                if key not in functions[path, name]:
                    functions[path, name].append(key)
            for name, quoted, line in facts.includes:
                if name.startswith("/") or "\\" in name:
                    continue
                direct = posixpath.normpath(posixpath.join(posixpath.dirname(path), name))
                candidates = ([direct] if quoted else []) + [name, f"include/{name}"]
                existing = list(dict.fromkeys(item for item in candidates if item in files))
                if quoted and direct in files:
                    existing = [direct]
                if len(existing) == 1:
                    target = existing[0]
                    graph.add_edge(file, "IMPORTS", files[target], path, line, "tree-sitter-include-path")
                    includes[path].append(target)

        for path, facts in native.items():
            for owner, signature, target, line in facts.calls:
                namespace = owner.split("::")[:-1]
                names = ["::".join(namespace[:depth] + [target]) for depth in range(len(namespace), -1, -1)]
                if target.startswith("::"):
                    names = [target[2:]]
                source = f"{files[path]}::native-function:{owner}:{signature}"
                for name in names:
                    matches = functions.get((path, name)) or list(dict.fromkeys(
                        key for header in includes[path] for key in functions.get((header, name), ())))
                    if matches:
                        if len(matches) == 1:
                            graph.add_edge(source, "CALLS", matches[0], path, line, "tree-sitter-direct-call")
                        break
