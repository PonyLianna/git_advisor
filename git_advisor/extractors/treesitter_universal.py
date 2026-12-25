"""Universal optional Tree-sitter extractor for 20+ languages.

The extractor is intentionally dependency-light at import time: ``tree_sitter`` and
``tree_sitter_language_pack`` are optional (extra ``polyglot``). When they are absent,
``available()`` returns False and indexing falls back gracefully to file-only nodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
import posixpath
import re
from pathlib import PurePosixPath
from typing import Any, Iterable

from git_advisor.core.graph import Graph


@dataclass(frozen=True)
class LanguageSpec:
    parser: str
    extensions: tuple[str, ...]
    functions: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()
    classes: tuple[str, ...] = ()
    imports: tuple[str, ...] = ()
    calls: tuple[str, ...] = ()
    inherits: tuple[str, ...] = ()
    import_methods: tuple[str, ...] = ()


LANGUAGE_SPECS: dict[str, LanguageSpec] = {
    "go": LanguageSpec("go", (".go",), ("function_declaration",), ("method_declaration",),
                       ("type_declaration",), ("import_spec",), ("call_expression",)),
    "rust": LanguageSpec("rust", (".rs",), ("function_item",), ("function_item",),
                         ("struct_item", "enum_item", "trait_item", "union_item"),
                         ("use_declaration",), ("call_expression",)),
    "java": LanguageSpec("java", (".java",), ("method_declaration", "constructor_declaration"),
                         ("method_declaration", "constructor_declaration"),
                         ("class_declaration", "interface_declaration", "enum_declaration",
                          "record_declaration", "annotation_type_declaration"),
                         ("import_declaration",), ("method_invocation",),
                         ("superclass", "super_interfaces", "extends_interfaces")),
    "kotlin": LanguageSpec("kotlin", (".kt", ".kts"), ("function_declaration",),
                           ("function_declaration",),
                           ("class_declaration", "object_declaration", "interface_declaration"),
                           ("import_header",), ("call_expression",),
                           ("delegation_specifier", "delegation_specifiers")),
    "csharp": LanguageSpec("csharp", (".cs",),
                           ("method_declaration", "constructor_declaration", "local_function_statement"),
                           ("method_declaration", "constructor_declaration"),
                           ("class_declaration", "struct_declaration", "interface_declaration",
                            "enum_declaration", "record_declaration"),
                           ("using_directive",), ("invocation_expression",), ("base_list",)),
    "javascript": LanguageSpec("javascript", (".js", ".jsx", ".mjs", ".cjs"),
                               ("function_declaration", "generator_function_declaration"),
                               ("method_definition",), ("class_declaration",),
                               ("import_statement",), ("call_expression",), ("class_heritage",)),
    "typescript": LanguageSpec("typescript", (".ts",),
                               ("function_declaration", "generator_function_declaration"),
                               ("method_definition",),
                               ("class_declaration", "interface_declaration", "type_alias_declaration"),
                               ("import_statement",), ("call_expression",), ("class_heritage",)),
    "tsx": LanguageSpec("tsx", (".tsx",),
                        ("function_declaration", "generator_function_declaration"),
                        ("method_definition",),
                        ("class_declaration", "interface_declaration", "type_alias_declaration"),
                        ("import_statement",), ("call_expression",), ("class_heritage",)),
    "vue": LanguageSpec("typescript", (".vue",),
                        ("function_declaration", "generator_function_declaration"),
                        ("method_definition",),
                        ("class_declaration", "interface_declaration", "type_alias_declaration"),
                        ("import_statement",), ("call_expression",), ("class_heritage",)),
    "ruby": LanguageSpec("ruby", (".rb",), ("method",), ("singleton_method",),
                         ("class", "module"), ("call",), ("call",), ("superclass",),
                         ("require", "require_relative")),
    "php": LanguageSpec("php", (".php",), ("function_definition", "method_declaration"),
                        ("function_definition", "method_declaration"),
                        ("class_declaration", "interface_declaration", "trait_declaration",
                         "enum_declaration"),
                        ("namespace_use_declaration", "namespace_use_clause"),
                        ("function_call_expression", "member_call_expression", "scoped_call_expression"),
                        ("base_clause", "class_interface_clause")),
    "swift": LanguageSpec("swift", (".swift",), ("function_declaration", "init_declaration"),
                          ("function_declaration", "init_declaration"),
                          ("class_declaration", "struct_declaration", "protocol_declaration",
                           "enum_declaration", "extension_declaration"),
                          ("import_declaration",), ("call_expression",),
                          ("inheritance_specifier", "type_inheritance_clause")),
    "scala": LanguageSpec("scala", (".scala",), ("function_definition",),
                          ("function_definition",),
                          ("class_definition", "object_definition", "trait_definition", "enum_definition"),
                          ("import_declaration",), ("call_expression",), ("extends_clause",)),
    "dart": LanguageSpec("dart", (".dart",), ("function_declaration", "function_signature"),
                         ("function_declaration", "method_signature"),
                         ("class_definition", "mixin_declaration", "enum_declaration", "extension_declaration"),
                         ("import_directive", "import_specification"), ("call_expression",),
                         ("superclass", "interfaces", "mixins")),
    "elixir": LanguageSpec("elixir", (".ex", ".exs"), ("def", "defp", "defmacro"),
                           ("def", "defp", "defmacro"), ("defmodule",),
                           ("alias", "import", "use"), ("call",)),
    "lua": LanguageSpec("lua", (".lua",), ("function_declaration", "local_function"),
                        ("function_declaration", "local_function"), (),
                        ("function_call",), ("function_call", "call"), (), ("require",)),
    "zig": LanguageSpec("zig", (".zig",), ("function_declaration", "fn_decl"),
                        ("function_declaration", "fn_decl"),
                        ("struct_declaration", "container_decl", "variable_declaration"),
                        ("import_expression",), ("call_expression",)),
    "bash": LanguageSpec("bash", (".sh", ".bash"), ("function_definition",), (),
                         (), ("command",), ("command",), (), ("source", ".")),
    "c": LanguageSpec("c", (".c", ".h"), ("function_definition",), (),
                      ("struct_specifier", "union_specifier", "enum_specifier"),
                      ("preproc_include",), ("call_expression",)),
    "cpp": LanguageSpec("cpp", (".cc", ".cpp", ".cxx", ".c++", ".hh", ".hpp", ".hxx", ".ipp", ".inl"),
                        ("function_definition",), (),
                        ("class_specifier", "struct_specifier", "union_specifier", "enum_specifier"),
                        ("preproc_include",), ("call_expression",), ("base_class_clause",)),
    "hcl": LanguageSpec("hcl", (".tf", ".hcl"), ("function_definition",), (),
                        ("block",), (), ("function_call", "call")),
    "sql": LanguageSpec("sql", (".sql",), ("function_definition", "create_function", "function_declaration"),
                        (), ("create_table", "table_definition", "create_type"),
                        (), ("invocation", "call", "function_call")),
}

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ext: lang for lang, spec in LANGUAGE_SPECS.items() for ext in spec.extensions
}
_IDENT_RE = re.compile(r"[A-Za-z_$][\w$]*")
_VUE_SCRIPT_RE = re.compile(r"<script\b([^>]*)>(.*?)</script>", re.IGNORECASE | re.DOTALL)


def _extract_vue_script(data: bytes) -> tuple[bytes, str]:
    """Extract `<script>` block(s) from a Vue SFC while preserving original 1-based line numbers."""
    text = data.decode("utf-8", errors="replace")
    parts: list[str] = []
    cursor = 0
    parser_name = "javascript"
    for match in _VUE_SCRIPT_RE.finditer(text):
        attrs = match.group(1) or ""
        if re.search(r'\blang\s*=\s*["\']tsx["\']', attrs, re.IGNORECASE):
            parser_name = "tsx"
        elif re.search(r'\blang\s*=\s*["\']ts["\']', attrs, re.IGNORECASE) and parser_name != "tsx":
            parser_name = "typescript"
        prefix = text[cursor:match.start(2)]
        parts.append("\n" * prefix.count("\n"))
        parts.append(match.group(2))
        cursor = match.end(2)
    return "".join(parts).encode("utf-8"), parser_name
_BASE_KEYWORDS = {
    "extends", "implements", "with", "public", "private", "protected", "abstract",
    "final", "sealed", "open", "static", "class", "interface", "struct", "superclass",
    "super", "extends",
}


def _runtime():
    try:
        import tree_sitter
        from tree_sitter_language_pack import get_language
    except ImportError:
        return None
    return tree_sitter, get_language


@lru_cache(maxsize=64)
def _parser_for(parser_name: str):
    runtime = _runtime()
    if runtime is None:
        return None
    tree_sitter, get_language = runtime
    try:
        return tree_sitter.Parser(get_language(parser_name))
    except Exception:
        return None


def _node_text(node) -> str:
    text = node.text
    if isinstance(text, bytes):
        return text.decode("utf-8", errors="replace")
    return str(text)


def _line(node) -> int:
    return int(node.start_point[0]) + 1


def _clean_name(value: str) -> str:
    value = value.strip().strip("`\"'")
    match = _IDENT_RE.search(value)
    return match.group(0) if match else value[:80]


def _walk(node) -> Iterable[Any]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.named_children))


def _declaration_name(node, spec: LanguageSpec) -> str | None:
    name_child = node.child_by_field_name("name")
    if name_child is not None:
        value = _clean_name(_node_text(name_child))
        if value:
            return value
    if name_child is None:
        for field in ("type", "method", "property", "declarator", "source", "path", "argument"):
            child = node.child_by_field_name(field)
            if child is not None and child.type in {"identifier", "type_identifier", "field_identifier",
                                                     "property_identifier", "simple_identifier", "constant"}:
                value = _clean_name(_node_text(child))
                if value:
                    return value
    if node.type == "type_declaration":
        for descendant in _walk(node):
            if descendant.type == "type_spec":
                child = descendant.child_by_field_name("name")
                if child is not None:
                    value = _clean_name(_node_text(child))
                    if value:
                        return value
    for descendant in _walk(node):
        if descendant is node:
            continue
        if descendant.type in {"identifier", "type_identifier", "field_identifier",
                               "property_identifier", "simple_identifier", "constant"}:
            value = _clean_name(_node_text(descendant))
            if value:
                return value
    return None


def _base_names(node, spec: LanguageSpec) -> list[str]:
    names: list[str] = []
    if not spec.inherits:
        return names
    for descendant in _walk(node):
        if descendant is node or descendant.type not in spec.inherits:
            continue
        raw = _node_text(descendant)
        tokens = [token for token in _IDENT_RE.findall(raw) if token not in _BASE_KEYWORDS]
        # Drop common keywords and keep unique identifiers in declaration order.
        for token in tokens:
            if token not in names:
                names.append(token)
    return names


def _import_name(node, lang: str, spec: LanguageSpec) -> tuple[str | None, bool]:
    ntype = node.type
    if ntype == "import_spec":
        child = node.child_by_field_name("path")
        raw = _node_text(child) if child is not None else _node_text(node)
        return raw.strip().strip("\"'`"), False
    if ntype == "import_statement":
        child = node.child_by_field_name("source")
        raw = _node_text(child) if child is not None else _node_text(node)
        cleaned = raw.strip().strip("\"'`")
        return cleaned, cleaned.startswith((".", "/"))
    if ntype == "use_declaration":
        child = node.child_by_field_name("argument")
        raw = _node_text(child) if child is not None else _node_text(node).removeprefix("use ").rstrip(";")
        raw = re.sub(r"^use\s+", "", raw).strip().rstrip(";")
        return raw or None, raw.startswith(("crate::", "self::", "super::"))
    if ntype == "import_declaration":
        raw = re.sub(r"^import\s+", "", _node_text(node)).strip().rstrip(";")
        raw = re.sub(r"^(static|type|protocol)\s+", "", raw)
        if lang == "swift":
            raw = raw.removeprefix("import ").strip()
        return raw or None, False
    if ntype == "using_directive":
        raw = re.sub(r"^using\s+", "", _node_text(node)).strip().rstrip(";")
        raw = re.sub(r"^(static|global)\s+", "", raw)
        return raw or None, False
    if ntype == "import_header":
        raw = _node_text(node).removeprefix("import").strip()
        return raw or None, False
    if ntype == "preproc_include":
        child = node.child_by_field_name("path")
        raw = _node_text(child) if child is not None else _node_text(node)
        return raw.strip().strip("\"'<>"), False
    if ntype == "call" and lang == "ruby":
        method = node.child_by_field_name("method")
        method_name = _node_text(method).strip() if method is not None else ""
        if method_name not in spec.import_methods:
            return None, False
        arguments = node.child_by_field_name("arguments")
        raw = _node_text(arguments) if arguments is not None else _node_text(node)
        match = re.search(r"['\"]([^'\"]+)['\"]", raw)
        if not match:
            return None, False
        module = match.group(1)
        relative = method_name == "require_relative" or module.startswith(".")
        if relative and not module.startswith("."):
            module = "./" + module
        return module, relative
    if ntype == "function_call_or_call":
        raw = _node_text(node)
        match = re.search(r"['\"]([^'\"]+)['\"]", raw)
        return (match.group(1), True) if match else (None, False)
    text = _node_text(node).strip().strip("\"'`;")
    if not text:
        return None, False
    return text.split()[-1].strip("\"'`;<>"), False


def _callee_name(node, lang: str) -> str | None:
    if lang == "ruby" and node.type == "call":
        child = node.child_by_field_name("method")
        if child is not None:
            return _clean_name(_node_text(child))
    for field in ("function", "name", "method"):
        child = node.child_by_field_name(field)
        if child is not None:
            raw = _node_text(child)
            identifiers = _IDENT_RE.findall(raw)
            if identifiers:
                return identifiers[-1]
    raw = _node_text(node)
    identifiers = _IDENT_RE.findall(raw)
    return identifiers[0] if identifiers else None


class UniversalTreeSitterExtractor:
    """Optional multi-language Tree-sitter extractor (extra ``polyglot``)."""

    language = "polyglot"

    def __init__(self, *, max_calls_per_file: int = 5000):
        self.max_calls_per_file = max_calls_per_file

    def available(self) -> bool:
        return _runtime() is not None

    @property
    def identity(self) -> str:
        if not self.available():
            return ""
        try:
            versions = version("tree-sitter") + "/" + version("tree-sitter-language-pack")
        except Exception:
            versions = "unknown"
        return "+universal-v1/" + versions

    def supports(self, path: str) -> bool:
        if path.endswith(".d.ts"):
            return False
        return PurePosixPath(path).suffix.casefold() in EXTENSION_TO_LANGUAGE

    def language_for(self, path: str) -> str | None:
        if path.endswith(".d.ts"):
            return None
        return EXTENSION_TO_LANGUAGE.get(PurePosixPath(path).suffix.casefold())

    def extract(self, source: dict[str, Any]) -> dict[str, Any]:
        path = str(source.get("path") or source.get("filename") or "")
        lang = self.language_for(path)
        empty = {"language": lang or self.language, "path": path, "symbols": [], "imports": [],
                 "calls": [], "inherits": [], "diagnostics": [], "available": self.available()}
        if lang is None:
            return empty
        if not self.available():
            return empty
        raw = source.get("text")
        if raw is None:
            raw = source.get("content")
        if raw is None:
            raw = source.get("source", b"")
        if isinstance(raw, str):
            data = raw.encode("utf-8")
        else:
            data = bytes(raw)
        return self.extract_facts(path, data)

    def extract_facts(self, path: str, data: bytes) -> dict[str, Any]:
        lang = self.language_for(path)
        if lang is None:
            return {"language": self.language, "path": path, "symbols": [], "imports": [],
                    "calls": [], "inherits": [], "diagnostics": [], "available": False}
        spec = LANGUAGE_SPECS[lang]
        parser_name = spec.parser
        parse_bytes = data
        if lang == "vue":
            parse_bytes, parser_name = _extract_vue_script(data)
            if not parse_bytes.strip():
                return {"language": lang, "path": path, "symbols": [], "imports": [],
                        "calls": [], "inherits": [], "diagnostics": [], "available": True}
        parser = _parser_for(parser_name)
        if parser is None:
            return {"language": lang, "path": path, "symbols": [], "imports": [], "calls": [],
                    "inherits": [], "diagnostics": [], "available": False}
        try:
            root = parser.parse(parse_bytes).root_node
        except Exception as error:
            return {"language": lang, "path": path, "symbols": [], "imports": [], "calls": [],
                    "inherits": [], "diagnostics": [{"path": path, "line": 1, "kind": "treesitter_error",
                                                     "detail": str(error)}], "available": True}

        symbols: list[dict] = []
        imports: list[dict] = []
        calls: list[dict] = []
        inherits: list[dict] = []

        def visit(node, owner: str | None, caller: str | None) -> None:
            current_owner = owner
            current_caller = caller
            if node.type in spec.classes:
                name = _declaration_name(node, spec)
                if name:
                    symbols.append({"name": name, "kind": "class", "line": _line(node),
                                    "owner": owner})
                    for base in _base_names(node, spec):
                        inherits.append({"child": name, "base": base, "line": _line(node)})
                    current_owner = name
            elif node.type in spec.functions or node.type in spec.methods:
                name = _declaration_name(node, spec)
                if name:
                    symbols.append({"name": name, "kind": "function", "line": _line(node),
                                    "owner": owner})
                    current_caller = name
            if node.type in spec.imports:
                module, relative = _import_name(node, lang, spec)
                if module:
                    imports.append({"module": module, "line": _line(node), "relative": relative})
                if lang == "ruby" and node.type == "call":
                    if module is None:
                        callee = _callee_name(node, lang)
                        if callee and current_caller:
                            calls.append({"caller": current_caller, "callee": callee,
                                          "line": _line(node)})
                elif node.type in spec.calls:
                    callee = _callee_name(node, lang)
                    if callee and current_caller:
                        calls.append({"caller": current_caller, "callee": callee, "line": _line(node)})
            elif node.type in spec.calls:
                callee = _callee_name(node, lang)
                if callee and current_caller:
                    calls.append({"caller": current_caller, "callee": callee, "line": _line(node)})
            for child in node.named_children:
                visit(child, current_owner, current_caller)

        visit(root, None, None)
        # Ruby imports use call nodes; regular calls on other lines are still collected.
        if lang == "ruby" and spec.imports == ("call",):
            import_lines = {item["line"] for item in imports}
            calls = [item for item in calls if item["line"] not in import_lines]
        diagnostics = []
        if getattr(root, "has_error", False):
            diagnostics.append({"path": path, "line": 1, "kind": "treesitter_partial_parse",
                                "detail": f"Some {lang} constructs were recovered during Tree-sitter parsing."})
        return {
            "language": lang,
            "path": path,
            "symbols": symbols,
            "imports": imports,
            "calls": calls[:self.max_calls_per_file],
            "inherits": inherits,
            "diagnostics": diagnostics,
            "available": True,
        }

    def link(self, graph: Graph, files: dict[str, str], facts_by_path: dict[str, dict[str, Any]]) -> None:
        """Add Tree-sitter symbols, CONTAINS/IMPORTS/CALLS/INHERITS edges to `graph`."""
        all_paths = set(files)
        symbols_by_path: dict[str, list[str]] = {}
        symbols_by_name: dict[str, list[str]] = {}
        by_name_by_path: dict[str, dict[str, list[str]]] = {}
        imports_by_path: dict[str, dict[str, set[str]]] = {}
        valid: list[tuple[str, dict[str, Any], str]] = [
            (path, facts, facts.get("language") or self.language_for(path) or "unknown")
            for path, facts in sorted(facts_by_path.items()) if path in files
        ]

        # Pass 1: add all symbols first so cross-file calls can resolve regardless of file order.
        for path, facts, lang in valid:
            method = f"treesitter-{lang}"
            file_key = files[path]
            file_symbols: list[str] = []
            by_name: dict[str, list[str]] = {}
            for item in facts.get("symbols", ()):
                name = item["name"]
                key = f"{file_key}::treesitter:{item['kind']}:{name}:{item['line']}"
                graph.add_node(key, item["kind"], name, path, item["line"])
                graph.add_edge(file_key, "CONTAINS", key, path, item["line"], method)
                file_symbols.append(key)
                by_name.setdefault(name, []).append(key)
                symbols_by_name.setdefault(name, []).append(key)
            symbols_by_path[path] = file_symbols
            by_name_by_path[path] = by_name

            targets: dict[str, set[str]] = {}
            for item in facts.get("imports", ()):
                resolved = _resolve_imports(path, item["module"], all_paths, lang, item.get("relative", False))
                if resolved:
                    for target in resolved:
                        graph.add_edge(file_key, "IMPORTS", files[target], path, item["line"], method)
                    targets.setdefault(item["module"], set()).update(resolved)
            imports_by_path[path] = targets
            for diag in facts.get("diagnostics", ()):
                graph.diagnostic(diag["path"], diag.get("line", 1), diag["kind"], diag["detail"])

        # Pass 2: owners, inheritance, and calls now see symbols from every file.
        for path, facts, lang in valid:
            method = f"treesitter-{lang}"
            file_key = files[path]
            by_name = by_name_by_path[path]
            for item in facts.get("symbols", ()):
                owner = item.get("owner")
                if owner and by_name.get(owner):
                    key = next((candidate for candidate in by_name[item["name"]]
                                if graph.nodes[candidate].line == item["line"]), None)
                    if key is None and by_name.get(item["name"]):
                        key = by_name[item["name"]][0]
                    if key and key not in by_name[owner]:
                        graph.add_edge(by_name[owner][0], "CONTAINS", key, path, item["line"], method)

            imported_targets = {target for values in imports_by_path.get(path, {}).values()
                                for target in values}

            def resolve_symbol(name: str) -> str | None:
                local = by_name.get(name)
                if local:
                    return local[0]
                imported = [key for target in sorted(imported_targets)
                            for key in symbols_by_path.get(target, [])
                            if graph.nodes[key].name == name]
                if imported:
                    return imported[0]
                global_matches = symbols_by_name.get(name, [])
                if len(global_matches) == 1:
                    return global_matches[0]
                return None

            for item in facts.get("inherits", ()):
                child_keys = by_name.get(item["child"], [])
                base_key = resolve_symbol(item["base"])
                if child_keys and base_key and child_keys[0] != base_key:
                    graph.add_edge(child_keys[0], "INHERITS", base_key, path, item["line"], method)

            for item in facts.get("calls", ()):
                caller_keys = by_name.get(item["caller"]) or [file_key]
                target = resolve_symbol(item["callee"])
                if target is None or target in caller_keys:
                    continue
                for caller_key in caller_keys:
                    graph.add_edge(caller_key, "CALLS", target, path, item["line"], method)


def _resolve_imports(path: str, module: str, all_paths: set[str], lang: str, relative: bool) -> list[str]:
    module = module.strip().strip("\"'`").rstrip(";")
    if not module:
        return []
    base = posixpath.dirname(path)
    spec = LANGUAGE_SPECS.get(lang)
    allowed_extensions = set(spec.extensions) if spec else set(EXTENSION_TO_LANGUAGE)
    if lang in {"typescript", "tsx", "javascript", "vue"}:
        allowed_extensions.update({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".vue"})
    extensions = sorted({ext for ext in EXTENSION_TO_LANGUAGE}, key=len, reverse=True)
    candidate_paths = sorted(p for p in all_paths if p != path and
                             PurePosixPath(p).suffix.casefold() in allowed_extensions)

    def permitted(file_path: str) -> bool:
        return file_path in candidate_paths

    def add_variants(candidate: str) -> list[str]:
        candidate = candidate.replace("\\", "/").strip("/")
        found: list[str] = []
        if candidate in all_paths and permitted(candidate):
            found.append(candidate)
        for ext in extensions:
            if candidate + ext in all_paths and permitted(candidate + ext):
                found.append(candidate + ext)
        for index_name in ("__init__", "index"):
            for ext in extensions:
                if f"{candidate}/{index_name}{ext}" in all_paths and permitted(f"{candidate}/{index_name}{ext}"):
                    found.append(f"{candidate}/{index_name}{ext}")
        return found

    if relative or module.startswith(("./", "../")):
        clean = module.removeprefix("./")
        candidate = posixpath.normpath(posixpath.join(base, clean)) if base else posixpath.normpath(clean)
        found = add_variants(candidate)
        if found:
            return sorted(set(found))
        # Relative import without an extension/prefix.
        if module.startswith("."):
            return sorted(set(add_variants(module)))

    normalized = module
    for prefix in ("crate::", "self::", "super::"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):]
    normalized = normalized.replace("::", "/")
    if lang in {"go", "java", "kotlin", "csharp", "php", "swift", "scala", "dart", "elixir", "hcl", "ruby"}:
        parts = [part for part in normalized.replace("\\", "/").replace(".", "/").split("/") if part]
        alternatives = [parts, normalized.replace(".", "/").split("/")]
    else:
        alternatives = [normalized.split("/")]
    for parts in alternatives:
        if not parts:
            continue
        slices: list[str] = []
        for start in range(0, len(parts)):
            for end in range(len(parts), start, -1):
                suffix = "/".join(parts[start:end])
                if suffix and suffix not in slices:
                    slices.append(suffix)
        for suffix in slices:
            found: list[str] = []
            for file_path in candidate_paths:
                without_ext = file_path
                for ext in extensions:
                    if without_ext.endswith(ext):
                        without_ext = without_ext[: -len(ext)]
                        break
                directory = without_ext.rsplit("/", 1)[0] if "/" in without_ext else ""
                if (without_ext == suffix or without_ext.endswith("/" + suffix)
                        or directory == suffix or directory.endswith("/" + suffix)):
                    found.append(file_path)
            if found:
                return sorted(set(found))
    return []


__all__ = ["LANGUAGE_SPECS", "EXTENSION_TO_LANGUAGE", "LanguageSpec", "UniversalTreeSitterExtractor"]
