"""Query-time detection of dynamic dispatch boundaries on top-K advisory files."""

import ast
import re

from git_advisor.advisor.freshness import read_sources


_DYNAMIC_SUFFIXES = (".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
_JS_EMIT_SITE_RE = re.compile(r"\.(?:emit|trigger)\(\s*")
_JS_IMPORT_SITE_RE = re.compile(r"\b(?:import|require)\(\s*")
_JS_BRACKET_SITE_RE = re.compile(r"\b(?:handlers|routes|actions)\[\s*")
_JS_STRING_ARG_RE = re.compile(r"""(['"])([A-Za-z0-9_./:-]+)\1""")


def format_dynamic_warning(item: dict) -> str:
    return f"dynamic:{item['kind']}@{item['path']}:{item['line']}(key={item['key']!r})"


def graph_file_has_edges(graph, path: str) -> bool:
    """True when any non-CONTAINS edge touches a node belonging to `path`."""
    for edge in graph.edges.values():
        if edge.relation == "CONTAINS":
            continue
        source_node = graph.nodes.get(edge.source)
        target_node = graph.nodes.get(edge.target)
        if (source_node is not None and source_node.path == path) or (
                target_node is not None and target_node.path == path):
            return True
    return False


def _findings(path: str, items: list[tuple[str, int, str]]) -> list[dict]:
    unique = {(kind, line, key): {"kind": kind, "path": path.replace("\\", "/"), "line": line, "key": key}
              for kind, line, key in items if key}
    return sorted(unique.values(), key=lambda row: (row["line"], row["kind"], row["key"]))


def _detect_python(path: str, source: str) -> list[dict]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    found: list[tuple[str, int, str]] = []

    def constant_str(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        call_name = ""
        if isinstance(func, ast.Name):
            call_name = func.id
        elif isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name):
                call_name = f"{func.value.id}.{func.attr}"
            if func.attr == "emit" and node.args:
                key = constant_str(node.args[0])
                if key is not None:
                    found.append(("emit", node.lineno, key))
        if call_name in {"getattr", "setattr"} and len(node.args) >= 2:
            key = constant_str(node.args[1])
            if key is not None:
                found.append((call_name, node.lineno, key))
        elif call_name in {"importlib.import_module", "__import__"} and node.args:
            key = constant_str(node.args[0])
            if key is not None:
                found.append((call_name.rsplit(".", 1)[-1], node.lineno, key))
        elif (isinstance(func, ast.Subscript) and isinstance(func.value, ast.Call)
              and isinstance(func.value.func, ast.Name) and func.value.func.id == "globals"):
            key = constant_str(func.slice)
            if key is not None:
                found.append(("globals", node.lineno, key))
        elif isinstance(func, ast.Subscript):
            key = constant_str(func.slice)
            if key is not None:
                found.append(("subscript_call", node.lineno, key))
    return _findings(path, found)


def _mask_js_comments_and_strings(source: str) -> str:
    """Replace JS/TS comments and string contents with spaces while preserving offsets and newlines."""
    out: list[str] = []
    index, length = 0, len(source)
    quote: str | None = None
    while index < length:
        char = source[index]
        nxt = source[index + 1] if index + 1 < length else ""
        if quote:
            if char == "\\" and index + 1 < length:
                out.append(" ")
                out.append("\n" if nxt == "\n" else " ")
                index += 2
                continue
            if char == quote:
                out.append(char)
                quote = None
            else:
                out.append("\n" if char == "\n" else " ")
            index += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            out.append(char)
            index += 1
            continue
        if char == "/" and nxt == "/":
            newline = source.find("\n", index)
            if newline == -1:
                out.append(" " * (length - index))
                break
            out.append(" " * (newline - index))
            out.append("\n")
            index = newline + 1
            continue
        if char == "/" and nxt == "*":
            end = source.find("*/", index + 2)
            block = source[index:end + 2] if end != -1 else source[index:]
            out.extend("\n" if ch == "\n" else " " for ch in block)
            index = (end + 2) if end != -1 else length
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _detect_js(path: str, source: str) -> list[dict]:
    masked = _mask_js_comments_and_strings(source)
    found: list[tuple[str, int, str]] = []
    for pattern, kind, needs_bracket_call in (
        (_JS_EMIT_SITE_RE, "emit", False),
        (_JS_IMPORT_SITE_RE, "dynamic_import", False),
        (_JS_BRACKET_SITE_RE, "subscript_call", True),
    ):
        for match in pattern.finditer(masked):
            arg_match = _JS_STRING_ARG_RE.match(source, match.end())
            if not arg_match:
                continue
            if needs_bracket_call:
                tail = masked[arg_match.end():arg_match.end() + 24]
                if not re.match(r"\s*\]\s*\(", tail):
                    continue
            line = source.count("\n", 0, match.start()) + 1
            found.append((kind, line, arg_match.group(2)))
    return _findings(path, found)


def detect_dynamic_boundaries(path: str, source: str) -> list[dict]:
    if path.endswith(".py"):
        return _detect_python(path, source)
    if path.endswith(_DYNAMIC_SUFFIXES[1:]):
        return _detect_js(path, source)
    return []


def scan_dynamic_boundaries(index, graph, sha: str, focus_paths: list[str], *,
                            low_confidence: bool = False) -> list[dict]:
    """Inspect only top-K files lacking static edges (or when grounding confidence is low)."""
    candidates = [
        path for path in dict.fromkeys(focus_paths)
        if path.endswith(_DYNAMIC_SUFFIXES)
        and (low_confidence or not graph_file_has_edges(graph, path))
    ][:5]
    if not candidates:
        return []
    sources = read_sources(index, sha, candidates)
    warnings: list[dict] = []
    for path, text in sources.items():
        warnings.extend(detect_dynamic_boundaries(path, text))
    return warnings[:8]
