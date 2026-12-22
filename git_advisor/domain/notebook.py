"""Pure-stdlib Jupyter notebook parsing for graph extraction, snippets, and documents.

Only input ``source`` fields are kept: outputs (including base64 images), execution counts,
and metadata are discarded. Code cells are converted to a line-number-preserving virtual
Python module; Jupyter magics become comments/pass placeholders while every code line keeps
a mapping to its original notebook cell and cell-local line. Each code cell is sanitized
independently so one broken experimental cell cannot discard the rest of the notebook.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from hashlib import sha256
import json
import re
from typing import Any


NOTEBOOK_SUFFIXES = (".ipynb",)
MAX_NOTEBOOK_BYTES = 8 * 1024 * 1024
PYTHON_CELL_MAGICS = frozenset({
    "time", "timeit", "capture", "prun", "debug", "python", "python3", "pypy",
})
_HELP_RE = re.compile(r"^\??[A-Za-z_][A-Za-z0-9_.]*(?:\?\?|\?)$")
_AWAIT_RE = re.compile(r"^await\s+(.+)$")
_ASSIGN_AWAIT_RE = re.compile(r"^([^=]+?=\s*)await\s+(.+)$")
_PYTHON_LANGUAGES = frozenset({"python", "python2", "python3", "ipython", "ipython3", "py"})


@dataclass(frozen=True)
class NotebookCell:
    index: int
    cell_type: str
    source: str


@dataclass(frozen=True)
class Notebook:
    language: str
    is_python: bool
    cells: tuple[NotebookCell, ...] = ()
    python_source: str = ""
    line_map: dict[int, tuple[int, int]] = field(default_factory=dict)
    markdown: str = ""
    error: str | None = None
    cell_errors: tuple[str, ...] = ()

    def cell_lines(self, cell_index: int) -> list[str]:
        for cell in self.cells:
            if cell.index == cell_index:
                return cell.source.splitlines()
        return []

    def cell_for_line(self, virtual_line: int) -> tuple[int, int] | None:
        return self.line_map.get(virtual_line)


def is_notebook_path(path: str) -> bool:
    return str(path).replace("\\", "/").casefold().endswith(NOTEBOOK_SUFFIXES)


def _text_source(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(str(item) for item in value if isinstance(item, str))
    return ""


def _kernel_language(data: dict[str, Any]) -> str:
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    for key in ("kernelspec", "language_info"):
        section = metadata.get(key) if isinstance(metadata.get(key), dict) else {}
        for field_name in ("language", "name"):
            value = section.get(field_name)
            if isinstance(value, str) and value.strip():
                return value.strip().casefold()
    value = metadata.get("language")
    return value.strip().casefold() if isinstance(value, str) and value.strip() else "python"


def _is_python_language(language: str) -> bool:
    token = language.strip().casefold().replace("-", "").replace("_", "")
    return token in _PYTHON_LANGUAGES or token.startswith(("python", "ipython"))


def _triple_state(line: str, state: str | None) -> str | None:
    """Track a triple-quoted string across lines (enough for embedded SQL/templates)."""
    index = 0
    length = len(line)
    while index < length:
        if state is not None:
            if line.startswith(state, index):
                escapes = 0
                cursor = index - 1
                while cursor >= 0 and line[cursor] == "\\":
                    escapes += 1
                    cursor -= 1
                if escapes % 2 == 0:
                    state = None
                    index += 3
                    continue
            index += 1
            continue
        char = line[index]
        if char == "#":
            break
        if line.startswith('"""', index) or line.startswith("'''", index):
            state = line[index:index + 3]
            index += 3
            continue
        index += 1
    return state


def _clean_code_lines(lines: list[str]) -> list[str]:
    """Replace Jupyter-only syntax with line-preserving Python placeholders.

    Lines inside triple-quoted strings are never rewritten, so SQL/template cells using
    ``%s`` or ``!`` at column zero remain valid Python.
    """
    if not lines:
        return []
    first_stripped = lines[0].lstrip()
    if first_stripped.startswith("%%"):
        magic = first_stripped[2:].strip().split(None, 1)[0].casefold() if first_stripped[2:].strip() else ""
        if magic not in PYTHON_CELL_MAGICS:
            return [f"# {line}" if line.strip() else "#" for line in lines]
    cleaned: list[str] = []
    triple: str | None = None
    for position, line in enumerate(lines):
        stripped = line.lstrip()
        indent = line[:len(line) - len(stripped)]
        if triple is not None:
            cleaned.append(line)
            triple = _triple_state(line, triple)
            continue
        if position == 0 and stripped.startswith("%%"):
            cleaned.append(f"{indent}pass  # {stripped}")
        elif stripped.startswith(("%", "!")) or _HELP_RE.match(stripped):
            cleaned.append(f"{indent}pass  # {stripped}")
        else:
            cleaned.append(line)
            triple = _triple_state(line, triple)
    return cleaned


def _split_comment(line: str) -> tuple[str, str]:
    """Split a line into code and trailing comment, ignoring quotes."""
    quote: str | None = None
    index = 0
    while index < len(line):
        if quote is not None:
            if line[index] == "\\":
                index += 2
                continue
            if line.startswith(quote, index):
                index += len(quote)
                quote = None
                continue
            index += 1
            continue
        char = line[index]
        if char == "#":
            return line[:index], line[index:]
        if line.startswith('"""', index) or line.startswith("'''", index):
            quote = line[index:index + 3]
            index += 3
            continue
        if char in "'\"":
            quote = char
            index += 1
            continue
        index += 1
    return line, ""


def _bracket_delta(text: str) -> int:
    depth = 0
    quote: str | None = None
    index = 0
    while index < len(text):
        if quote is not None:
            if text[index] == "\\":
                index += 2
                continue
            if text.startswith(quote, index):
                index += len(quote)
                quote = None
                continue
            index += 1
            continue
        char = text[index]
        if char == "#":
            break
        if text.startswith('"""', index) or text.startswith("'''", index):
            quote = text[index:index + 3]
            index += 3
            continue
        if char in "'\"":
            quote = char
            index += 1
            continue
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        index += 1
    return depth


def _wrap_top_level_await(lines: list[str]) -> tuple[list[str], bool]:
    """Turn top-level ``await expr`` (including multiline calls) into a call expression."""
    wrapped = list(lines)
    changed = False
    index = 0
    triple: str | None = None
    while index < len(wrapped):
        line = wrapped[index]
        if triple is not None:
            triple = _triple_state(line, triple)
            index += 1
            continue
        if not line or line[0].isspace() or line.lstrip().startswith("#"):
            triple = _triple_state(line, triple)
            index += 1
            continue
        code_part, comment = _split_comment(line)
        stripped = code_part.strip()
        prefix = ""
        expression: str | None = None
        if _AWAIT_RE.match(stripped):
            await_match = _AWAIT_RE.match(stripped)
            expression = await_match.group(1).strip() if await_match else None
        else:
            assign = _ASSIGN_AWAIT_RE.match(stripped)
            if assign:
                prefix = assign.group(1)
                expression = assign.group(2).strip()
        if expression is None:
            triple = _triple_state(line, triple)
            index += 1
            continue
        depth = _bracket_delta(expression)
        continuation = expression.rstrip().endswith("\\")
        end = index
        while (depth > 0 or continuation) and end + 1 < len(wrapped):
            end += 1
            next_code, _next_comment = _split_comment(wrapped[end])
            depth += _bracket_delta(next_code)
            continuation = next_code.rstrip().endswith("\\")
        first_code = f"{prefix}__jupyter_await__({expression}"
        if end == index:
            wrapped[index] = first_code + ")" + comment
        else:
            wrapped[index] = first_code + comment
            last_code, last_comment = _split_comment(wrapped[end])
            wrapped[end] = last_code + ")" + last_comment
        changed = True
        index = end + 1
    return wrapped, changed


def _parse_or_sanitize(lines: list[str]) -> tuple[list[str], str | None]:
    """Final safety net: replace only offending lines so the combined module stays parseable."""
    error: SyntaxError | None = None
    for _ in range(40):
        try:
            ast.parse("\n".join(lines))
            return lines, None
        except SyntaxError as exc:
            error = exc
            lineno = exc.lineno
            if not lineno or lineno < 1 or lineno > len(lines):
                break
            original = lines[lineno - 1]
            stripped = original.lstrip()
            indent = original[:len(original) - len(stripped)]
            replacement = f"{indent}pass  # {stripped}" if stripped else f"{indent}pass"
            if original == replacement:
                break
            lines[lineno - 1] = replacement
    return lines, (f"{error.msg} at line {error.lineno}" if error else "invalid notebook source")


def _prepare_cell(cell: NotebookCell) -> tuple[list[str], str | None]:
    """Sanitize one code cell independently; a still-broken cell becomes comments only."""
    raw_lines = cell.source.splitlines()
    if not raw_lines:
        return [], None
    cleaned = _clean_code_lines(raw_lines)
    wrapped, _changed = _wrap_top_level_await(cleaned)
    try:
        ast.parse("\n".join(wrapped))
        return wrapped, None
    except SyntaxError as exc:
        message = f"cell {cell.index}: {exc.msg} at line {exc.lineno}"
        comments = []
        for line in raw_lines:
            stripped = line.strip()
            comments.append(f"# broken cell {cell.index}: {stripped[:120]}" if stripped else "#")
        return comments, message


def parse_notebook(data: bytes | str | dict[str, Any]) -> Notebook:
    """Parse a .ipynb payload; malformed input returns an empty non-fatal Notebook."""
    try:
        if isinstance(data, bytes):
            raw = data.decode("utf-8-sig", errors="replace")
            payload = json.loads(raw)
        elif isinstance(data, str):
            payload = json.loads(data)
        elif isinstance(data, dict):
            payload = data
        else:
            payload = {}
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return Notebook(language="python", is_python=True, error=f"invalid notebook JSON: {exc}")
    if not isinstance(payload, dict):
        return Notebook(language="python", is_python=True, error="notebook root is not a JSON object")
    language = _kernel_language(payload)
    is_python = _is_python_language(language)
    raw_cells = payload.get("cells") if isinstance(payload.get("cells"), list) else []
    cells: list[NotebookCell] = []
    for index, raw_cell in enumerate(raw_cells, 1):
        if not isinstance(raw_cell, dict):
            continue
        cell_type = str(raw_cell.get("cell_type") or "")
        if cell_type not in {"code", "markdown", "raw"}:
            continue
        cells.append(NotebookCell(index=index, cell_type=cell_type, source=_text_source(raw_cell.get("source"))))
    markdown = "\n\n".join(cell.source.rstrip() for cell in cells if cell.cell_type == "markdown" and cell.source.strip())
    if not is_python:
        return Notebook(language=language, is_python=False, cells=tuple(cells), markdown=markdown)
    virtual_lines: list[str] = []
    line_map: dict[int, tuple[int, int]] = {}
    cell_errors: list[str] = []
    for cell in cells:
        if cell.cell_type != "code":
            continue
        prepared, cell_error = _prepare_cell(cell)
        if cell_error:
            cell_errors.append(cell_error)
        for local_line, line in enumerate(prepared, 1):
            virtual_lines.append(line)
            line_map[len(virtual_lines)] = (cell.index, local_line)
    combined = "\n".join(virtual_lines)
    error: str | None = None
    try:
        ast.parse(combined)
    except SyntaxError as exc:
        virtual_lines, sanitize_error = _parse_or_sanitize(virtual_lines)
        if sanitize_error:
            error = f"combined notebook source: {sanitize_error}"
        else:
            error = None
    return Notebook(
        language=language,
        is_python=True,
        cells=tuple(cells),
        python_source="\n".join(virtual_lines),
        line_map=line_map,
        markdown=markdown,
        error=error,
        cell_errors=tuple(cell_errors),
    )


def notebook_virtual_source(data: bytes | str | dict[str, Any]) -> str:
    return parse_notebook(data).python_source


def notebook_markdown(data: bytes | str | dict[str, Any]) -> str:
    return parse_notebook(data).markdown


def notebook_semantic_fingerprint(data: bytes | str | dict[str, Any]) -> str:
    """Hash only semantic notebook content: code (python_source) plus markdown cells."""
    notebook = parse_notebook(data)
    payload = (notebook.python_source + "\0" + notebook.markdown).encode("utf-8", errors="replace")
    return sha256(payload).hexdigest()


def is_notebook_noise_change(before: bytes | str | dict[str, Any],
                             after: bytes | str | dict[str, Any]) -> bool:
    """True when two .ipynb payloads differ only in outputs/metadata/execution_count."""
    return notebook_semantic_fingerprint(before) == notebook_semantic_fingerprint(after)


def render_virtual_snippet(notebook: Notebook, start_line: int, end_line: int,
                           *, max_cell_lines: int = 40) -> str:
    """Render a virtual-line range as clean notebook cells with cell-local line numbers."""
    source_lines = notebook.python_source.splitlines()
    if not source_lines:
        return ""
    start = max(1, min(start_line, len(source_lines)))
    end = max(start, min(end_line, len(source_lines)))
    rendered: list[str] = []
    current_cell: int | None = None
    code_lines = 0
    cell_cache = {cell.index: cell.source.splitlines() for cell in notebook.cells}
    for virtual_line in range(start, end + 1):
        mapped = notebook.line_map.get(virtual_line)
        cell_number, cell_line = mapped if mapped else (1, virtual_line)
        original = cell_cache.get(cell_number, [])
        text = original[cell_line - 1] if 0 < cell_line <= len(original) else source_lines[virtual_line - 1]
        if cell_number != current_cell:
            rendered.append(f"# cell {cell_number}")
            current_cell = cell_number
        rendered.append(f"{cell_line}\t{text}")
        code_lines += 1
        if code_lines >= max_cell_lines:
            break
    return "\n".join(rendered)


__all__ = [
    "MAX_NOTEBOOK_BYTES",
    "NOTEBOOK_SUFFIXES",
    "Notebook",
    "NotebookCell",
    "is_notebook_noise_change",
    "is_notebook_path",
    "notebook_markdown",
    "notebook_semantic_fingerprint",
    "notebook_virtual_source",
    "parse_notebook",
    "render_virtual_snippet",
]
