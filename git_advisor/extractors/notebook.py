"""Jupyter notebook extractor helpers: SQLite-free .ipynb JSON -> Python AST."""

from __future__ import annotations

import ast

from git_advisor.domain.notebook import (
    MAX_NOTEBOOK_BYTES,
    Notebook,
    is_notebook_noise_change,
    is_notebook_path,
    notebook_markdown,
    notebook_semantic_fingerprint,
    notebook_virtual_source,
    parse_notebook,
    render_virtual_snippet,
)


def parse_notebook_tree(raw: bytes | str | dict) -> ast.Module | SyntaxError | None:
    """Return a parsed Python module for a Python notebook, None for a non-Python notebook."""
    notebook = parse_notebook(raw)
    if not notebook.is_python:
        return None
    source = notebook.python_source
    if not source.strip():
        return ast.parse("")
    try:
        return ast.parse(source)
    except SyntaxError as error:
        return error


__all__ = [
    "MAX_NOTEBOOK_BYTES",
    "Notebook",
    "is_notebook_noise_change",
    "is_notebook_path",
    "notebook_markdown",
    "notebook_semantic_fingerprint",
    "notebook_virtual_source",
    "parse_notebook",
    "parse_notebook_tree",
    "render_virtual_snippet",
]
