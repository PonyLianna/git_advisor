"""Typer entry point; legacy argument parser retained for compatibility helpers."""

from git_advisor.cli.common import save_embedding_result, save_space
from git_advisor.cli.main import arguments, query_index
from git_advisor.interfaces.cli.main import run as main

__all__ = ["arguments", "main", "query_index", "save_embedding_result", "save_space"]

if __name__ == "__main__":
    raise SystemExit(main())
