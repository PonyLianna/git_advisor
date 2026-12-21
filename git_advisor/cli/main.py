"""CLI entry point: assembles command modules and dispatches core vs research commands."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

from git_advisor.core.index import Index
from git_advisor.core.index_cache import resolve_database
from git_advisor.core.source import cache_documents
from . import core_cmds, mcp_cmds, research_cmds, viewer_cmds
from .common import positive, nonnegative, save_space  # noqa: F401 (compat re-exports)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m git_advisor", description="Inspect Git architecture and its history.")
    parser.add_argument("--db", type=Path, default=None,
                        help="local SQLite index (default: ./.git-advisor.sqlite if present, else ~/.git-advisor/indexes)")
    commands = parser.add_subparsers(dest="command", required=True)
    core_cmds.add_commands(commands, parser)
    mcp_cmds.add_commands(commands, parser)
    viewer_cmds.add_commands(commands, parser)
    research_cmds.add_commands(commands, parser)
    return parser.parse_args(argv)


def query_index(index: Index, args: argparse.Namespace):
    if args.command in core_cmds.CORE_QUERY_COMMANDS:
        return core_cmds.query_index(index, args)
    return research_cmds.query_index(index, args)


def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    if args.command not in {"census", "install"}:
        args.db = resolve_database(args.db, args.command, getattr(args, "repo", None))
    try:
        if args.command in {"index", "census"} or (args.command == "mine-outcomes" and args.cache):
            result = core_cmds.run_top_level(args)
        elif args.command == "install":
            result = mcp_cmds.run_install(args)
        elif args.command == "mcp-serve":
            return mcp_cmds.run_mcp_serve(args)
        elif args.command == "view":
            return viewer_cmds.run_view(args)
        else:
            handled, result = research_cmds.run_special(args)
            if not handled:
                if args.command == "project-space" and args.load_documents:
                    cache_documents(args.db, args.revision)
                uri = args.db.resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True)) as connection:
                    connection.execute("BEGIN")
                    result = query_index(Index(connection), args)
                if args.command in {"verify-refactor", "agent-loop"}:
                    result = core_cmds.finalize(args, result)
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"git_advisor: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
