"""Interactive viewer CLI command."""

import argparse
from pathlib import Path

from .common import nonnegative


def add_commands(commands, parser):
    view = commands.add_parser("view", help="open the interactive repository graph in your browser")
    view.add_argument("--port", type=nonnegative, default=0, help="localhost port (defaults to a free port)")
    view.add_argument("--no-open", action="store_true", help="print the address without opening a browser")
    view.add_argument("--forecast-only", action="store_true", help="serve only the read-only forecast API")
    view.add_argument("--reuse-checks", type=Path, help="load verified reuse examples from a benchmark report")

def run_view(args: argparse.Namespace) -> int:
    from git_advisor.viewer import serve

    if args.port > 65535:
        raise ValueError("The port must be between 0 and 65535.")
    serve(args.db, args.port, not args.no_open, forecast_only=args.forecast_only, reuse_checks=args.reuse_checks)
    return 0
