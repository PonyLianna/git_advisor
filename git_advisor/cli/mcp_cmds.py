"""MCP server and installer CLI commands."""

import argparse
from pathlib import Path


def add_commands(commands, parser):
    install_cmd = commands.add_parser("install", help="register the MCP server in a coding agent config")
    install_cmd.add_argument("--target", required=True, choices=("antigravity", "claude", "codex", "cursor", "hermes"),
                             help="coding agent config to update")
    install_cmd.add_argument("--dry-run", action="store_true", help="show planned changes without writing files")
    install_cmd.add_argument("--install-hook", "--post-commit-hook", dest="install_hook", action="store_true",
                             help="install a non-blocking post-commit auto-index hook in the current repo")
    install_cmd.add_argument("--pre-commit-gate", action="store_true",
                             help="install a pre-commit hook running the fast gate --staged check")
    install_cmd.add_argument("--preset", choices=("minimal", "review", "refactor", "full"), default="review",
                             help="MCP tool preset to register (default review)")
    install_cmd.add_argument("--repo", type=Path, default=None,
                             help="repository for hooks (defaults to current directory)")
    mcp_cmd = commands.add_parser("mcp-serve", help="start a zero-dependency stdio MCP server exposing git_advisor tools to coding agents")
    mcp_cmd.add_argument("--scope", default=".", help="default repository-relative scope for tool calls")
    mcp_cmd.add_argument("--read-only", action="store_true", help="expose only read-only planning tools (disable sandboxed test execution)")
    mcp_cmd.add_argument("--preset", choices=("minimal", "review", "refactor", "full"), default="full",
                         help="tool exposure preset (default full)")


def run_install(args: argparse.Namespace):
    from git_advisor.cli.install import install

    return install(args.target, dry_run=args.dry_run, with_hook=args.install_hook, repo_dir=args.repo,
                   preset=args.preset, with_gate=args.pre_commit_gate)


def run_mcp_serve(args: argparse.Namespace) -> int:
    from git_advisor.advisor import serve_stdio

    default_db = args.db if args.db.is_file() else None
    return serve_stdio(default_db, default_scope=args.scope, read_only=args.read_only,
                       preset=getattr(args, "preset", "full"))
