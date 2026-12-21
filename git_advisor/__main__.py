"""CLI entry point for `python -m git_advisor` and the `git-advisor` script."""

from git_advisor.interfaces.cli.main import run as main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())
