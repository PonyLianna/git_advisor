"""Shared filesystem and git subprocess utilities for benchmark scripts."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess


def git_run(repo: Path, *args: str) -> str:
    """Run a git command inside `repo` and return stripped stdout."""
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def rmtree_force(path: Path) -> None:
    """Remove a directory tree, clearing read-only bits on Windows git objects."""
    if not path.exists():
        return

    def _onerror(func, target, _exc):
        try:
            Path(target).chmod(0o700)
            func(target)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_onerror)
