"""Safely clean local benchmark/pilot caches, including read-only Git objects on Windows."""

import argparse
import os
from pathlib import Path
import shutil
import stat
import sys


DEFAULT_NAMES = (".benchmark_cache", ".pilot")


def _make_writable(function, path, exc_info) -> None:
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        function(path)
    except OSError:
        raise


def _clear_readonly_tree(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        for name in filenames:
            target = Path(dirpath) / name
            try:
                os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass


def remove_tree(path: Path, *, dry_run: bool = False) -> dict:
    if not path.exists():
        return {"path": str(path), "removed": False, "bytes": 0}
    size = 0
    for dirpath, _, filenames in os.walk(path, onerror=lambda _err: None):
        for name in filenames:
            try:
                size += (Path(dirpath) / name).stat().st_size
            except OSError:
                pass
    if dry_run:
        return {"path": str(path), "removed": False, "dry_run": True, "bytes": size}
    _clear_readonly_tree(path)
    shutil.rmtree(path, onerror=_make_writable)
    return {"path": str(path), "removed": True, "bytes": size}


def clean(root: Path, names: tuple[str, ...] = DEFAULT_NAMES, *, dry_run: bool = False) -> dict:
    results = [remove_tree(root / name, dry_run=dry_run) for name in names]
    return {"root": str(root.resolve()), "dry_run": dry_run, "cleaned": results,
            "total_bytes": sum(item["bytes"] for item in results)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="repository root (default: cwd)")
    parser.add_argument("--path", action="append", dest="names", help="cache path to remove (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="report sizes without deleting")
    args = parser.parse_args(argv)
    names = tuple(args.names) if args.names else DEFAULT_NAMES
    import json
    print(json.dumps(clean(args.root, names, dry_run=args.dry_run), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
