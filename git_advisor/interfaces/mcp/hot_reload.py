"""Hot-reload changed package modules in long-lived MCP server processes.

The MCP server is intentionally long-lived, so editing git_advisor source files while it is
running can leave stale modules in ``sys.modules``. Before serving requests, this reloader
compares package source fingerprints, finds loaded modules affected by changes, and reloads
them in dependency order (dependencies before dependents). Deleted modules are evicted.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys
import threading
from types import ModuleType
from typing import Iterable


class ModuleReloader:
    """Reload changed modules of one package and their loaded dependents."""

    def __init__(self, package_name: str, package_root: Path, *, exclude: Iterable[str] = ()):
        self.package_name = package_name
        self.package_root = Path(package_root).resolve()
        self.exclude = frozenset(exclude)
        self._lock = threading.Lock()
        self._fingerprints = self._scan()

    def _module_files(self) -> dict[str, Path]:
        files: dict[str, Path] = {}
        for path in sorted(self.package_root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(self.package_root).with_suffix("")
            parts = list(rel.parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
                name = self.package_name + (("." + ".".join(parts)) if parts else "")
            else:
                name = self.package_name + "." + ".".join(parts)
            files[name] = path
        return files

    def _scan(self) -> dict[str, tuple[int, int]]:
        fingerprints: dict[str, tuple[int, int]] = {}
        for name, path in self._module_files().items():
            try:
                stat = path.stat()
            except OSError:
                continue
            fingerprints[name] = (stat.st_mtime_ns, stat.st_size)
        return fingerprints

    def _loaded_modules(self) -> dict[str, ModuleType]:
        loaded: dict[str, ModuleType] = {}
        prefix = self.package_name + "."
        for name, mod in list(sys.modules.items()):
            if not (name == self.package_name or name.startswith(prefix)):
                continue
            if name in self.exclude or getattr(mod, "__name__", None) != name:
                continue
            file_name = getattr(mod, "__file__", None)
            if not file_name:
                continue
            try:
                Path(file_name).resolve().relative_to(self.package_root)
            except (OSError, ValueError):
                continue
            loaded[name] = mod
        return loaded

    @staticmethod
    def _module_dependencies(module: ModuleType, loaded: set[str]) -> set[str]:
        file_name = getattr(module, "__file__", None)
        if not file_name:
            return set()
        try:
            text = Path(file_name).read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(text)
        except (OSError, SyntaxError):
            return set()

        package = getattr(module, "__package__", "") or ""
        found: set[str] = set()

        def add(name: str | None) -> None:
            if not name:
                return
            name = name.strip(".")
            if name in loaded:
                found.add(name)
            # Importing a submodule also pulls in its loaded parent packages.
            parent = name
            while "." in parent:
                parent = parent.rsplit(".", 1)[0]
                if parent in loaded:
                    found.add(parent)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module_name = node.module or ""
                if node.level:
                    parts = package.split(".") if package else []
                    drop = node.level - 1
                    if drop > len(parts):
                        parts = []
                    elif drop:
                        parts = parts[:-drop]
                    if module_name:
                        parts.append(module_name)
                    module_name = ".".join(parts)
                add(module_name)
                for alias in node.names:
                    if alias.name != "*":
                        add(f"{module_name}.{alias.name}" if module_name else alias.name)
        return found

    @staticmethod
    def _topological(nodes: set[str], dependencies: dict[str, set[str]]) -> list[str]:
        ordered: list[str] = []
        visiting: set[str] = set()
        done: set[str] = set()

        def visit(name: str) -> None:
            if name in done or name in visiting:
                return
            visiting.add(name)
            for dependency in sorted(dependencies.get(name, set()) & nodes):
                visit(dependency)
            visiting.remove(name)
            done.add(name)
            ordered.append(name)

        for name in sorted(nodes):
            visit(name)
        return ordered

    def refresh(self) -> list[str]:
        """Reload changed modules and their dependents; return reloaded module names."""
        with self._lock:
            current = self._scan()
            changed = {name for name, sig in current.items() if self._fingerprints.get(name) != sig}
            removed = {name for name in self._fingerprints if name not in current}
            self._fingerprints = current
            if not changed and not removed:
                return []

            for name in sorted(removed):
                sys.modules.pop(name, None)

            loaded = self._loaded_modules()
            loaded_names = set(loaded)
            dependencies = {name: self._module_dependencies(mod, loaded_names) for name, mod in loaded.items()}

            affected = changed & loaded_names
            queue = list(affected)
            while queue:
                current_name = queue.pop()
                for name, deps in dependencies.items():
                    if name not in affected and current_name in deps:
                        affected.add(name)
                        queue.append(name)

            reloaded: list[str] = []
            for name in self._topological(affected, dependencies):
                module = loaded.get(name)
                if module is None:
                    continue
                importlib.reload(module)
                reloaded.append(name)
            return reloaded or sorted(changed)
