"""Zero-checkout federation of multiple local git_advisor SQLite indexes.

Federation reads only `.sqlite` metadata/graphs/imports captured at index time, so a
repository does not need a local Git checkout to participate in cross-repo blast radius.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from git_advisor.core.graph import Graph
from git_advisor.infrastructure.db.uow import SqlAlchemyUoW

SCHEMA = "federation-v1"
EXPORT_KINDS = frozenset({"function", "class", "orm_model", "router", "application"})
EXPORT_LIMIT = 120
_NOISE_ROOTS = frozenset({
    "tests", "test", "testing", "docs", "doc", "benchmarks", "scripts", "fixtures",
    "__pycache__", "node_modules", "vendor", "dist", "build", "examples", "example",
})


def _normalize_name(value: str) -> str:
    return str(value).strip().lower().replace("-", "_").replace(".", "_")


def graph_exports(graph: Graph, limit: int = EXPORT_LIMIT) -> list[dict[str, Any]]:
    """Public top-level symbols from a stored graph (no source checkout required)."""
    exports: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for node in graph.nodes.values():
        if node.kind not in EXPORT_KINDS:
            continue
        name = node.name.rsplit(".", 1)[-1]
        if not name or name.startswith("_") or "." in node.name:
            continue
        key = (name, node.path)
        if key in seen:
            continue
        seen.add(key)
        exports.append({"name": name, "path": node.path, "line": node.line, "kind": node.kind})
        if len(exports) >= limit:
            break
    exports.sort(key=lambda item: (item["name"], item["path"], item["line"]))
    return exports


def derive_packages(settings: dict[str, Any], graph: Graph | None = None) -> list[str]:
    """Package names captured at index time, with a graph-path fallback for old indexes."""
    packages = {_normalize_name(item) for item in (settings.get("packages") or []) if str(item).strip()}
    if not packages and graph is not None:
        for node in graph.nodes.values():
            if node.kind != "file":
                continue
            parts = node.path.replace("\\", "/").split("/")
            if len(parts) < 2:
                continue
            root = parts[1] if parts[0] in {"src", "lib"} and len(parts) > 2 else parts[0]
            if root and not root.startswith(".") and root.casefold() not in _NOISE_ROOTS:
                packages.add(_normalize_name(root))
    return sorted(name for name in packages if name)


def database_metadata(database: Path | str, *, exports_limit: int = EXPORT_LIMIT) -> dict[str, Any]:
    """Load compact metadata for one local SQLite index without touching its repo checkout."""
    path = Path(database)
    with SqlAlchemyUoW(path, read_only=True) as uow:
        rows = uow.snapshots.rows()
        settings = uow.index.settings()
        tip = uow.index.find(None)
        graph = uow.index.graph(tip)
        exports = graph_exports(graph, limit=exports_limit)
        imports = uow.index.cross_imports(str(tip["sha"]))
        return {
            "database": str(path.resolve()),
            "source_name": settings.get("source_name"),
            "paths": settings.get("paths", []),
            "snapshots": len(rows),
            "tip_sha": str(tip["sha"])[:12] if rows else None,
            "tip_sha_full": str(tip["sha"]) if rows else None,
            "issues_count": _issues_count(uow),
            "packages": derive_packages(settings, graph),
            "exports": exports,
            "imports": imports,
            "settings": settings,
        }


def _issues_count(uow: SqlAlchemyUoW) -> int:
    from git_advisor.core.issues import issue_count

    return issue_count(uow.connection)


def list_workspace_indexes(root: Path, *, limit: int = 20) -> list[dict[str, Any]]:
    """Scan a directory for `.sqlite` indexes and return metadata (additive to legacy fields)."""
    found: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.sqlite")):
        try:
            meta = database_metadata(path)
        except Exception:
            continue
        record = {key: meta[key] for key in (
            "database", "source_name", "paths", "snapshots", "tip_sha", "issues_count",
            "packages", "exports",
        )}
        record["exports"] = meta["exports"][:20]
        found.append(record)
        if len(found) >= limit:
            break
    return found


def _workspace_paths(workspace: str | Path, primary: Path | None = None) -> list[Path]:
    target = Path(workspace).expanduser()
    if not target.exists():
        raise ValueError(f"Workspace path not found: {target}")
    paths: list[Path] = []
    if target.is_dir():
        paths = sorted(target.glob("*.sqlite")) + sorted(target.glob("*.sqlite3"))
    elif target.suffix.lower() in {".json", ".yaml", ".yml"}:
        text = target.read_text(encoding="utf-8-sig")
        if target.suffix.lower() in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore
                payload = yaml.safe_load(text)
            except Exception as exc:
                raise ValueError(f"Could not parse workspace config {target}: {exc}") from exc
        else:
            payload = json.loads(text)
        raw_items = payload.get("databases", payload) if isinstance(payload, dict) else payload
        if not isinstance(raw_items, list):
            raise ValueError("Workspace config must be a JSON/YAML list or an object with 'databases'.")
        for item in raw_items:
            value = item.get("database", item.get("path")) if isinstance(item, dict) else item
            if not value:
                continue
            candidate = Path(str(value)).expanduser()
            if not candidate.is_absolute():
                candidate = target.parent / candidate
            paths.append(candidate)
    else:
        paths = [target]
    resolved: list[Path] = []
    seen: set[str] = set()
    primary_key = str(primary.resolve()) if primary else None
    for path in paths:
        key = str(path.resolve())
        if key == primary_key or key in seen:
            continue
        if not path.is_file():
            raise ValueError(f"Workspace database not found: {path}")
        seen.add(key)
        resolved.append(path.resolve())
    return resolved


def resolve_databases(primary: Path | None = None, databases: Iterable[str] | None = None,
                      workspace: str | Path | None = None) -> list[Path]:
    """Normalize explicit `databases` plus optional workspace registry; excludes the primary DB."""
    found: list[Path] = []
    seen: set[str] = set()
    primary_key = str(primary.resolve()) if primary is not None else None
    items: list[Path] = []
    for raw in databases or ():
        if raw is None or not str(raw).strip():
            continue
        items.append(Path(str(raw)).expanduser())
    if workspace:
        items.extend(_workspace_paths(workspace, primary=primary))
    for path in items:
        resolved = path.resolve()
        key = str(resolved)
        if key == primary_key or key in seen:
            continue
        if not resolved.is_file():
            raise ValueError(f"Database not found: {resolved}")
        seen.add(key)
        found.append(resolved)
    return found


def _module_candidates(path: str) -> set[str]:
    norm = path.replace("\\", "/").strip("/")
    for suffix in (".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java", ".cs", ".rb", ".php"):
        if norm.endswith(suffix):
            norm = norm[: -len(suffix)]
            break
    parts = [part for part in norm.split("/") if part]
    if parts and parts[0] in {"src", "lib"} and len(parts) > 1:
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return set()
    full = ".".join(parts)
    candidates = {full}
    if len(parts) >= 2:
        candidates.add(".".join(parts[-2:]))
    return candidates


def _symbol_leaves(symbols: Iterable[str]) -> set[str]:
    leaves: set[str] = set()
    for raw in symbols:
        text = str(raw).strip()
        if not text:
            continue
        leaves.add(text)
        leaves.add(text.replace("::", ".").rsplit(".", 1)[-1])
    return {item for item in leaves if item}


def cross_repo_impact(*, primary_database: Path | None = None, primary_settings: dict[str, Any] | None = None,
                      changed_files: Iterable[str] = (), changed_symbols: Iterable[str] = (),
                      databases: Iterable[str] | None = None,
                      workspace: str | Path | None = None) -> dict[str, Any] | None:
    """Resolve imports in sibling indexes against exports of the changed primary API (zero-checkout)."""
    extras = resolve_databases(primary_database, databases, workspace)
    if not extras:
        return None
    primary_settings = primary_settings or {}
    primary_packages = derive_packages(primary_settings)
    changed_paths = [str(path).replace("\\", "/") for path in changed_files if str(path).strip()]
    changed_symbols_set = _symbol_leaves(changed_symbols)
    changed_modules: set[str] = set()
    for path in changed_paths:
        changed_modules.update(_module_candidates(path))
        if "/" in path:
            changed_modules.add(_normalize_name(path.split("/", 1)[0]))

    repos: list[dict[str, Any]] = []
    for database in extras:
        try:
            meta = database_metadata(database)
        except Exception:
            continue
        exports = {item["name"]: item for item in meta["exports"]}
        affected: list[dict[str, Any]] = []
        seen_affected: set[tuple[str, str, str]] = set()
        for imp in meta["imports"]:
            module = str(imp.get("module") or "")
            imported = str(imp.get("imported") or "")
            top = module.split(".", 1)[0]
            package_match = (
                top in primary_packages
                or any(module == pkg or module.startswith(pkg + ".") for pkg in primary_packages)
                or any(module == cm or cm.startswith(module + ".") or module.startswith(cm + ".") for cm in changed_modules)
            )
            if not package_match:
                continue
            leaf = imported.rsplit(".", 1)[-1] if imported else ""
            symbol_match = bool(leaf and leaf in changed_symbols_set)
            module_match = any(module == cm or cm.startswith(module + ".") or module.startswith(cm + ".") for cm in changed_modules)
            if imported and not (symbol_match or module_match):
                continue
            if not imported and not module_match:
                # `import pkg` is affected only when the changed API belongs to that package.
                if not any(top == pkg or module == pkg or module.startswith(pkg + ".") for pkg in primary_packages):
                    continue
            if not (symbol_match or module_match):
                continue
            key = (str(imp["path"]), module, imported)
            if key in seen_affected:
                continue
            seen_affected.add(key)
            export = exports.get(leaf) if leaf else None
            affected.append({
                "path": imp["path"], "line": imp["line"], "module": module,
                "imported": imported, "matched_symbol": leaf or None,
                "target_symbol": export.get("name") if export else None,
                "target_file": export.get("path") if export else None,
                "match": "imported_symbol" if symbol_match else "changed_module",
            })
        if affected:
            repos.append({
                "database": meta["database"], "source_name": meta["source_name"],
                "tip_sha": meta["tip_sha"], "packages": meta["packages"],
                "affected_files": sorted({item["path"] for item in affected}),
                "affected_symbols": sorted({item["imported"] for item in affected if item["imported"]}),
                "affected": affected[:25],
            })
    return {"schema": SCHEMA, "databases_checked": len(extras), "repos": repos}
