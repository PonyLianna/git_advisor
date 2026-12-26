"""Typed MCP tools (Pydantic input schemas) and registry — adapters over domain services."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, ClassVar, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from git_advisor.domain.contracts import (
    AdviseQuery,
    ExploreQuery,
    GateQuery,
    OptimizeQuery,
    SelectTestsQuery,
    VerifyRefactorQuery,
)
from git_advisor.domain.normalization import PathNormalizer
from git_advisor.infrastructure.db.uow import SqlAlchemyUoW


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class IndexedArgs(ToolArgs):
    database: str | None = Field(default=None, description="Optional path to a git_advisor SQLite index.")


class ListIndexesArgs(ToolArgs):
    root_dir: str | None = Field(default=None, description="Directory to scan for .sqlite indexes (defaults to configured database dir, cwd, and ~/.git-advisor/indexes).")
    repo_path: str | None = Field(default=None, description="Optional repository path to match an existing SQLite index immediately.")
    limit: int = Field(default=20, ge=1, le=50)


class SyncIndexArgs(ToolArgs):
    repo_path: str = Field(min_length=1, description="Local path or Git URL of the repository to index or incrementally sync.")
    database: str | None = Field(default=None, description="Optional target .sqlite path (defaults to <repo>/.git-advisor.sqlite if present, else ~/.git-advisor/indexes/<slug>.sqlite).")
    ref: str = Field(default="HEAD", description="Git ref to index or sync.")
    limit: int | None = Field(default=None, ge=1, description="Optional maximum commit count for initial indexing.")
    paths: list[str] = Field(default_factory=list, description="Optional repository-relative path prefixes to index.")
    exclude: list[str] = Field(default_factory=list, description="Optional exclude globs.")
    scip: str | None = Field(default=None, description="Optional SCIP index file for compiler-verified overlay edges.")


class AdviseArgs(IndexedArgs, AdviseQuery):
    llm_context: bool = True
    databases: list[str] = Field(default_factory=list, description="Optional sibling .sqlite indexes for zero-checkout cross-repo blast radius.")
    workspace: str | None = Field(default=None, description="Optional git-advisor-workspace.json or directory with sibling indexes.")


class ExploreArgs(IndexedArgs, ExploreQuery):
    pass


class OptimizeStructureArgs(IndexedArgs, OptimizeQuery):
    llm_context: bool = True


class SelectTestsArgs(IndexedArgs, SelectTestsQuery):
    pass


class GateArgs(IndexedArgs, GateQuery):
    risk: str | None = None


class VerifyRefactorArgs(IndexedArgs, VerifyRefactorQuery):
    pass


class AgentLoopArgs(IndexedArgs):
    candidate_id: str | None = None
    scope: str = "."
    revision: str | None = None
    ollama_model: str | None = None
    max_attempts: int = Field(default=3, ge=1, le=10)
    test_cmd: list[str] | None = None
    record: bool = True
    memory_hub: str | None = None


@dataclass(frozen=True)
class ToolContext:
    database: Path | None
    default_scope: str
    read_only: bool


class RecoverableToolGuidance(ValueError):
    """Expected agent-correctable condition: structured guidance with isError False."""

    def __init__(self, status: str, message: str, guidance: str):
        super().__init__(message)
        self.status = status
        self.guidance = guidance


A = TypeVar("A", bound=ToolArgs)
IA = TypeVar("IA", bound=IndexedArgs)


def _resolve_db(args: ToolArgs, context: ToolContext) -> Path:
    raw = getattr(args, "database", None)
    if raw is not None:
        db = Path(raw.strip())
    elif context.database is not None:
        db = context.database
    else:
        raise RecoverableToolGuidance(
            "missing_database",
            "No default --db configured; pass `database` pointing to a git_advisor .sqlite index.",
            "Call git_advisor_list_indexes (scans ~/.git-advisor/indexes and cwd; pass repo_path for instant match) "
            "or call git_advisor_sync with repo_path to build/update an index, then retry with database=<path>.",
        )
    if not db.is_file():
        raise RecoverableToolGuidance(
            "not_indexed",
            f"SQLite index not found: {db}",
            "Call git_advisor_sync with repo_path (or run `git-advisor index <repo> --db <path>`), "
            "or pass database from git_advisor_list_indexes.",
        )
    return db


def _check_scope(db: Path, revision: str | None, scope: str) -> None:
    if scope == ".":
        return
    with SqlAlchemyUoW(db, read_only=True) as uow:
        try:
            row = uow.index.find(revision)
        except ValueError as exc:
            raise RecoverableToolGuidance(
                "not_indexed", str(exc),
                "Call git_advisor_list_indexes or omit `revision` to use the indexed tip.",
            ) from exc
        graph = uow.index.graph(row)
    scope_prefix = scope + "/"
    if not any(node.kind == "file" and (node.path == scope or node.path.startswith(scope_prefix))
               for node in graph.nodes.values()):
        raise RecoverableToolGuidance(
            "not_indexed",
            f"No indexed files under scope {scope!r}.",
            "Use scope '.' or a repository-relative directory present in the index; "
            "call git_advisor_list_indexes to inspect indexed paths.",
        )


class BaseTool(ABC, Generic[A]):
    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[ToolArgs]]
    read_only: ClassVar[bool] = True

    def schema(self) -> dict:
        schema = self.input_model.model_json_schema()
        schema["type"] = "object"
        schema.setdefault("properties", {})
        schema["annotations"] = {
            "readOnlyHint": self.read_only,
            "destructiveHint": False,
            "idempotentHint": self.read_only,
            "openWorldHint": False,
        }
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": schema,
            "annotations": schema["annotations"],
        }

    def parse(self, arguments: dict) -> A:
        return self.input_model.model_validate(arguments or {})  # type: ignore[return-value]

    @abstractmethod
    def execute(self, args: A, context: ToolContext) -> dict: ...


class IndexedTool(BaseTool[IA], ABC):
    """Base MCP tool that resolves the SQLite index, validates scope, and provides a UoW factory."""

    def _uow_read_only(self, args: IA) -> bool:
        return self.read_only

    def execute(self, args: IA, context: ToolContext) -> dict:
        db = _resolve_db(args, context)
        scope = PathNormalizer.normalize(getattr(args, "scope", "."))
        _check_scope(db, getattr(args, "revision", None), scope)
        ro = self._uow_read_only(args)
        return self.run(args, scope, lambda: SqlAlchemyUoW(db, read_only=ro))

    @abstractmethod
    def run(self, args: IA, scope: str, uow_factory: Callable[[], SqlAlchemyUoW]) -> dict: ...


class ListIndexesTool(BaseTool[ListIndexesArgs]):
    name = "git_advisor_list_indexes"
    description = "List available git_advisor SQLite indexes (scanning root_dir, default db dir, cwd, and ~/.git-advisor/indexes) with optional repo_path lookup."
    input_model = ListIndexesArgs

    def execute(self, args: ListIndexesArgs, context: ToolContext) -> dict:
        from git_advisor.application.federation import list_workspace_indexes
        from git_advisor.core.index_cache import cache_dir, cache_path

        scan_dirs: list[Path] = []
        if args.root_dir:
            root = Path(args.root_dir).expanduser().resolve()
            if not root.is_dir():
                raise ValueError(f"Directory not found: {root}")
            scan_dirs.append(root)
        else:
            if context.database is not None and context.database.is_file():
                scan_dirs.append(context.database.parent.resolve())
            cwd = Path(".").resolve()
            if cwd.is_dir() and cwd not in scan_dirs:
                scan_dirs.append(cwd)
            cached_root = cache_dir().expanduser()
            if cached_root.is_dir():
                resolved_cache = cached_root.resolve()
                if resolved_cache not in scan_dirs:
                    scan_dirs.append(resolved_cache)

        if args.repo_path:
            repo_dir = Path(args.repo_path).expanduser()
            if repo_dir.is_dir():
                resolved_repo = repo_dir.resolve()
                if resolved_repo not in scan_dirs:
                    scan_dirs.insert(0, resolved_repo)

        seen_db: set[str] = set()
        found: list[dict] = []
        for directory in scan_dirs:
            for item in list_workspace_indexes(directory, limit=args.limit):
                db_key = str(Path(item["database"]).resolve())
                if db_key in seen_db:
                    continue
                seen_db.add(db_key)
                found.append(item)
                if len(found) >= args.limit:
                    break
            if len(found) >= args.limit:
                break

        matched_database: str | None = None
        if args.repo_path:
            target_repo = Path(args.repo_path).expanduser().resolve()
            target_norm = str(target_repo).replace("\\", "/").casefold()
            expected_cache = str(cache_path(target_repo).resolve()).casefold()
            local_db = target_repo / ".git-advisor.sqlite"
            for item in found:
                db_resolved = str(Path(item["database"]).resolve()).casefold()
                src = str(item.get("source") or "").replace("\\", "/").casefold()
                if (
                    db_resolved == expected_cache
                    or (local_db.is_file() and db_resolved == str(local_db.resolve()).casefold())
                    or src == target_norm
                    or src.endswith("/" + target_repo.name.casefold())
                ):
                    matched_database = item["database"]
                    break

        return {
            "root_dir": str(scan_dirs[0]) if scan_dirs else str(Path(".").resolve()),
            "searched_dirs": [str(d) for d in scan_dirs],
            "default_database": str(context.database.resolve()) if context.database and context.database.is_file() else None,
            "matched_database": matched_database,
            "count": len(found),
            "indexes": found,
        }


class SyncIndexTool(BaseTool[SyncIndexArgs]):
    name = "git_advisor_sync"
    description = "Ensure a local SQLite index exists and is synced to HEAD (creates or incrementally syncs in ~/.git-advisor/indexes/ or explicit database path) without shell commands."
    input_model = SyncIndexArgs
    read_only = False

    def execute(self, args: SyncIndexArgs, context: ToolContext) -> dict:
        from git_advisor.application.indexing import IndexingService
        from git_advisor.core.index_cache import cache_path, cache_path_for_source

        repo_raw = args.repo_path.strip()
        repo_path = Path(repo_raw).expanduser()
        if args.database:
            db = Path(args.database).expanduser().resolve()
        elif repo_path.is_dir() and (repo_path / ".git-advisor.sqlite").is_file():
            db = (repo_path / ".git-advisor.sqlite").resolve()
        elif repo_path.is_dir():
            db = cache_path(repo_path).resolve()
        else:
            db = cache_path_for_source(repo_raw).resolve()
        db.parent.mkdir(parents=True, exist_ok=True)
        scip_path = Path(args.scip).expanduser().resolve() if args.scip else None
        service = IndexingService(lambda: SqlAlchemyUoW(db, read_only=False))
        if db.is_file():
            try:
                synced = service.sync(db, repo_raw, ref=args.ref, scip=scip_path)
                return synced | {"database": str(db), "mode": "sync", "freshness": "current"}
            except ValueError:
                pass
        indexed = service.index(
            repo_raw, ref=args.ref, limit=args.limit, paths=tuple(args.paths),
            excludes=tuple(args.exclude), scip=scip_path, database=db,
        )
        return indexed | {"database": str(db), "mode": "index", "freshness": "current"}


class AdviseTool(IndexedTool[AdviseArgs]):
    name = "git_advisor_advise"
    description = "Forecast affected files, blast radius, and shift-aware regression risk from a natural-language change intent."
    input_model = AdviseArgs

    def run(self, args: AdviseArgs, scope: str, uow_factory: Callable[[], SqlAlchemyUoW]) -> dict:
        from git_advisor.application.advise import AdviseService

        result = AdviseService(uow_factory).advise(
            args.intent, revision=args.revision, scope=scope, top_k=args.top_k,
            anchors=tuple(args.anchors), include_llm_context=args.llm_context,
            include_snippets=args.include_snippets, max_tokens=args.max_tokens,
            databases=tuple(args.databases), workspace=args.workspace,
        )
        return result["llm_context"] if args.llm_context else result


class ExploreTool(IndexedTool[ExploreArgs]):
    name = "git_advisor_explore"
    description = "Single-call code navigation: ranked definitions with numbered snippets, 1-2 hop callers/callees, local + cross-repo blast radius, and minimal test hints."
    input_model = ExploreArgs

    def run(self, args: ExploreArgs, scope: str, uow_factory: Callable[[], SqlAlchemyUoW]) -> dict:
        from git_advisor.application.explore import ExploreService

        return ExploreService(uow_factory).explore(
            query=args.query, symbol=args.symbol, file=args.file, revision=args.revision,
            scope=scope, max_tokens=args.max_tokens, databases=tuple(args.databases),
            workspace=args.workspace,
        )


class OptimizeStructureTool(IndexedTool[OptimizeStructureArgs]):
    name = "git_advisor_optimize_structure"
    description = "Detect AST-body code clones, unreferenced dead functions, misplaced files, and import cycles, ranked by risk-adjusted utility."
    input_model = OptimizeStructureArgs

    def run(self, args: OptimizeStructureArgs, scope: str, uow_factory: Callable[[], SqlAlchemyUoW]) -> dict:
        from git_advisor.application.audit.service import AuditService

        result = AuditService(uow_factory).optimize(
            revision=args.revision, scope=scope, scopes=tuple(args.scopes),
            exclude=tuple(args.exclude), frozen_paths=tuple(args.frozen_paths),
            profile=args.profile, limit=args.limit, include_llm_context=args.llm_context,
        )
        return result["llm_context"] if args.llm_context else result


class SelectTestsTool(IndexedTool[SelectTestsArgs]):
    name = "git_advisor_select_tests"
    description = "Select minimal targeted regression test files covering touched files, symbols, or an optimize-structure candidate ID."
    input_model = SelectTestsArgs

    def run(self, args: SelectTestsArgs, scope: str, uow_factory: Callable[[], SqlAlchemyUoW]) -> dict:
        from git_advisor.application.test_selector import TestSelectorService

        return TestSelectorService(uow_factory).select(
            touched_files=tuple(args.touched_files), touched_symbols=tuple(args.touched_symbols),
            candidate_id=args.candidate_id, intent=args.intent, revision=args.revision,
            scope=scope, limit=args.limit,
        )


class GateTool(IndexedTool[GateArgs]):
    name = "git_advisor_gate"
    description = "Fast deterministic pre-commit gate (no tests): returns PASS | WARN | BLOCK for staged or listed changed files using new cycles, public API breakage, risk, and blast radius."
    input_model = GateArgs

    def run(self, args: GateArgs, scope: str, uow_factory: Callable[[], SqlAlchemyUoW]) -> dict:
        from git_advisor.application.gate import GateService

        threshold = args.blast_radius_threshold if args.blast_radius_threshold is not None else args.threshold
        return GateService(uow_factory).gate(
            staged=args.staged, files=tuple(args.files or ()), revision=args.revision, scope=scope,
            threshold=threshold, risk=args.risk, strict_api=args.strict_api,
        )


class VerifyRefactorTool(IndexedTool[VerifyRefactorArgs]):
    name = "git_advisor_verify_refactor"
    description = "Verify proposed refactoring edits in a clean isolated git-archive checkout against targeted tests and live dependency graph deltas."
    input_model = VerifyRefactorArgs
    read_only = False

    def _uow_read_only(self, args: VerifyRefactorArgs) -> bool:
        return not args.record

    def run(self, args: VerifyRefactorArgs, scope: str, uow_factory: Callable[[], SqlAlchemyUoW]) -> dict:
        from git_advisor.application.verifier import VerifyService

        return VerifyService(uow_factory).verify(
            revision=args.revision, scope=scope, candidate_id=args.candidate_id, edits=args.edits,
            intent=args.intent, strict_api=args.strict_api, test_cmd=args.test_cmd, timeout=args.timeout,
            record=args.record, extra_pythonpath=args.extra_pythonpath,
        )


class AgentLoopTool(IndexedTool[AgentLoopArgs]):
    name = "git_advisor_agent_loop"
    description = "Run a bounded Propose -> Verify -> Refine loop on a structural candidate and return edits ONLY if CERTIFIED_SAFE."
    input_model = AgentLoopArgs
    read_only = False

    def _uow_read_only(self, args: AgentLoopArgs) -> bool:
        return not args.record

    def run(self, args: AgentLoopArgs, scope: str, uow_factory: Callable[[], SqlAlchemyUoW]) -> dict:
        from git_advisor.application.verifier import VerifyService

        return VerifyService(uow_factory).agent_loop(
            revision=args.revision, scope=scope, candidate_id=args.candidate_id,
            ollama_model=args.ollama_model, max_attempts=args.max_attempts, test_cmd=args.test_cmd,
            record=args.record,
            memory_hub=Path(args.memory_hub) if args.memory_hub else None,
        )


class ToolRegistry:
    def __init__(self, tools: list[BaseTool] | None = None):
        self._tools: dict[str, BaseTool] = {}
        for tool in tools or [
            ListIndexesTool(), SyncIndexTool(), AdviseTool(), ExploreTool(), OptimizeStructureTool(),
            SelectTestsTool(), GateTool(), VerifyRefactorTool(), AgentLoopTool(),
        ]:
            self.register(tool)

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise ValueError(f"Unknown MCP tool: {name!r}")
        return self._tools[name]

    @property
    def tools(self) -> dict[str, BaseTool]:
        return dict(self._tools)

    def schema(self, name: str) -> dict:
        return self.get(name).schema()


DEFAULT_REGISTRY = ToolRegistry()


PRESETS = {
    "minimal": ["git_advisor_list_indexes", "git_advisor_advise", "git_advisor_explore",
                "git_advisor_select_tests"],
    "review": ["git_advisor_list_indexes", "git_advisor_sync", "git_advisor_advise",
               "git_advisor_explore", "git_advisor_optimize_structure",
               "git_advisor_select_tests", "git_advisor_gate"],
    "refactor": [tool.name for tool in DEFAULT_REGISTRY.tools.values()],
    "full": [tool.name for tool in DEFAULT_REGISTRY.tools.values()],
}
