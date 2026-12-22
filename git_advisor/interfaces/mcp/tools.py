"""Typed MCP tools (Pydantic input schemas) and registry — adapters over domain services."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from git_advisor.domain.normalization import PathNormalizer
from git_advisor.infrastructure.db.uow import SqlAlchemyUoW


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class ListIndexesArgs(ToolArgs):
    root_dir: str | None = Field(default=None, description="Directory to scan for .sqlite indexes (defaults to the configured database's directory).")
    limit: int = Field(default=20, ge=1, le=50)


class AdviseArgs(ToolArgs):
    database: str | None = Field(default=None, description="Optional path to a git_advisor SQLite index.")
    intent: str = Field(min_length=1, description="Natural-language description of the planned change or issue.")
    scope: str = "."
    revision: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    anchors: list[str] = Field(default_factory=list)
    llm_context: bool = True
    include_snippets: bool = False
    max_tokens: int = Field(default=18000, ge=100, le=18000)
    databases: list[str] = Field(default_factory=list, description="Optional sibling .sqlite indexes for zero-checkout cross-repo blast radius.")
    workspace: str | None = Field(default=None, description="Optional git-advisor-workspace.json or directory with sibling indexes.")


class ExploreArgs(ToolArgs):
    database: str | None = Field(default=None, description="Optional path to a git_advisor SQLite index.")
    query: str = Field(default="", description="Natural-language query, symbol, or file:symbol.")
    symbol: str | None = Field(default=None, description="Exact symbol or file:symbol to explore.")
    file: str | None = Field(default=None, description="Optional repository-relative file filter.")
    revision: str | None = None
    scope: str = "."
    max_tokens: int = Field(default=2400, ge=200, le=18000)
    databases: list[str] = Field(default_factory=list)
    workspace: str | None = None


class OptimizeStructureArgs(ToolArgs):
    database: str | None = None
    scope: str = "."
    revision: str | None = None
    limit: int = Field(default=10, ge=1, le=30)
    llm_context: bool = True


class SelectTestsArgs(ToolArgs):
    database: str | None = None
    touched_files: list[str] = Field(default_factory=list)
    touched_symbols: list[str] = Field(default_factory=list)
    candidate_id: str | None = None
    intent: str = ""
    scope: str = "."
    revision: str | None = None
    limit: int = Field(default=5, ge=1, le=50)


class GateArgs(ToolArgs):
    database: str | None = None
    files: list[str] | None = None
    staged: bool = False
    scope: str = "."
    revision: str | None = None
    threshold: int = Field(default=10, ge=0)
    blast_radius_threshold: int | None = Field(default=None, ge=0)
    risk: str | None = None
    strict_api: bool = False


class VerifyRefactorArgs(ToolArgs):
    database: str | None = None
    candidate_id: str | None = None
    edits: list[dict[str, Any]] | None = None
    intent: str | None = None
    strict_api: bool = False
    scope: str = "."
    revision: str | None = None
    test_cmd: list[str] | None = None
    timeout: int = Field(default=120, ge=1, le=600)
    record: bool = False
    extra_pythonpath: list[str] = Field(default_factory=list)


class AgentLoopArgs(ToolArgs):
    database: str | None = None
    candidate_id: str | None = None
    scope: str = "."
    revision: str | None = None
    ollama_model: str | None = None
    max_attempts: int = Field(default=3, ge=1, le=10)
    test_cmd: list[str] | None = None
    record: bool = True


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
            "Call git_advisor_list_indexes with root_dir (defaults to cwd) to discover .sqlite indexes, "
            "then retry this tool with database=<path>. If none exist, run `git-advisor index <repo>`.",
        )
    if not db.is_file():
        raise RecoverableToolGuidance(
            "not_indexed",
            f"SQLite index not found: {db}",
            "Run `git-advisor --db <path> index <repo>` first, or pass database from "
            "git_advisor_list_indexes.",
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


class ListIndexesTool(BaseTool[ListIndexesArgs]):
    name = "git_advisor_list_indexes"
    description = "List available git_advisor SQLite indexes under a directory (with repo source, snapshot count, and tip SHA) so you can pass any index to the other tools via `database`."
    input_model = ListIndexesArgs

    def execute(self, args: ListIndexesArgs, context: ToolContext) -> dict:
        if args.root_dir:
            root = Path(args.root_dir).resolve()
        elif context.database is not None and context.database.is_file():
            root = context.database.parent.resolve()
        else:
            root = Path(".").resolve()
        if not root.is_dir():
            raise ValueError(f"Directory not found: {root}")
        found: list[dict] = []
        from git_advisor.application.federation import list_workspace_indexes

        found = list_workspace_indexes(root, limit=args.limit)
        return {
            "root_dir": str(root),
            "default_database": str(context.database.resolve()) if context.database and context.database.is_file() else None,
            "count": len(found),
            "indexes": found,
        }


class AdviseTool(BaseTool[AdviseArgs]):
    name = "git_advisor_advise"
    description = "Forecast affected files, blast radius, and shift-aware regression risk from a natural-language change intent."
    input_model = AdviseArgs

    def execute(self, args: AdviseArgs, context: ToolContext) -> dict:
        from git_advisor.application.advise import AdviseService

        db = _resolve_db(args, context)
        scope = PathNormalizer.normalize(args.scope)
        _check_scope(db, args.revision, scope)
        service = AdviseService(lambda: SqlAlchemyUoW(db, read_only=True))
        result = service.advise(
            args.intent, revision=args.revision, scope=scope, top_k=args.top_k,
            anchors=tuple(args.anchors), include_llm_context=args.llm_context,
            include_snippets=args.include_snippets, max_tokens=args.max_tokens,
            databases=tuple(args.databases), workspace=args.workspace,
        )
        return result["llm_context"] if args.llm_context else result


class ExploreTool(BaseTool[ExploreArgs]):
    name = "git_advisor_explore"
    description = "Single-call code navigation: ranked definitions with numbered snippets, 1-2 hop callers/callees, local + cross-repo blast radius, and minimal test hints."
    input_model = ExploreArgs

    def execute(self, args: ExploreArgs, context: ToolContext) -> dict:
        from git_advisor.application.explore import ExploreService

        db = _resolve_db(args, context)
        scope = PathNormalizer.normalize(args.scope)
        _check_scope(db, args.revision, scope)
        service = ExploreService(lambda: SqlAlchemyUoW(db, read_only=True))
        return service.explore(
            query=args.query, symbol=args.symbol, file=args.file, revision=args.revision,
            scope=scope, max_tokens=args.max_tokens, databases=tuple(args.databases),
            workspace=args.workspace,
        )


class OptimizeStructureTool(BaseTool[OptimizeStructureArgs]):
    name = "git_advisor_optimize_structure"
    description = "Detect AST-body code clones, unreferenced dead functions, misplaced files, and import cycles, ranked by risk-adjusted utility."
    input_model = OptimizeStructureArgs

    def execute(self, args: OptimizeStructureArgs, context: ToolContext) -> dict:
        from git_advisor.application.audit.service import AuditService

        db = _resolve_db(args, context)
        scope = PathNormalizer.normalize(args.scope)
        _check_scope(db, args.revision, scope)
        result = AuditService(lambda: SqlAlchemyUoW(db, read_only=True)).optimize(
            revision=args.revision, scope=scope, limit=args.limit, include_llm_context=args.llm_context,
        )
        return result["llm_context"] if args.llm_context else result


class SelectTestsTool(BaseTool[SelectTestsArgs]):
    name = "git_advisor_select_tests"
    description = "Select minimal targeted regression test files covering touched files, symbols, or an optimize-structure candidate ID."
    input_model = SelectTestsArgs

    def execute(self, args: SelectTestsArgs, context: ToolContext) -> dict:
        from git_advisor.application.test_selector import TestSelectorService

        db = _resolve_db(args, context)
        scope = PathNormalizer.normalize(args.scope)
        _check_scope(db, args.revision, scope)
        return TestSelectorService(lambda: SqlAlchemyUoW(db, read_only=True)).select(
            touched_files=tuple(args.touched_files), touched_symbols=tuple(args.touched_symbols),
            candidate_id=args.candidate_id, intent=args.intent, revision=args.revision,
            scope=scope, limit=args.limit,
        )


class GateTool(BaseTool[GateArgs]):
    name = "git_advisor_gate"
    description = "Fast deterministic pre-commit gate (no tests): returns PASS | WARN | BLOCK for staged or listed changed files using new cycles, public API breakage, risk, and blast radius."
    input_model = GateArgs

    def execute(self, args: GateArgs, context: ToolContext) -> dict:
        from git_advisor.application.gate import GateService

        db = _resolve_db(args, context)
        scope = PathNormalizer.normalize(args.scope)
        _check_scope(db, args.revision, scope)
        threshold = args.blast_radius_threshold if args.blast_radius_threshold is not None else args.threshold
        return GateService(lambda: SqlAlchemyUoW(db, read_only=True)).gate(
            staged=args.staged, files=tuple(args.files or ()), revision=args.revision, scope=scope,
            threshold=threshold, risk=args.risk, strict_api=args.strict_api,
        )


class VerifyRefactorTool(BaseTool[VerifyRefactorArgs]):
    name = "git_advisor_verify_refactor"
    description = "Verify proposed refactoring edits in a clean isolated git-archive checkout against targeted tests and live dependency graph deltas."
    input_model = VerifyRefactorArgs
    read_only = False

    def execute(self, args: VerifyRefactorArgs, context: ToolContext) -> dict:
        from git_advisor.application.verifier import VerifyService

        db = _resolve_db(args, context)
        scope = PathNormalizer.normalize(args.scope)
        _check_scope(db, args.revision, scope)
        service = VerifyService(lambda: SqlAlchemyUoW(db, read_only=not args.record))
        return service.verify(
            revision=args.revision, scope=scope, candidate_id=args.candidate_id, edits=args.edits,
            intent=args.intent, strict_api=args.strict_api, test_cmd=args.test_cmd, timeout=args.timeout,
            record=args.record, extra_pythonpath=args.extra_pythonpath,
        )


class AgentLoopTool(BaseTool[AgentLoopArgs]):
    name = "git_advisor_agent_loop"
    description = "Run a bounded Propose -> Verify -> Refine loop on a structural candidate and return edits ONLY if CERTIFIED_SAFE."
    input_model = AgentLoopArgs
    read_only = False

    def execute(self, args: AgentLoopArgs, context: ToolContext) -> dict:
        from git_advisor.application.verifier import VerifyService

        db = _resolve_db(args, context)
        scope = PathNormalizer.normalize(args.scope)
        _check_scope(db, args.revision, scope)
        service = VerifyService(lambda: SqlAlchemyUoW(db, read_only=not args.record))
        return service.agent_loop(
            revision=args.revision, scope=scope, candidate_id=args.candidate_id,
            ollama_model=args.ollama_model, max_attempts=args.max_attempts, test_cmd=args.test_cmd,
            record=args.record,
        )


class ToolRegistry:
    def __init__(self, tools: list[BaseTool] | None = None):
        self._tools: dict[str, BaseTool] = {}
        for tool in tools or [
            ListIndexesTool(), AdviseTool(), ExploreTool(), OptimizeStructureTool(), SelectTestsTool(),
            GateTool(), VerifyRefactorTool(), AgentLoopTool(),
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
    "review": ["git_advisor_list_indexes", "git_advisor_advise", "git_advisor_explore",
               "git_advisor_optimize_structure", "git_advisor_select_tests", "git_advisor_gate"],
    "refactor": [tool.name for tool in DEFAULT_REGISTRY.tools.values()],
    "full": [tool.name for tool in DEFAULT_REGISTRY.tools.values()],
}
