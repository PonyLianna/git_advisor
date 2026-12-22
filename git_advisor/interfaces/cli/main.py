"""Typer CLI for git-advisor product commands (analysis, MCP, installer, viewer)."""

from __future__ import annotations

from pathlib import Path
import json
import shlex
import sys
from types import SimpleNamespace

import typer

from git_advisor.infrastructure.db.uow import SqlAlchemyUoW

PRODUCT_COMMANDS = {
    "index", "census", "advise", "mine-outcomes", "benchmark-outcomes", "optimize-structure",
    "verify-refactor", "select-tests", "agent-loop", "gate", "report", "graph", "diff",
    "embed", "trajectory", "history", "inventory", "install", "mcp-serve", "view",
    "issues-import", "issues-fetch", "import-issues", "fetch-issues", "explore", "sync",
}

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode="markdown")


@app.callback()
def _root(ctx: typer.Context, db: Path | None = typer.Option(None, "--db", help="SQLite index database")) -> None:
    ctx.obj = {"db": db}


def _database(ctx: typer.Context, command: str, repo: str | None = None) -> Path:
    from git_advisor.core.index_cache import resolve_database

    return resolve_database((ctx.obj or {}).get("db"), command, repo)


def _uow(database: Path, *, read_only: bool = True):
    return SqlAlchemyUoW(database, read_only=read_only)


@app.command("index")
def index_command(
    ctx: typer.Context,
    repo: str = typer.Argument(...),
    ref: str = typer.Option("HEAD", "--ref"),
    start: str | None = typer.Option(None, "--start"),
    limit: int | None = typer.Option(None, "--limit"),
    path: list[str] | None = typer.Option(None, "--path"),
    exclude: list[str] | None = typer.Option(None, "--exclude"),
    scip: Path | None = typer.Option(None, "--scip"),
    allow_scip_downgrade: bool = typer.Option(False, "--allow-scip-downgrade"),
) -> dict:
    from git_advisor.application.indexing import IndexingService
    database = _database(ctx, "index", repo)
    if limit is not None and limit < 1:
        raise ValueError("expected a positive integer")
    return IndexingService(lambda: _uow(database, read_only=False)).index(
        repo, ref=ref, start=start, limit=limit, paths=tuple(path or ()),
        excludes=tuple(exclude or ()), scip=scip, allow_scip_downgrade=allow_scip_downgrade,
        database=database,
    )


@app.command("sync")
def sync_command(
    ctx: typer.Context,
    repo: str | None = typer.Argument(None),
    ref: str = typer.Option("HEAD", "--ref"),
    scip: Path | None = typer.Option(None, "--scip"),
    cache_outcomes: bool = typer.Option(False, "--cache-outcomes"),
) -> dict:
    from git_advisor.application.indexing import IndexingService

    database = _database(ctx, "sync", repo)
    return IndexingService(lambda: _uow(database, read_only=False)).sync(
        database, repo, ref=ref, scip=scip, cache_outcomes=cache_outcomes,
    )


@app.command("issues-import")
def issues_import_command(
    ctx: typer.Context,
    path: Path = typer.Argument(...),
    source: str | None = typer.Option(None, "--source"),
) -> dict:
    database = _database(ctx, "issues-import")
    from git_advisor.core.issues import import_issues_jsonl
    return import_issues_jsonl(database, path, source=source)


@app.command("import-issues")
def import_issues_alias_command(
    ctx: typer.Context,
    path: Path = typer.Argument(...),
    source: str | None = typer.Option(None, "--source"),
) -> dict:
    return issues_import_command(ctx, path, source)


@app.command("issues-fetch")
def issues_fetch_command(
    ctx: typer.Context,
    repo: str = typer.Argument(...),
    state: str = typer.Option("all", "--state"),
    max_pages: int = typer.Option(10, "--max-pages"),
    token: str | None = typer.Option(None, "--token"),
    no_prs: bool = typer.Option(False, "--no-prs"),
) -> dict:
    database = _database(ctx, "issues-fetch")
    from git_advisor.core.issues import import_github_issues
    return import_github_issues(database, repo, state=state, max_pages=max_pages,
                                include_prs=not no_prs, token=token)


@app.command("fetch-issues")
def fetch_issues_alias_command(
    ctx: typer.Context,
    repo: str = typer.Argument(...),
    state: str = typer.Option("all", "--state"),
    max_pages: int = typer.Option(10, "--max-pages"),
    token: str | None = typer.Option(None, "--token"),
    no_prs: bool = typer.Option(False, "--no-prs"),
) -> dict:
    return issues_fetch_command(ctx, repo, state, max_pages, token, no_prs)


@app.command("census")
def census_command(
    ctx: typer.Context,
    repo: str = typer.Argument(...),
    ref: str = typer.Option("HEAD", "--ref"),
    write_config_: bool = typer.Option(False, "--write-config"),
) -> dict:
    from git_advisor.application.indexing import IndexingService
    return IndexingService(lambda: _uow(Path("."))).census(repo, ref=ref, write_config=write_config_)


@app.command("advise")
def advise_command(
    ctx: typer.Context,
    intent: str = typer.Argument(...),
    revision: str | None = typer.Option(None, "--revision"),
    scope: str = typer.Option(".", "--scope"),
    top: int = typer.Option(5, "--top"),
    horizon: int = typer.Option(10, "--horizon"),
    anchor: list[str] | None = typer.Option(None, "--anchor"),
    no_train: bool = typer.Option(False, "--no-train"),
    llm_context: bool = typer.Option(False, "--llm-context"),
    ollama_model: str | None = typer.Option(None, "--ollama-model"),
    ollama_port: int = typer.Option(11434, "--ollama-port"),
    ollama_timeout: int = typer.Option(120, "--ollama-timeout"),
    databases: list[str] | None = typer.Option(None, "--databases", help="sibling .sqlite indexes for cross-repo blast radius"),
    workspace: str | None = typer.Option(None, "--workspace", help="git-advisor-workspace.json or index directory"),
    output: Path | None = typer.Option(None, "--output"),
) -> dict:
    from git_advisor.application.advise import AdviseService
    database = _database(ctx, "advise")
    result = AdviseService(lambda: _uow(database)).advise(
        intent, revision=revision, scope=scope, top_k=top, horizon=horizon,
        anchors=tuple(anchor or ()), train_ranker=not no_train, include_llm_context=llm_context,
        ollama_model=ollama_model, ollama_port=ollama_port, ollama_timeout=ollama_timeout,
        databases=tuple(databases or ()), workspace=workspace,
    )
    if llm_context and output is None:
        return result["llm_context"]
    if output is not None:
        from git_advisor.core.artifacts import write_record

        saved = write_record(output, result)
        return saved | {
            "schema": result["schema"], "base_sha": result["base_sha"],
            "packet_sha256": result["packet_sha256"],
            "confidence_gate": result["confidence_gate"],
            "problem_risk_level": result["problem_risk"]["level"],
            "top_files": [row["path"] for row in result["impact"]["files"]],
        }
    return result


@app.command("mine-outcomes")
def mine_outcomes_command(
    ctx: typer.Context,
    scope: str = typer.Option(".", "--scope"),
    through: str | None = typer.Option(None, "--through"),
    horizon: int = typer.Option(10, "--horizon"),
    cache: bool = typer.Option(False, "--cache"),
    output: Path | None = typer.Option(None, "--output"),
) -> dict:
    database = _database(ctx, "mine-outcomes")
    from git_advisor.core.artifacts import write_record

    if cache:
        from git_advisor.application.outcomes import cache_outcomes

        result = cache_outcomes(database, scope, through, horizon=horizon)
    else:
        from git_advisor.application.advise import AdviseService
        result = AdviseService(lambda: _uow(database)).mine_outcomes(scope=scope, through=through, horizon=horizon)
    if output is not None:
        return write_record(output, result) | {"schema": result["schema"], "summary": result["summary"]}
    if cache:
        return {"schema": result["schema"], "cached": True, "summary": result["summary"]}
    return result


@app.command("benchmark-outcomes")
def benchmark_outcomes_command(
    ctx: typer.Context,
    scope: str = typer.Option(".", "--scope"),
    through: str | None = typer.Option(None, "--through"),
    horizon: int = typer.Option(10, "--horizon"),
    train_fraction: float = typer.Option(0.6, "--train-fraction"),
    max_cases: int = typer.Option(200, "--max-cases"),
    output: Path | None = typer.Option(None, "--output"),
) -> dict:
    database = _database(ctx, "benchmark-outcomes")
    from git_advisor.core.artifacts import write_record
    from git_advisor.application.risk_model import benchmark_outcomes

    with _uow(database) as uow:
        result = benchmark_outcomes(
            uow.index, scope, through=through, horizon=horizon, train_fraction=train_fraction,
            max_cases=max_cases,
        )
    if output is not None:
        return write_record(output, result) | {"schema": result["schema"], "methods": result["methods"]}
    return result


@app.command("optimize-structure")
def optimize_structure_command(
    ctx: typer.Context,
    revision: str | None = typer.Option(None, "--revision"),
    scope: str = typer.Option(".", "--scope"),
    horizon: int = typer.Option(10, "--horizon"),
    limit: int = typer.Option(10, "--limit"),
    llm_context: bool = typer.Option(False, "--llm-context"),
    output: Path | None = typer.Option(None, "--output"),
) -> dict:
    from git_advisor.application.audit.service import AuditService
    database = _database(ctx, "optimize-structure")
    result = AuditService(lambda: _uow(database)).optimize(
        revision=revision, scope=scope, horizon=horizon, limit=limit, include_llm_context=llm_context,
    )
    if llm_context and output is None:
        return result["llm_context"]
    if output is not None:
        from git_advisor.core.artifacts import write_record

        return write_record(output, result) | {"schema": result["schema"], "summary": result["summary"]}
    return result


def _parse_test_cmd(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [token.strip('"').strip("'") for token in shlex.split(value, posix=(sys.platform != "win32"))]


@app.command("verify-refactor")
def verify_refactor_command(
    ctx: typer.Context,
    revision: str | None = typer.Option(None, "--revision"),
    scope: str = typer.Option(".", "--scope"),
    candidate: str | None = typer.Option(None, "--candidate"),
    edits: Path | None = typer.Option(None, "--edits"),
    intent: str | None = typer.Option(None, "--intent"),
    test_cmd: str | None = typer.Option(None, "--test-cmd"),
    no_auto_tests: bool = typer.Option(False, "--no-auto-tests"),
    max_tests: int = typer.Option(5, "--max-tests"),
    timeout: int = typer.Option(120, "--timeout"),
    repo: Path | None = typer.Option(None, "--repo"),
    extra_pythonpath: list[str] | None = typer.Option(None, "--extra-pythonpath"),
    record: bool = typer.Option(False, "--record"),
    output: Path | None = typer.Option(None, "--output"),
    strict_api: bool = typer.Option(False, "--strict-api"),
) -> dict:
    from git_advisor.application.verifier import VerifyService
    database = _database(ctx, "verify-refactor")
    edit_list = None
    if edits is not None:
        raw = json.loads(edits.read_text(encoding="utf-8-sig"))
        edit_list = raw["edits"] if isinstance(raw, dict) and "edits" in raw else raw
    result = VerifyService(lambda: _uow(database, read_only=not record)).verify(
        revision=revision, scope=scope, candidate_id=candidate, edits=edit_list, intent=intent,
        strict_api=strict_api, test_cmd=_parse_test_cmd(test_cmd), timeout=timeout, record=record,
        repository=repo, extra_pythonpath=list(extra_pythonpath or ()),
        auto_select_tests=not no_auto_tests, max_selected_tests=max_tests,
    )
    if output is not None:
        from git_advisor.core.artifacts import write_record

        return write_record(output, result) | {
            "schema": result["schema"], "verdict": result["verdict"],
            "certified": result["certified"], "reason": result["reason"],
        }
    return result


@app.command("select-tests")
def select_tests_command(
    ctx: typer.Context,
    file: list[str] | None = typer.Option(None, "--file"),
    symbol: list[str] | None = typer.Option(None, "--symbol"),
    candidate: str | None = typer.Option(None, "--candidate"),
    intent: str = typer.Option("", "--intent"),
    revision: str | None = typer.Option(None, "--revision"),
    scope: str = typer.Option(".", "--scope"),
    limit: int = typer.Option(5, "--limit"),
    output: Path | None = typer.Option(None, "--output"),
) -> dict:
    from git_advisor.application.test_selector import TestSelectorService
    database = _database(ctx, "select-tests")
    result = TestSelectorService(lambda: _uow(database)).select(
        touched_files=tuple(file or ()), touched_symbols=tuple(symbol or ()), candidate_id=candidate,
        intent=intent, revision=revision, scope=scope, limit=limit,
    )
    if output is not None:
        from git_advisor.core.artifacts import write_record

        return write_record(output, result) | {
            "schema": result["schema"], "selected_count": result["selected_count"],
            "suite_reduction_pct": result["suite_reduction_pct"],
            "recommended_command": result["recommended_command"],
        }
    return result


@app.command("agent-loop")
def agent_loop_command(
    ctx: typer.Context,
    revision: str | None = typer.Option(None, "--revision"),
    scope: str = typer.Option(".", "--scope"),
    candidate: str | None = typer.Option(None, "--candidate"),
    ollama_model: str | None = typer.Option(None, "--ollama-model"),
    ollama_port: int = typer.Option(11434, "--ollama-port"),
    ollama_timeout: int = typer.Option(120, "--ollama-timeout"),
    max_attempts: int = typer.Option(3, "--max-attempts"),
    test_cmd: str | None = typer.Option(None, "--test-cmd"),
    no_auto_tests: bool = typer.Option(False, "--no-auto-tests"),
    max_tests: int = typer.Option(5, "--max-tests"),
    timeout: int = typer.Option(120, "--timeout"),
    repo: Path | None = typer.Option(None, "--repo"),
    extra_pythonpath: list[str] | None = typer.Option(None, "--extra-pythonpath"),
    record: bool = typer.Option(False, "--record"),
    output: Path | None = typer.Option(None, "--output"),
) -> dict:
    from git_advisor.application.verifier import VerifyService
    database = _database(ctx, "agent-loop")
    service = VerifyService(lambda: _uow(database, read_only=not record))
    result = service.agent_loop(
        revision=revision, scope=scope, candidate_id=candidate, ollama_model=ollama_model,
        ollama_port=ollama_port, ollama_timeout=ollama_timeout, max_attempts=max_attempts,
        test_cmd=_parse_test_cmd(test_cmd), timeout=timeout, record=record, repository=repo,
        auto_select_tests=not no_auto_tests, max_selected_tests=max_tests,
        extra_pythonpath=list(extra_pythonpath or ()),
    )
    if output is not None:
        from git_advisor.core.artifacts import write_record

        return write_record(output, result) | {
            "schema": result["schema"], "status": result["status"], "certified": result["certified"],
            "attempts_used": result["attempts_used"], "final_verdict": result["final_verdict"],
        }
    return result


@app.command("gate")
def gate_command(
    ctx: typer.Context,
    files: list[str] | None = typer.Argument(None),
    staged: bool = typer.Option(False, "--staged"),
    scope: str = typer.Option(".", "--scope"),
    revision: str | None = typer.Option(None, "--revision"),
    threshold: int = typer.Option(10, "--threshold"),
    risk: str | None = typer.Option(None, "--risk"),
    strict_api: bool = typer.Option(False, "--strict-api"),
    repo: Path | None = typer.Option(None, "--repo"),
) -> dict:
    from git_advisor.application.gate import GateService
    database = _database(ctx, "gate")
    if risk not in (None, "low", "medium", "high"):
        raise ValueError("risk must be one of low, medium, high")
    return GateService(lambda: _uow(database)).gate(
        staged=staged, files=tuple(files or ()), revision=revision, scope=scope,
        threshold=threshold, risk=risk, strict_api=strict_api, repository=repo,
    )


@app.command("report")
def report_command(
    ctx: typer.Context,
    scope: str = typer.Option(".", "--scope"),
    revision: str | None = typer.Option(None, "--revision"),
    limit: int = typer.Option(20, "--limit"),
    output: Path | None = typer.Option(None, "--output"),
) -> dict:
    from git_advisor.application.gate import GateService
    database = _database(ctx, "report")
    report = GateService(lambda: _uow(database)).graph_report(revision=revision, scope=scope, limit=limit)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report["markdown"], encoding="utf-8")
        return {
            "schema": report["schema"], "base_sha": report["base_sha"], "scope": report["scope"],
            "nodes": report["nodes"], "edges": report["edges"], "edge_sources": report["edge_sources"],
            "god_nodes": len(report["god_nodes"]),
            "surprising_connections": len(report["surprising_connections"]),
            "file": str(output.resolve()),
        }
    return report


@app.command("explore")
def explore_command(
    ctx: typer.Context,
    query: str = typer.Argument("", help="Natural-language query, symbol, or file:symbol"),
    symbol: str | None = typer.Option(None, "--symbol"),
    file: str | None = typer.Option(None, "--file"),
    revision: str | None = typer.Option(None, "--revision"),
    scope: str = typer.Option(".", "--scope"),
    max_tokens: int = typer.Option(2400, "--max-tokens"),
    databases: list[str] | None = typer.Option(None, "--databases", help="sibling .sqlite indexes for cross-repo blast radius"),
    workspace: str | None = typer.Option(None, "--workspace", help="git-advisor-workspace.json or index directory"),
    output: Path | None = typer.Option(None, "--output"),
) -> dict:
    return _query(ctx, SimpleNamespace(
        command="explore", query=query, symbol=symbol, file=file, revision=revision,
        scope=scope, max_tokens=max_tokens, databases=databases, workspace=workspace,
        output=output, hops=0, db=None,
    ))


def _query(ctx: typer.Context, ns: SimpleNamespace) -> dict:
    from git_advisor.interfaces.cli.query import query_index

    database = _database(ctx, ns.command)
    ns.db = database
    with _uow(database) as uow:
        return query_index(uow.index, ns)


@app.command("graph")
def graph_command(
    ctx: typer.Context,
    revision: str | None = typer.Argument(None),
    scope: str | None = typer.Option(None, "--scope"),
    hops: int = typer.Option(0, "--hops"),
) -> dict:
    return _query(ctx, SimpleNamespace(command="graph", revision=revision, scope=scope, hops=hops))


@app.command("diff")
def diff_command(
    ctx: typer.Context,
    before: str = typer.Argument(...),
    after: str = typer.Argument(...),
    scope: str | None = typer.Option(None, "--scope"),
    hops: int = typer.Option(0, "--hops"),
    structure: bool = typer.Option(False, "--structure"),
    against: list[str] | None = typer.Option(None, "--against"),
    output: Path | None = typer.Option(None, "--output"),
) -> dict:
    if against is not None and len(against) != 2:
        raise ValueError("--against needs BEFORE and AFTER")
    return _query(ctx, SimpleNamespace(command="diff", before=before, after=after, scope=scope, hops=hops,
                                       structure=structure, against=against, output=output))


@app.command("embed")
def embed_command(
    ctx: typer.Context,
    revision: str | None = typer.Argument(None),
    scope: str | None = typer.Option(None, "--scope"),
    hops: int = typer.Option(0, "--hops"),
    structure: bool = typer.Option(False, "--structure"),
    output: Path | None = typer.Option(None, "--output"),
) -> dict:
    return _query(ctx, SimpleNamespace(command="embed", revision=revision, scope=scope, hops=hops,
                                       structure=structure, output=output))


@app.command("trajectory")
def trajectory_command(
    ctx: typer.Context,
    scope: str | None = typer.Option(None, "--scope"),
    hops: int = typer.Option(0, "--hops"),
    structure: bool = typer.Option(False, "--structure"),
    output: Path | None = typer.Option(None, "--output"),
) -> dict:
    return _query(ctx, SimpleNamespace(command="trajectory", scope=scope, hops=hops,
                                       structure=structure, output=output))


@app.command("history")
def history_command(ctx: typer.Context) -> dict:
    return _query(ctx, SimpleNamespace(command="history"))


@app.command("inventory")
def inventory_command(ctx: typer.Context, revision: str | None = typer.Argument(None)) -> dict:
    return _query(ctx, SimpleNamespace(command="inventory", revision=revision))



@app.command("install")
def install_command(
    target: str = typer.Option(..., "--target", help="coding agent config to update"),
    dry_run: bool = typer.Option(False, "--dry-run", help="show planned changes without writing files"),
    install_hook: bool = typer.Option(False, "--install-hook", "--post-commit-hook",
                                      help="install a non-blocking post-commit auto-index hook"),
    pre_commit_gate: bool = typer.Option(False, "--pre-commit-gate",
                                         help="install a pre-commit hook running gate --staged"),
    preset: str = typer.Option("review", "--preset", help="MCP tool preset to register"),
    repo: Path | None = typer.Option(None, "--repo", help="repository for hooks (defaults to cwd)"),
) -> dict:
    from git_advisor.interfaces.cli.install import install

    return install(target, dry_run=dry_run, with_hook=install_hook, repo_dir=repo,
                   preset=preset, with_gate=pre_commit_gate)


@app.command("mcp-serve")
def mcp_serve_command(
    ctx: typer.Context,
    scope: str = typer.Option(".", "--scope", help="default repository-relative scope for tool calls"),
    read_only: bool = typer.Option(False, "--read-only", help="expose only read-only planning tools"),
    preset: str = typer.Option("full", "--preset", help="tool exposure preset"),
) -> int:
    from git_advisor.interfaces.mcp.server import serve_stdio

    raw = (ctx.obj or {}).get("db")
    default_db = Path(raw) if raw is not None and Path(raw).is_file() else None
    return serve_stdio(default_db, default_scope=scope, read_only=read_only, preset=preset)


@app.command("view")
def view_command(
    ctx: typer.Context,
    port: int = typer.Option(0, "--port", min=0, max=65535, help="localhost port (0 chooses a free port)"),
    no_open: bool = typer.Option(False, "--no-open", help="print the address without opening a browser"),
    read_only: bool = typer.Option(False, "--read-only", help="serve only read-only product endpoints"),
) -> int:
    from git_advisor.viewer import serve

    database = _database(ctx, "view")
    serve(database, port, not no_open, forecast_only=read_only)
    return 0

def _detect_command(argv: list[str]) -> str | None:
    skip_next = False
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        if token == "--db":
            skip_next = True
            continue
        if token.startswith("--db="):
            continue
        if token.startswith("-"):
            continue
        return token
    return None


def run(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    command = _detect_command(args)
    if command is not None and command not in PRODUCT_COMMANDS:
        print(f"git_advisor: unknown command {command!r}", file=sys.stderr)
        return 1
    import typer as _typer

    try:
        result = app(args=args, prog_name="git_advisor", standalone_mode=False)
    except _typer.Exit as exc:
        return int(exc.exit_code)
    except Exception as exc:  # keep the legacy one-line stderr contract
        print(f"git_advisor: {exc}", file=sys.stderr)
        return 1
    if isinstance(result, int):
        return result
    if result is not None:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
