"""FastAPI delivery adapter for the local git-advisor viewer/API (auto OpenAPI)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Lock, Thread
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from git_advisor.application.advise import AdviseService
from git_advisor.application.audit.service import AuditService
from git_advisor.application.gate import GateService
from git_advisor.application.test_selector import TestSelectorService
from git_advisor.application.verifier import VerifyService
from git_advisor.interfaces.api.schemas import (
    AdviseRequest,
    ConnectRequest,
    ExcludeRequest,
    GateRequest,
    HealthResponse,
    IndexSelectRequest,
    OptimizeRequest,
    SelectTestsRequest,
    VerifyRefactorRequest,
)
from git_advisor.infrastructure.db.uow import SqlAlchemyUoW

SERVICE_VERSION = "1.0.0"
CSP = "default-src 'self'; frame-ancestors 'none'; object-src 'none'"
READ_ONLY_GET_ALLOWED = {"/api/forecast/context", "/api/status", "/docs", "/openapi.json", "/redoc"}
READ_ONLY_POST_ALLOWED = {"/api/forecast", "/api/advise", "/api/optimize-structure", "/api/select-tests"}


class PlacementRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: str | None = None
    proposal: dict


def create_app(database: Path | str, *, read_only: bool = False, static_dir: Path | None = None,
               reuse_checks: Path | None = None) -> FastAPI:
    from git_advisor.research.planning import PlanningLog
    from git_advisor.research.reuse import load_examples

    db_path = Path(database).expanduser().resolve()
    app = FastAPI(title="git-advisor", version=SERVICE_VERSION, docs_url="/docs", redoc_url=None)
    state: dict[str, Any] = {
        "database": db_path,
        "read_only": read_only,
        "job": {"status": "idle"},
        "planning_log": PlanningLog(db_path.with_suffix(".planning.sqlite")),
        "reuse_examples": load_examples(reuse_checks),
    }
    lock = Lock()

    def make_uow(read: bool = True):
        return SqlAlchemyUoW(state["database"], read_only=read)

    @app.middleware("http")
    async def security_and_mode_guard(request: Request, call_next):
        path = request.url.path
        if request.method != "GET" and request.headers.get("origin"):
            origin = request.headers["origin"]
            host = request.headers.get("host", "")
            if origin not in {f"http://{host}", f"https://{host}"}:
                return JSONResponse(status_code=403, content={"error": "Send this request from the local viewer."})
        if state["read_only"]:
            if request.method == "GET":
                allowed = path in READ_ONLY_GET_ALLOWED or path.startswith("/docs")
            else:
                allowed = path in READ_ONLY_POST_ALLOWED
            if not allowed:
                return JSONResponse(status_code=404, content={"error": "This endpoint is unavailable in read-only mode."})
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ValueError)
    async def value_error(request: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"error": str(exc)})

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        return JSONResponse(status_code=500, content={"error": str(exc)})

    def require_writable() -> None:
        if state["read_only"]:
            raise HTTPException(status_code=404, detail="This endpoint is unavailable in read-only mode.")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    @app.get("/api/status")
    def status() -> dict:
        return dict(state["job"])

    @app.get("/api/index")
    def get_index() -> dict:
        database = state["database"]
        if not database.is_file():
            return {
                "source": None, "paths": [], "revisions": [], "database": str(database),
                "read_only": state["read_only"], "settings": {},
                "scip": {"covered_files": 0, "enabled": False},
            }
        with make_uow(read=True) as uow:
            index = uow.index
            payload = index.description()
            settings = index.settings()
            payload["database"] = str(database)
            payload["settings"] = settings
            payload["scip"] = {
                "covered_files": settings.get("scip_covered_files", 0),
                "enabled": bool(settings.get("scip_covered_files", 0)),
            }
            payload["read_only"] = state["read_only"]
            return payload

    @app.get("/api/freshness")
    def freshness(revision: str | None = None, scope: str = ".", file: str | None = None) -> dict:
        from git_advisor.advisor.freshness import check_index_freshness

        database = state["database"]
        if not database.is_file():
            return {"schema": "freshness-view-v1", "status": "detached", "database": str(database)}
        with make_uow(read=True) as uow:
            index = uow.index
            row = index.find(revision)
            settings = index.settings()
            report = check_index_freshness(index, [file] if file else [])
        if report.get("status") == "detached":
            report = {"status": "detached", "commits_behind": 0}
        return {
            "schema": "freshness-view-v1", "database": str(database), "revision": row["sha"],
            "scope": scope or ".", "settings": {
                "excludes": list(settings.get("excludes", [])),
                "scip_covered_files": int(settings.get("scip_covered_files", 0) or 0),
            },
        } | report

    @app.get("/api/graph")
    def graph(revision: str | None = None, scope: str | None = None, hops: int = 0) -> dict:
        from git_advisor.core.graph import Graph, graph_delta

        with make_uow(read=True) as uow:
            index = uow.index
            row = index.find(revision)
            current = index.graph(row, scope, hops)
            rows = uow.snapshots.rows()
            previous_row = next((item for item in rows if item["position"] == row["position"] - 1), None)
            previous = index.graph(previous_row, scope, hops) if previous_row is not None else None
            delta = graph_delta(previous, current) if previous is not None else None
        return {"revision": row["sha"], "scope": scope, "delta": delta} | current.as_record()

    @app.get("/api/report")
    def report(revision: str | None = None, scope: str = ".", limit: int = Query(default=20, ge=0),
               format: str = "json"):
        from git_advisor.advisor.audit.topology import build_graph_report

        database = state["database"]
        if not database.is_file():
            raise HTTPException(status_code=400, detail="No repository index is available.")
        with make_uow(read=True) as uow:
            built = build_graph_report(uow.index, revision=revision, scope=scope or ".", limit=limit)
        if format == "markdown":
            return PlainTextResponse(built["markdown"], media_type="text/markdown")
        return built

    @app.get("/api/census")
    def census(scope: str = ".") -> dict:
        from git_advisor.core.census import census as run_census, load_config
        from git_advisor.core.git import Repository
        from git_advisor.core.source import file_uri_path

        database = state["database"]
        if not database.is_file():
            raise HTTPException(status_code=400, detail="No repository index is available.")
        with make_uow(read=True) as uow:
            settings = uow.index.settings()
        source = settings.get("source_name") or settings.get("source_key")
        if not source:
            raise HTTPException(status_code=400, detail="The index has no source repository to scan for census.")
        local = file_uri_path(str(source))
        repo_path = Path(local if local is not None else str(source)).expanduser()
        if str(source).startswith("remote:") or not repo_path.exists():
            raise HTTPException(status_code=400, detail="Census requires a local clone of the indexed repository.")
        repo = Repository(repo_path, allow_lazy_fetch=False)
        result = run_census(repo, "HEAD", tuple(settings.get("paths", ())))
        config = load_config(repo.path)
        return result | {
            "config": config, "config_path": str(repo.path / ".git-advisor.json"),
            "config_exists": (repo.path / ".git-advisor.json").is_file(),
            "applied_excludes": config.get("exclude", []),
            "apply_allowed": not state["read_only"],
        }

    @app.get("/api/indexes")
    def indexes() -> dict:
        from git_advisor.core.index_cache import cache_dir

        current = state["database"]
        candidates: dict[str, dict] = {}
        scan_dirs: list[Path] = []
        for directory in (current.parent, cache_dir()):
            if directory.is_dir() and directory not in scan_dirs:
                scan_dirs.append(directory)
        for directory in scan_dirs:
            for path in sorted(directory.glob("*.sqlite")) + sorted(directory.glob("*.sqlite3")):
                try:
                    resolved = path.resolve()
                except OSError:
                    continue
                key = str(resolved)
                if key in candidates:
                    continue
                record_row = {
                    "database": key, "name": resolved.name, "source": None, "snapshots": 0,
                    "tip_sha": None, "is_current": resolved == current, "is_available": True,
                }
                try:
                    with make_uow(read=True) as uow:
                        rows = uow.snapshots.rows()
                        settings = uow.index.settings()
                        record_row["source"] = settings.get("source_name") or settings.get("source_key")
                        record_row["snapshots"] = len(rows)
                        record_row["tip_sha"] = rows[-1]["sha"][:12] if rows else None
                except Exception:
                    continue
                candidates[key] = record_row
        current_record = candidates.get(str(current), {
            "database": str(current), "name": current.name, "source": None, "snapshots": 0,
            "tip_sha": None, "is_current": True, "is_available": current.is_file(),
        })
        current_record["is_current"] = True
        others = [row for key, row in candidates.items() if key != str(current)]
        others.sort(key=lambda row: (-(row.get("snapshots") or 0), row["database"]))
        return {
            "schema": "viewer-indexes-v1", "current_database": str(current),
            "search_directories": [str(directory) for directory in scan_dirs],
            "indexes": [current_record, *others],
        }

    @app.post("/api/advise")
    def advise(body: AdviseRequest) -> dict:
        result = AdviseService(make_uow).advise(
            body.intent, revision=body.revision, scope=body.scope, top_k=body.top_k, horizon=body.horizon,
            anchors=tuple(body.anchors), train_ranker=body.train_ranker, include_llm_context=body.llm_context,
            include_snippets=body.include_snippets, max_tokens=body.max_tokens,
        )
        result["freshness"] = result.get("envelope", {}).get("freshness", {})
        return result

    @app.post("/api/optimize-structure")
    def optimize_structure(body: OptimizeRequest) -> dict:
        result = AuditService(make_uow).optimize(
            revision=body.revision, scope=body.scope, horizon=body.horizon, limit=body.limit,
            include_llm_context=body.llm_context,
        )
        return result["llm_context"] if body.llm_context else result

    @app.post("/api/select-tests")
    def select_tests(body: SelectTestsRequest) -> dict:
        return TestSelectorService(make_uow).select(
            touched_files=tuple(body.touched_files), touched_symbols=tuple(body.touched_symbols),
            candidate_id=body.candidate_id, intent=body.intent, revision=body.revision,
            scope=body.scope, limit=body.limit,
        )

    @app.post("/api/gate")
    def gate(body: GateRequest) -> dict:
        require_writable()
        service = GateService(make_uow)
        threshold = body.blast_radius_threshold if body.blast_radius_threshold is not None else body.threshold
        repo_override = Path(body.repo) if body.repo else None
        try:
            return service.gate(
                staged=body.staged, files=tuple(body.files or ()), revision=body.revision,
                scope=body.scope or ".", threshold=threshold, risk=body.risk,
                strict_api=body.strict_api, repository=repo_override,
            )
        except ValueError as error:
            if "Unable to locate the local Git repository" not in str(error):
                raise HTTPException(status_code=400, detail=str(error))
            from git_advisor.core.git import Repository
            from git_advisor.core.source import file_uri_path

            with make_uow(read=True) as uow:
                settings = uow.index.settings()
            source = settings.get("source_name") or settings.get("source_key") or ""
            local = file_uri_path(str(source)) or str(source)
            repo = Repository(Path(local).expanduser(), allow_lazy_fetch=False)
            return service.gate(
                staged=body.staged, files=tuple(body.files or ()), revision=body.revision,
                scope=body.scope or ".", threshold=threshold, risk=body.risk,
                strict_api=body.strict_api, repository=repo.path,
            )

    @app.post("/api/verify-refactor")
    def verify_refactor(body: VerifyRefactorRequest) -> dict:
        require_writable()
        call_kwargs = dict(
            revision=body.revision, scope=body.scope, candidate_id=body.candidate_id, edits=body.edits,
            intent=body.intent, strict_api=body.strict_api, test_cmd=body.test_cmd,
            timeout=body.timeout, record=body.record, extra_pythonpath=body.extra_pythonpath,
        )
        if body.async_run:
            with lock:
                if state["job"].get("status") == "running":
                    raise HTTPException(status_code=409, detail="A repository job is already running.")
                state["job"] = {"status": "running", "kind": "verify-refactor"}

            def worker() -> None:
                try:
                    service = VerifyService(lambda: make_uow(read=not body.record))
                    result = service.verify(**call_kwargs)
                    outcome = {"status": "ready", "result": result, "verdict": result.get("verdict"),
                               "certified": result.get("certified")}
                except Exception as error:  # keep job state for the viewer
                    outcome = {"status": "failed", "error": str(error)}
                with lock:
                    state["job"] = {"kind": "verify-refactor"} | outcome

            Thread(target=worker, daemon=True).start()
            return JSONResponse(status_code=202, content={"status": "running"})

        service = VerifyService(lambda: make_uow(read=not body.record))
        return service.verify(**call_kwargs)

    @app.post("/api/exclude")
    def exclude(body: ExcludeRequest) -> dict:
        require_writable()
        from git_advisor.core.census import load_config, write_config
        from git_advisor.core.source import file_uri_path

        if not body.exclude or any(not item.strip() for item in body.exclude):
            raise HTTPException(status_code=400, detail="exclude must be a list of non-empty pattern strings.")
        with make_uow(read=True) as uow:
            settings = uow.index.settings()
        source = settings.get("source_name") or settings.get("source_key") or ""
        local = file_uri_path(str(source)) or str(source)
        repo_dir = Path(local).expanduser()
        if str(source).startswith("remote:") or not repo_dir.exists():
            raise HTTPException(status_code=400, detail="Applying .git-advisor.json requires a local clone of the indexed repository.")
        existing = load_config(repo_dir).get("exclude", [])
        merged = list(dict.fromkeys([*existing, *[item.strip() for item in body.exclude]]))
        preview = {
            "schema": "git-advisor-config-v1", "path": str(repo_dir / ".git-advisor.json"),
            "exclude": merged, "added": [item for item in merged if item not in existing],
        }
        if body.dry_run:
            return preview | {"written": False}
        write_config(repo_dir, merged)
        return preview | {"written": True}

    @app.post("/api/indexes/select")
    def select_index(body: IndexSelectRequest) -> dict:
        require_writable()
        target = Path(body.database).expanduser().resolve()
        if not target.is_file():
            raise HTTPException(status_code=400, detail="The selected index file does not exist.")
        state["database"] = target
        with lock:
            state["job"] = {"status": "idle"}
        return {"status": "ok", "database": str(target)}

    @app.post("/api/reindex")
    def reindex() -> JSONResponse:
        require_writable()
        with lock:
            if state["job"].get("status") == "running":
                raise HTTPException(status_code=409, detail="A repository job is already running.")
            state["job"] = {"status": "running", "kind": "reindex"}

        def worker() -> None:
            try:
                from git_advisor.core.source import index_source

                with make_uow(read=True) as uow:
                    settings = uow.index.settings()
                source = settings.get("source_name") or settings.get("source_key")
                if not source:
                    raise ValueError("This index has no source repository to re-index.")
                result = index_source(state["database"], str(source), "HEAD", None, None,
                                      tuple(settings.get("paths", ())),
                                      excludes=tuple(settings.get("excludes", ())))
                outcome = {"status": "ready", "commits": result["commits"],
                           "commits_indexed": result["commits"], "reused": result.get("reused", 0)}
            except Exception as error:
                outcome = {"status": "failed", "error": str(error)}
            with lock:
                state["job"] = {"kind": "reindex"} | outcome

        Thread(target=worker, daemon=True).start()
        return JSONResponse(status_code=202, content={"status": "running"})

    @app.post("/api/connect")
    def connect(body: ConnectRequest) -> JSONResponse:
        require_writable()
        from git_advisor.core.source import index_source, source_path_filters

        if body.limit is not None and body.limit < 1:
            raise HTTPException(status_code=400, detail="The revision count must be a positive integer.")

        def worker() -> None:
            try:
                result = index_source(
                    state["database"], body.source, body.ref.strip() or "HEAD", None, body.limit,
                    source_path_filters(body.paths),
                )
                outcome = {"status": "ready", "commits": result["commits"],
                           "commits_indexed": result["commits"], "reused": result.get("reused", 0),
                           "database": result.get("database")}
            except Exception as error:
                outcome = {"status": "failed", "error": str(error)}
            with lock:
                state["job"] = {"kind": "index"} | outcome

        with lock:
            if state["job"].get("status") == "running":
                raise HTTPException(status_code=409, detail="A repository job is already running.")
            state["job"] = {"status": "running", "kind": "index"}
        Thread(target=worker, daemon=True).start()
        return JSONResponse(status_code=202, content={"status": "running"})

    @app.post("/api/placement")
    def placement(body: PlacementRequest) -> dict:
        from git_advisor.research.placement import Proposal, evaluate

        proposal = Proposal.parse(body.proposal)
        with make_uow(read=True) as uow:
            report = evaluate(uow.index, body.revision, proposal)
        report["forecast"] = {"status": "not_trained"}
        return report

    @app.post("/api/reuse")
    def reuse(body: dict = Body(...)) -> dict:
        from git_advisor.core.source import reuse_catalog
        from git_advisor.research.reuse import ReusePlan, shortlist

        plan = ReusePlan.from_record(body)
        with make_uow(read=True) as uow:
            index = uow.index
            row = index.find(plan.revision)
            sha, graph = row["sha"], index.graph(row)
            settings = index.settings()
            source = settings.get("source_name", settings.get("git_dir"))
            catalog = reuse_catalog(index, sha, settings)
        return shortlist(replace(plan, revision=sha), catalog, graph, source, sha, state["reuse_examples"])

    @app.post("/api/planning/compare")
    def planning_compare(body: dict = Body(...)) -> dict:
        from git_advisor.research.planning import compare

        with make_uow(read=True) as uow:
            result = compare(uow.index, body, state["reuse_examples"])
        return state["planning_log"].save(result)

    @app.post("/api/planning/decision")
    def planning_decision(body: dict = Body(...)) -> dict:
        return state["planning_log"].decide(body)

    @app.get("/api/planning/packet")
    def planning_packet(id: str = Query(...)) -> dict:
        return state["planning_log"].read(id)

    @app.get("/api/forecast/context")
    def forecast_context() -> dict:
        from git_advisor.core.index import index_identity

        with make_uow(read=True) as uow:
            return {
                "schema": "forecast-context-v1",
                "base_sha": uow.index.find(None)["sha"],
                "index": index_identity(uow.index),
            }

    @app.post("/api/forecast")
    def forecast_route(body: dict = Body(...)):
        from git_advisor.core.artifacts import record_bytes
        from git_advisor.research.placement import repo_path
        from git_advisor.research.prospective import forecast

        if "request" not in body:
            raise HTTPException(status_code=400, detail="Provide a forecast request with optional scope, depth, and clusters.")
        depth = body.get("depth", 3)
        count = body.get("clusters")
        if type(depth) is not int or depth < 1 or (count is not None and (type(count) is not int or count < 2)):
            raise HTTPException(status_code=400, detail="Use a positive module depth and at least two groups if a group count is supplied.")
        with make_uow(read=True) as uow:
            result = forecast(uow.index, body["request"], repo_path(body.get("scope", ".")), depth, count)
        return Response(content=record_bytes(result), media_type="application/json")

    static_path = static_dir or Path(__file__).resolve().parents[2] / "viewer" / "web"
    if static_path.is_dir():
        app.mount("/", StaticFiles(directory=static_path, html=True), name="web")
    return app
