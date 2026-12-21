"""HTTP server, CSP, static assets, background jobs, and API dispatch for the local viewer."""

from contextlib import closing
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sqlite3
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit
import webbrowser

from git_advisor.core.graph import Graph, graph_delta
from git_advisor.core.index import Index
from git_advisor.core.source import cache_documents, index_source
from git_advisor.research.jepa_data import index_identity, learning_module, model_path
from git_advisor.research.planning import PlanningLog
from git_advisor.research.reuse import load_examples, shortlist
from git_advisor.advisor import verifier as api_verify


ASSETS = Path(__file__).with_name("web")
FILES = {
    "/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
    "/advise.js": ("advise.js", "text/javascript"), "/audit.js": ("audit.js", "text/javascript"),
    "/gate.js": ("gate.js", "text/javascript"), "/corpus.js": ("corpus.js", "text/javascript"),
    "/placement.js": ("placement.js", "text/javascript"), "/embedding.js": ("embedding.js", "text/javascript"),
    "/forecast.js": ("forecast.js", "text/javascript"), "/project-space.js": ("project-space.js", "text/javascript"),
    "/reuse": ("reuse.html", "text/html"), "/reuse.js": ("reuse.js", "text/javascript"),
    "/reuse.css": ("reuse.css", "text/css"), "/planning": ("planning.html", "text/html"),
    "/planning.js": ("planning.js", "text/javascript"), "/planning.css": ("planning.css", "text/css"),
    "/styles.css": ("styles.css", "text/css"),
}
# All assets are local; CSP keeps the viewer strictly same-origin and blocker-free.
CSP = "default-src 'self'; frame-ancestors 'none'; object-src 'none'"
GET_FILES = {route: (asset, ctype) for route, (asset, ctype) in FILES.items()}

# Re-export API handler functions implemented in split modules
from . import api_advisor, api_research  # noqa: E402


class Viewer(ThreadingHTTPServer):
    def __init__(self, database: Path, port: int, *, forecast_only: bool = False,
                 reuse_checks: Path | None = None, read_only: bool = False):
        self.database = database.resolve()
        self.forecast_only = forecast_only or read_only
        self.read_only = self.forecast_only
        self.reuse_examples = load_examples(reuse_checks)
        self.planning_log = PlanningLog(self.database.with_suffix(".planning.sqlite"))
        self.job = {"status": "idle"}
        self.job_lock = Lock()
        super().__init__(("127.0.0.1", port), ViewerRequest)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = f"http://{self.host}"

    def read_index(self) -> sqlite3.Connection:
        return self.read_index_at(self.database)

    @staticmethod
    def read_index_at(database: Path) -> sqlite3.Connection:
        connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        connection.execute("BEGIN")
        return connection

    def start_job(self, kind: str, target, *arguments) -> bool:
        with self.job_lock:
            if self.job["status"] == "running":
                return False
            self.job = {"status": "running", "kind": kind}
            Thread(target=target, args=arguments, daemon=True).start()
            return True

    def index(self, source: str, ref: str, limit: int | None, prefixes: tuple[str, ...],
              *, excludes: tuple[str, ...] = (), scip: Path | None = None,
              allow_scip_downgrade: bool = False) -> None:
        try:
            result = index_source(self.database, source, ref, None, limit, prefixes,
                                   excludes=excludes, scip=scip,
                                   allow_scip_downgrade=allow_scip_downgrade)
            outcome = {"status": "ready", "commits": result["commits"], "commits_indexed": result["commits"],
                       "reused": result.get("reused", 0), "database": result.get("database")}
        except (OSError, ValueError, sqlite3.Error) as error:
            outcome = {"status": "failed", "error": str(error)}
        with self.job_lock:
            self.job = {"kind": "index"} | outcome

    def reindex(self) -> None:
        try:
            with closing(self.read_index()) as connection:
                index = Index(connection)
                settings = index.settings()
                source = settings.get("source_name") or settings.get("source_key")
                paths = tuple(settings.get("paths", ()))
                excludes = tuple(settings.get("excludes", ()))
            if not source:
                raise ValueError("This index has no source repository to re-index.")
            result = index_source(self.database, str(source), "HEAD", None, None, paths, excludes=excludes)
            outcome = {"status": "ready", "commits": result["commits"], "commits_indexed": result["commits"],
                       "reused": result.get("reused", 0)}
        except (OSError, ValueError, sqlite3.Error) as error:
            outcome = {"status": "failed", "error": str(error)}
        with self.job_lock:
            self.job = {"kind": "reindex"} | outcome

    def train(self, revision: str, scope: str) -> None:
        try:
            research = learning_module()
            with closing(self.read_index()) as connection:
                predictor = research.train(Index(connection), revision, scope, [])
                research.save(predictor, model_path(self.database, scope))
            outcome = {"status": "ready", "scope": scope, "evaluation": predictor.metadata["evaluation"]}
        except (OSError, ValueError, sqlite3.Error) as error:
            outcome = {"status": "failed", "error": str(error)}
        with self.job_lock:
            self.job = {"kind": "train-predictor"} | outcome

    def documents(self, revision: str) -> None:
        try:
            outcome = {"status": "ready"} | cache_documents(self.database, revision)
        except (OSError, ValueError, sqlite3.Error) as error:
            outcome = {"status": "failed", "error": str(error), "revision": revision}
        with self.job_lock:
            self.job = {"kind": "project-documents"} | outcome

    def verify_job(self, arguments: dict) -> None:
        try:
            call_args = {key: value for key, value in arguments.items() if key != "record"}
            with closing(self.read_index()) as connection:
                result = api_verify.verify_refactor(Index(connection), **call_args)
            if arguments.get("record"):
                result["verification_id"] = api_verify.record_verification(self.database, result)
            outcome = {"status": "ready", "result": result,
                       "verdict": result.get("verdict"), "certified": result.get("certified")}
        except Exception as error:  # keep job state failed for any verifier failure
            outcome = {"status": "failed", "error": str(error)}
        with self.job_lock:
            self.job = {"kind": "verify-refactor"} | outcome


class ViewerRequest(BaseHTTPRequestHandler):
    server: Viewer

    def log_message(self, format, *args):
        pass

    def reply(self, content: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CSP)
        self.end_headers()
        self.wfile.write(content)

    def json(self, data: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.reply(json.dumps(data).encode("utf-8"), "application/json", status)

    def do_GET(self) -> None:
        if self.headers.get("Host") != self.server.host:
            self.json({"error": "Open the viewer through its localhost address."}, HTTPStatus.FORBIDDEN)
            return
        route = urlsplit(self.path)
        path = route.path
        try:
            if path == "/api/forecast/context":
                with closing(self.server.read_index()) as connection:
                    index = Index(connection)
                    self.json({"schema": "forecast-context-v1", "base_sha": index.find(None)["sha"],
                               "index": index_identity(index)})
            elif self.server.forecast_only:
                self.json({"error": "This endpoint is unavailable in forecast-only mode."}, HTTPStatus.NOT_FOUND)
            elif path in GET_FILES:
                asset, content_type = GET_FILES[path]
                self.reply((ASSETS / asset).read_bytes(), content_type)
            elif path in {"/api/indexes", "/api/freshness", "/api/report", "/api/census"}:
                api_advisor.handle_get(self, path, parse_qs(route.query), read_only=self.server.forecast_only)
            elif path == "/api/index":
                if self.server.database.is_file():
                    with closing(self.server.read_index()) as connection:
                        index = Index(connection)
                        payload = index.description()
                        settings = index.settings()
                        payload["database"] = str(self.server.database)
                        payload["settings"] = settings
                        payload["scip"] = {"covered_files": settings.get("scip_covered_files", 0),
                                          "enabled": bool(settings.get("scip_covered_files", 0))}
                        payload["read_only"] = self.server.forecast_only
                        self.json(payload)
                else:
                    self.json({"source": None, "paths": [], "revisions": [], "database": str(self.server.database),
                               "read_only": self.server.forecast_only,
                               "settings": {}, "scip": {"covered_files": 0, "enabled": False}})
            elif path == "/api/status":
                self.json(self.server.job)
            elif path in {"/api/graph", "/api/embedding-space", "/api/project-space", "/api/project-clusters",
                          "/api/group-motion", "/api/reuse/examples", "/api/planning/packet"}:
                api_research.handle_get(self, path, parse_qs(route.query))
            else:
                self.json({"error": "This page does not exist."}, HTTPStatus.NOT_FOUND)
        except (OSError, ValueError, sqlite3.Error) as error:
            self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def do_POST(self) -> None:
        if (self.headers.get("Host") != self.server.host or self.headers.get("Origin") != self.server.url
                or self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json"):
            self.json({"error": "Send this request from the local viewer."}, HTTPStatus.FORBIDDEN)
            return
        routes = {"/api/forecast", "/api/advise", "/api/optimize-structure", "/api/select-tests"}
        if not self.server.forecast_only:
            routes.update({"/api/indexes/select", "/api/gate", "/api/reindex", "/api/connect", "/api/exclude", "/api/verify-refactor",
                           "/api/placement", "/api/forecast-space", "/api/bubble-forecast", "/api/train-predictor", "/api/train-jepa",
                           "/api/project-documents", "/api/reuse", "/api/planning/compare",
                           "/api/planning/decision", "/api/planning/optimize-embedding"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.path not in routes:
                if 0 < size <= 16384:
                    self.rfile.read(size)
                self.json({"error": "This page does not exist."}, HTTPStatus.NOT_FOUND)
                return
            if not 0 < size <= 65536:
                raise ValueError("Enter connection or proposal details within 64 KB.")
            data = json.loads(self.rfile.read(size))
            if self.path == "/api/advise":
                self.advise_request(data); return
            if self.path == "/api/optimize-structure":
                self.optimize_structure_request(data); return
            if self.path == "/api/select-tests":
                self.select_tests_request(data); return
            if self.path == "/api/gate":
                api_advisor.handle_gate(self, data); return
            if self.path == "/api/reindex":
                self.reindex_request(data); return
            if self.path == "/api/exclude":
                api_advisor.handle_exclude(self, data); return
            if self.path == "/api/indexes/select":
                self.select_index(data); return
            if self.path == "/api/verify-refactor":
                self.verify_refactor_request(data); return
            if self.path == "/api/forecast":
                self.prospective_forecast(data); return
            if self.path in {"/api/placement", "/api/reuse", "/api/planning/compare", "/api/planning/decision",
                             "/api/planning/optimize-embedding", "/api/forecast-space", "/api/bubble-forecast",
                             "/api/train-predictor", "/api/train-jepa", "/api/project-documents", "/api/connect"}:
                api_research.handle_post(self, self.path, data); return
            raise ValueError("Unknown API route.")
        except (OSError, ValueError, sqlite3.Error) as error:
            self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    # Advisor request methods kept here as thin adapters around api_advisor
    def advise_request(self, data) -> None:
        api_advisor.handle_advise(self, data)

    def optimize_structure_request(self, data) -> None:
        api_advisor.handle_optimize_structure(self, data)

    def select_tests_request(self, data) -> None:
        api_advisor.handle_select_tests(self, data)

    def verify_refactor_request(self, data) -> None:
        api_advisor.handle_verify_refactor(self, data)

    def select_index(self, data) -> None:
        if not isinstance(data, dict) or not isinstance(data.get("database"), str) or not data["database"].strip():
            raise ValueError("Provide a database path to switch to.")
        target = Path(data["database"]).expanduser().resolve()
        if not target.is_file():
            raise ValueError("The selected index file does not exist.")
        with closing(self.server.read_index_at(target)) as connection:
            row = connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'git_advisor_index'").fetchone()
            if not row:
                raise ValueError("The selected file is not a git_advisor index.")
        self.server.database = target
        with self.server.job_lock:
            self.server.job = {"status": "idle"}
        self.json({"status": "ok", "database": str(target)})

    def reindex_request(self, data) -> None:
        if not isinstance(data, dict) or data not in ({},):
            raise ValueError("Provide an empty JSON object to re-index.")
        started = self.server.start_job("reindex", self.server.reindex)
        if started:
            self.json({"status": "running"}, HTTPStatus.ACCEPTED)
        else:
            self.json({"error": "A repository job is already running."}, HTTPStatus.CONFLICT)

    # Legacy direct methods used by the old dispatch / tests
    def graph(self, options: dict[str, list[str]]) -> None:
        api_research.graph(self, options)

    def embedding_space(self, options: dict[str, list[str]]) -> None:
        api_research.embedding_space(self, options)

    def project_space(self, options: dict[str, list[str]], route: str) -> None:
        api_research.project_space(self, options, route)

    def prospective_forecast(self, data) -> None:
        api_research.prospective_forecast(self, data)

    def placement(self, data) -> None:
        api_research.placement(self, data)

    @staticmethod
    def revision(data) -> str:
        return api_research.revision(data)

    @staticmethod
    def forecast_scope(data: dict) -> str:
        return api_research.forecast_scope(data)

    def forecast_artifact(self, scope: str) -> Path:
        return api_research.forecast_artifact(self, scope)


def serve(database: Path, port: int, open_browser: bool, *, forecast_only: bool = False,
          reuse_checks: Path | None = None) -> None:
    with Viewer(database, port, forecast_only=forecast_only, reuse_checks=reuse_checks) as server:
        service = "Forecast API" if forecast_only else "Project Graph"
        print(f"{service} is available at {server.url}", flush=True)
        if open_browser and not forecast_only:
            Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
