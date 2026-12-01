from contextlib import closing
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit
import webbrowser

from .graph import Graph, graph_delta
from .index import Index
from .jepa_data import Action, index_identity, learning_module, model_path
from .placement import Proposal, evaluate, repo_path, required_text
from .planning import PlanningLog, compare as compare_plans
from .reuse import ReusePlan, load_examples, shortlist
from .source import cache_documents, index_source, reuse_catalog, source_path_filters


ASSETS = Path(__file__).with_name("web")
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/placement.js": ("placement.js", "text/javascript"), "/embedding.js": ("embedding.js", "text/javascript"),
         "/forecast.js": ("forecast.js", "text/javascript"),
         "/project-space.js": ("project-space.js", "text/javascript"),
         "/reuse": ("reuse.html", "text/html"), "/reuse.js": ("reuse.js", "text/javascript"),
         "/reuse.css": ("reuse.css", "text/css"),
         "/planning": ("planning.html", "text/html"), "/planning.js": ("planning.js", "text/javascript"),
         "/planning.css": ("planning.css", "text/css"),
         "/styles.css": ("styles.css", "text/css")}


class Viewer(ThreadingHTTPServer):
    def __init__(self, database: Path, port: int, *, forecast_only: bool = False,
                 reuse_checks: Path | None = None):
        self.database = database.resolve()
        self.forecast_only = forecast_only
        self.reuse_examples = load_examples(reuse_checks)
        self.planning_log = PlanningLog(self.database.with_suffix(".planning.sqlite"))
        self.job = {"status": "idle"}
        self.job_lock = Lock()
        super().__init__(("127.0.0.1", port), ViewerRequest)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = f"http://{self.host}"

    def read_index(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)
        connection.execute("BEGIN")
        return connection

    def start_job(self, kind: str, target, *arguments) -> bool:
        with self.job_lock:
            if self.job["status"] == "running":
                return False
            self.job = {"status": "running", "kind": kind}
            Thread(target=target, args=arguments, daemon=True).start()
            return True

    def index(self, source: str, ref: str, limit: int | None, prefixes: tuple[str, ...]) -> None:
        try:
            result = index_source(self.database, source, ref, None, limit, prefixes)
            outcome = {"status": "ready", "commits": result["commits"]}
        except (OSError, ValueError, sqlite3.Error) as error:
            outcome = {"status": "failed", "error": str(error)}
        with self.job_lock:
            self.job = {"kind": "index"} | outcome

    def train(self, revision: str, scope: str) -> None:
        try:
            jepa = learning_module()
            with closing(self.read_index()) as connection:
                predictor = jepa.train(Index(connection), revision, scope, [])
                jepa.save(predictor, model_path(self.database, scope))
            outcome = {"status": "ready", "scope": scope, "evaluation": predictor.metadata["evaluation"]}
        except (OSError, ValueError, sqlite3.Error) as error:
            outcome = {"status": "failed", "error": str(error)}
        with self.job_lock:
            self.job = {"kind": "train-jepa"} | outcome

    def documents(self, revision: str) -> None:
        try:
            outcome = {"status": "ready"} | cache_documents(self.database, revision)
        except (OSError, ValueError, sqlite3.Error) as error:
            outcome = {"status": "failed", "error": str(error), "revision": revision}
        with self.job_lock:
            self.job = {"kind": "project-documents"} | outcome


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
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'")
        self.end_headers()
        self.wfile.write(content)

    def json(self, data: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.reply(json.dumps(data).encode("utf-8"), "application/json", status)

    def do_GET(self) -> None:
        if self.headers.get("Host") != self.server.host:
            self.json({"error": "Open the viewer through its localhost address."}, HTTPStatus.FORBIDDEN)
            return
        route = urlsplit(self.path)
        try:
            if route.path == "/api/forecast/context":
                with closing(self.server.read_index()) as connection:
                    index = Index(connection)
                    self.json({"schema": "forecast-context-v1", "base_sha": index.find(None)["sha"],
                               "index": index_identity(index)})
            elif self.server.forecast_only:
                self.json({"error": "This endpoint is unavailable in forecast-only mode."}, HTTPStatus.NOT_FOUND)
            elif route.path in FILES:
                asset, content_type = FILES[route.path]
                self.reply((ASSETS / asset).read_bytes(), content_type)
            elif route.path == "/api/index":
                if self.server.database.is_file():
                    with closing(self.server.read_index()) as connection:
                        self.json(Index(connection).description())
                else:
                    self.json({"source": None, "paths": [], "revisions": []})
            elif route.path == "/api/status":
                self.json(self.server.job)
            elif route.path == "/api/planning/packet":
                packet_id = parse_qs(route.query).get("id", [""])[0]
                self.json(self.server.planning_log.read(packet_id))
            elif route.path == "/api/reuse/examples":
                with closing(self.server.read_index()) as connection:
                    index = Index(connection)
                    revisions = {row[0] for row in connection.execute("SELECT sha FROM jepa_snapshots")}
                self.json({"examples": [{"label": example["label"], "plan": example["plan"]}
                                       for example in self.server.reuse_examples
                                       if example["plan"]["revision"] in revisions]})
            elif route.path == "/api/graph":
                self.graph(parse_qs(route.query))
            elif route.path == "/api/embedding-space":
                self.embedding_space(parse_qs(route.query))
            elif route.path in {"/api/project-space", "/api/project-clusters", "/api/group-motion"}:
                self.project_space(parse_qs(route.query), route.path)
            else:
                self.json({"error": "This page does not exist."}, HTTPStatus.NOT_FOUND)
        except (OSError, ValueError, sqlite3.Error) as error:
            self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def graph(self, options: dict[str, list[str]]) -> None:
        revision = options.get("revision", [None])[0]
        scope = options.get("scope", [None])[0]
        with closing(self.server.read_index()) as connection:
            index = Index(connection)
            row = index.find(revision)
            current = index.graph(row, scope)
            previous_row = connection.execute("SELECT * FROM jepa_snapshots WHERE position = ?",
                                              (row["position"] - 1,)).fetchone()
            previous = index.graph(previous_row, scope) if previous_row is not None else Graph()
            delta = graph_delta(previous, current) if previous_row is not None else None
        self.json({"revision": row["sha"], "scope": scope, "delta": delta} | current.as_record())

    def embedding_space(self, options: dict[str, list[str]]) -> None:
        jepa = learning_module()
        from .embedding_space import describe

        scope = options.get("scope", ["."])[0].replace("\\", "/").strip().strip("/") or "."
        artifact = self.forecast_artifact(scope)
        error = None
        model = None
        if artifact.is_file():
            try:
                model = jepa.load(artifact)
            except ValueError as problem:
                error = str(problem)
        with closing(self.server.read_index()) as connection:
            result = describe(Index(connection), scope, model)
        if error:
            result["forecast_status"] = error
        self.json(result)

    def project_space(self, options: dict[str, list[str]], route: str) -> None:
        learning_module()
        from .project_space import build

        revision = options.get("revision", [None])[0]
        scope = options.get("scope", ["."])[0]
        depth = int(options.get("depth", ["3"])[0])
        count = options.get("k", [None])[0]
        with closing(self.server.read_index()) as connection:
            index = Index(connection)
            if route == "/api/group-motion":
                from .group_motion import build as motion

                result = motion(index, revision, scope, depth, int(count) if count is not None else None, 120,
                                include_vectors=True)
            else:
                result = build(index, revision, scope, depth)
        if route == "/api/project-clusters":
            from .project_clusters import cluster

            result = cluster(result, int(count) if count is not None else None)
        self.json(result)

    def do_POST(self) -> None:
        if (self.headers.get("Host") != self.server.host or self.headers.get("Origin") != self.server.url
                or self.headers.get_content_type() != "application/json"):
            self.json({"error": "Send this request from the local viewer."}, HTTPStatus.FORBIDDEN)
            return
        routes = {"/api/forecast", "/api/advise", "/api/optimize-structure", "/api/select-tests"}
        if not self.server.forecast_only:
            routes.update({"/api/connect", "/api/placement", "/api/forecast-space", "/api/bubble-forecast",
                           "/api/train-jepa", "/api/project-documents", "/api/reuse", "/api/planning/compare",
                           "/api/planning/decision", "/api/planning/optimize-embedding", "/api/verify-refactor"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.path not in routes:
                # Read a bounded body so closing the connection preserves the response on Windows.
                if 0 < size <= 16384:
                    self.rfile.read(size)
                self.json({"error": "This page does not exist."}, HTTPStatus.NOT_FOUND)
                return
            if not 0 < size <= 16384:
                raise ValueError("Enter connection or proposal details within 16 KB.")
            data = json.loads(self.rfile.read(size))
            if self.path == "/api/forecast":
                self.prospective_forecast(data)
                return
            if self.path == "/api/advise":
                self.advise_request(data)
                return
            if self.path == "/api/optimize-structure":
                self.optimize_structure_request(data)
                return
            if self.path == "/api/select-tests":
                self.select_tests_request(data)
                return
            if self.path == "/api/verify-refactor":
                self.verify_refactor_request(data)
                return
            if self.path == "/api/placement":
                self.placement(data)
                return
            if self.path == "/api/reuse":
                self.reuse(data)
                return
            if self.path == "/api/planning/compare":
                with closing(self.server.read_index()) as connection:
                    result = compare_plans(Index(connection), data, self.server.reuse_examples)
                self.json(self.server.planning_log.save(result), HTTPStatus.CREATED)
                return
            if self.path == "/api/planning/decision":
                self.json(self.server.planning_log.decide(data))
                return
            if self.path == "/api/planning/optimize-embedding":
                self.optimize_embedding(data)
                return
            if self.path == "/api/forecast-space":
                self.forecast_space(data)
                return
            if self.path == "/api/bubble-forecast":
                self.bubble_forecast(data)
                return
            if self.path == "/api/train-jepa":
                started = self.server.start_job("train-jepa", self.server.train, self.revision(data), self.forecast_scope(data))
            elif self.path == "/api/project-documents":
                started = self.server.start_job("project-documents", self.server.documents, self.revision(data))
            else:
                started = self.connect(data)
        except (OSError, ValueError, sqlite3.Error) as error:
            self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        if started:
            self.json({"status": "running"}, HTTPStatus.ACCEPTED)
        else:
            self.json({"error": "A repository job is already running."}, HTTPStatus.CONFLICT)

    def optimize_embedding(self, data) -> None:
        from .planning import record

        value = record(data, {"packet_id"}, ("objective",))
        try:
            from .embedding_optimizer import optimize
        except ModuleNotFoundError as error:
            if error.name != "numpy":
                raise
            raise ValueError("Install the embeddings extra to simulate graph changes.") from error
        packet = self.server.planning_log.read(value["packet_id"])["packet"]
        with closing(self.server.read_index()) as connection:
            result = optimize(Index(connection), packet["request"], value.get("objective"))
            if result["base_graph_sha256"] != packet["repository"]["base_graph_sha256"]:
                raise ValueError("The indexed base graph changed. Compare the plans again.")
            self.json(result)

    def reuse(self, data) -> None:
        plan = ReusePlan.from_record(data)
        with closing(self.server.read_index()) as connection:
            index = Index(connection)
            row = index.find(plan.revision)
            sha, graph = row["sha"], index.graph(row)
            settings = index.settings()
            source = settings.get("source_name", settings.get("git_dir"))
            catalog = reuse_catalog(index, sha, settings)
        self.json(shortlist(replace(plan, revision=sha), catalog, graph, source, sha, self.server.reuse_examples))

    def advise_request(self, data) -> None:
        learning_module()
        from .advisor import advise
        from .planning import record

        value = record(data, {"intent"}, ("revision", "scope", "top_k", "horizon", "anchors", "train_ranker", "llm_context"))
        anchors = value.get("anchors", [])
        if not isinstance(anchors, list) or any(not isinstance(item, str) for item in anchors):
            raise ValueError("Anchors must be a list of repository-relative paths.")
        top_k = value.get("top_k", 5)
        horizon = value.get("horizon", 10)
        train_ranker = value.get("train_ranker", True)
        llm_context = value.get("llm_context", False)
        if type(train_ranker) is not bool or type(llm_context) is not bool:
            raise ValueError("train_ranker and llm_context must be booleans.")
        with closing(self.server.read_index()) as connection:
            result = advise(
                Index(connection),
                value["intent"],
                revision=value.get("revision"),
                scope=self.forecast_scope(value),
                top_k=top_k,
                horizon=horizon,
                anchors=tuple(anchors),
                train_ranker=train_ranker,
                include_llm_context=llm_context,
            )
        self.json(result["llm_context"] if llm_context else result)

    def optimize_structure_request(self, data) -> None:
        learning_module()
        from .advisor import optimize_structure
        from .planning import record

        value = record(data, set(), ("revision", "scope", "horizon", "limit", "llm_context"))
        llm_context = value.get("llm_context", False)
        if type(llm_context) is not bool:
            raise ValueError("llm_context must be a boolean.")
        with closing(self.server.read_index()) as connection:
            result = optimize_structure(
                Index(connection),
                revision=value.get("revision"),
                scope=self.forecast_scope(value),
                horizon=value.get("horizon", 10),
                limit=value.get("limit", 10),
                include_llm_context=llm_context,
            )
        self.json(result["llm_context"] if llm_context else result)

    def select_tests_request(self, data) -> None:
        from .advisor import select_tests
        from .planning import record

        value = record(data, set(), ("touched_files", "touched_symbols", "candidate_id", "intent", "revision", "scope", "limit"))
        touched_files = value.get("touched_files", [])
        touched_symbols = value.get("touched_symbols", [])
        if not isinstance(touched_files, list) or not all(isinstance(x, str) for x in touched_files):
            raise ValueError("touched_files must be a list of strings.")
        if not isinstance(touched_symbols, list) or not all(isinstance(x, str) for x in touched_symbols):
            raise ValueError("touched_symbols must be a list of strings.")
        limit = value.get("limit", 5)
        if type(limit) is not int or limit < 1 or limit > 50:
            raise ValueError("limit must be an integer between 1 and 50.")
        with closing(self.server.read_index()) as connection:
            result = select_tests(
                Index(connection),
                touched_files=touched_files,
                touched_symbols=touched_symbols,
                intent=value.get("intent", ""),
                revision=value.get("revision"),
                scope=self.forecast_scope(value),
                candidate_id=value.get("candidate_id"),
                limit=limit,
            )
        self.json(result)

    def verify_refactor_request(self, data) -> None:
        from .advisor import record_verification, verify_refactor
        from .planning import record

        value = record(
            data, set(),
            ("revision", "scope", "candidate_id", "edits", "intent", "test_cmd", "timeout", "record"),
        )
        test_cmd = value.get("test_cmd")
        if test_cmd is not None and (not isinstance(test_cmd, list) or not all(isinstance(x, str) and x for x in test_cmd)):
            raise ValueError("test_cmd must be a non-empty list of command arguments.")
        record_flag = value.get("record", False)
        if type(record_flag) is not bool:
            raise ValueError("record must be a boolean.")
        timeout = value.get("timeout", 120)
        if type(timeout) is not int or timeout < 1 or timeout > 600:
            raise ValueError("timeout must be an integer between 1 and 600 seconds.")
        with closing(self.server.read_index()) as connection:
            result = verify_refactor(
                Index(connection),
                revision=value.get("revision"),
                scope=self.forecast_scope(value),
                candidate_id=value.get("candidate_id"),
                edits=value.get("edits"),
                intent=value.get("intent"),
                test_cmd=test_cmd,
                timeout=timeout,
                record_db=None,
            )
        if record_flag:
            result["verification_id"] = record_verification(self.server.database, result)
        self.json(result)

    def prospective_forecast(self, data) -> None:
        if not isinstance(data, dict) or "request" not in data or data.keys() - {"request", "scope", "depth", "clusters"}:
            raise ValueError("Provide a forecast request with optional scope, depth, and clusters.")
        scope = self.forecast_scope(data)
        depth, count = data.get("depth", 3), data.get("clusters")
        if type(depth) is not int or depth < 1 or (count is not None and (type(count) is not int or count < 2)):
            raise ValueError("Use a positive module depth and at least two groups if a group count is supplied.")
        learning_module()
        from .prospective import forecast, record_bytes

        with closing(self.server.read_index()) as connection:
            result = forecast(Index(connection), data["request"], scope, depth, count)
        self.reply(record_bytes(result), "application/json")

    def connect(self, data) -> bool:
        if not isinstance(data, dict) or not isinstance(data.get("source"), str) or not data["source"].strip():
            raise ValueError("Enter a repository path or Git URL.")
        ref = data.get("ref", "HEAD")
        paths = data.get("paths", [])
        limit = data.get("limit")
        if not isinstance(ref, str) or not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            raise ValueError("Enter a Git ref and optional repository-relative paths.")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("The revision count must be a positive integer.")
        return self.server.start_job("index", self.server.index, data["source"], ref.strip() or "HEAD", limit,
                                     source_path_filters(paths))

    @staticmethod
    def revision(data) -> str:
        if not isinstance(data, dict) or not isinstance(data.get("revision"), str) or not data["revision"].strip():
            raise ValueError("Select a base revision for the proposal.")
        return data["revision"].strip()

    @staticmethod
    def forecast_scope(data: dict) -> str:
        return repo_path(required_text(data.get("scope", "."), "an indexed scope"))

    def forecast_artifact(self, scope: str) -> Path:
        scoped = model_path(self.server.database, scope)
        return scoped if scoped.is_file() else model_path(self.server.database)

    def bubble_forecast(self, data) -> None:
        revision = self.revision(data)
        scope = self.forecast_scope(data)
        depth, count = data.get("depth", 3), data.get("clusters")
        if type(depth) is not int or (count is not None and type(count) is not int):
            raise ValueError("Enter whole numbers for module depth and groups.")
        action = Action(required_text(data.get("action"), "a change type").lower(),
                        required_text(data.get("intent"), "a planned change"))
        learning_module()
        from .bubble_forecast import forecast, planned_file_paths

        paths = tuple(planned_file_paths(data.get("planned_paths", [])))
        with closing(self.server.read_index()) as connection:
            self.json(forecast(Index(connection), revision, scope, depth, count, action, paths=paths))

    def forecast_space(self, data) -> None:
        revision = self.revision(data)
        scope = self.forecast_scope(data)
        if "proposal" in data:
            change = Proposal.parse(data["proposal"])
        else:
            change = Action(required_text(data.get("action"), "a change type").lower(),
                            required_text(data.get("intent"), "a change description"), provenance="proposed_plan")
        basis = data.get("basis", "motifs")
        if basis == "structure" and isinstance(change, Action):
            learning_module()
            from .structure_forecast import build

            with closing(self.server.read_index()) as connection:
                self.json(build(Index(connection), revision, scope, change.label, change.intent))
            return
        if basis != "motifs":
            raise ValueError("Use exact structural history for a planned action or typed motifs for a placement comparison.")
        jepa = learning_module()
        from .embedding_space import predict_space

        artifact = self.forecast_artifact(scope)
        if not artifact.is_file():
            raise ValueError("Train a predictor for the selected scope and base commit.")
        model = jepa.load(artifact)
        if model.metadata["scope"] != scope:
            raise ValueError("Train a predictor for the selected scope.")
        with closing(self.server.read_index()) as connection:
            self.json(predict_space(Index(connection), revision, model, change))

    def placement(self, data) -> None:
        revision = self.revision(data)
        proposal = Proposal.parse(data.get("proposal"))
        with closing(self.server.read_index()) as connection:
            index = Index(connection)
            report = evaluate(index, revision, proposal)
            predictor = model_path(self.server.database)
            if predictor.is_file():
                try:
                    jepa = learning_module()
                    report["forecast"] = jepa.forecast(index, revision, proposal, jepa.load(predictor), report)
                except (OSError, ValueError) as error:
                    report["forecast"] = {"status": "unavailable", "reason": str(error)}
            else:
                report["forecast"] = {"status": "not_trained"}
        self.json(report)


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
