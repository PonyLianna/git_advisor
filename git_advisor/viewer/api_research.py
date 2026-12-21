"""Legacy research and graph API handlers kept for backwards compatibility with /reuse, /planning, and dialogs."""

from contextlib import closing
from dataclasses import replace
import json
from urllib.parse import urlsplit
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from git_advisor.core.graph import Graph, graph_delta
from git_advisor.core.index import Index
from git_advisor.core.source import index_source, reuse_catalog, source_path_filters
from git_advisor.research.jepa_data import learning_module, model_path
from git_advisor.research.placement import Proposal, evaluate, required_text
from git_advisor.research.jepa_data import Action
from git_advisor.research.planning import compare as compare_plans
from git_advisor.research.reuse import ReusePlan, shortlist
from git_advisor.research.placement import repo_path


def revision(data) -> str:
    if not isinstance(data, dict) or not isinstance(data.get("revision"), str) or not data["revision"].strip():
        raise ValueError("Select a base revision for the proposal.")
    return data["revision"].strip()


def forecast_scope(data: dict) -> str:
    return repo_path(required_text(data.get("scope", "."), "an indexed scope"))


def handle_get(request, path: str, options: dict) -> None:
    if path == "/api/graph":
        graph(request, options)
    elif path == "/api/embedding-space":
        embedding_space(request, options)
    elif path in {"/api/project-space", "/api/project-clusters", "/api/group-motion"}:
        project_space(request, options, path)
    elif path == "/api/planning/packet":
        packet_id = options.get("id", [""])[0]
        request.json(request.server.planning_log.read(packet_id))
    elif path == "/api/reuse/examples":
        with closing(request.server.read_index()) as connection:
            index = Index(connection)
            revisions = {row[0] for row in connection.execute("SELECT sha FROM git_advisor_snapshots")}
        request.json({"examples": [{"label": example["label"], "plan": example["plan"]}
                                   for example in request.server.reuse_examples
                                   if example["plan"]["revision"] in revisions]})
    else:
        request.json({"error": "This page does not exist."}, 404)


def handle_post(request, path: str, data) -> None:
    if path == "/api/placement":
        placement(request, data)
    elif path == "/api/reuse":
        reuse(request, data)
    elif path == "/api/planning/compare":
        with closing(request.server.read_index()) as connection:
            result = compare_plans(Index(connection), data, request.server.reuse_examples)
        request.json(request.server.planning_log.save(result), 201)
    elif path == "/api/planning/decision":
        request.json(request.server.planning_log.decide(data))
    elif path == "/api/planning/optimize-embedding":
        optimize_embedding(request, data)
    elif path == "/api/forecast-space":
        forecast_space(request, data)
    elif path == "/api/bubble-forecast":
        bubble_forecast(request, data)
    elif path in {"/api/train-predictor", "/api/train-jepa"}:
        started = request.server.start_job("train-predictor", request.server.train, revision(data), forecast_scope(data))
        _job_started(request, started)
    elif path == "/api/project-documents":
        started = request.server.start_job("project-documents", request.server.documents, revision(data))
        _job_started(request, started)
    elif path == "/api/connect":
        connect(request, data)
    else:
        request.json({"error": "This page does not exist."}, 404)


def _job_started(request, started: bool) -> None:
    if started:
        request.json({"status": "running"}, 202)
    else:
        request.json({"error": "A repository job is already running."}, 409)


def connect(request, data) -> None:
    if not isinstance(data, dict) or not isinstance(data.get("source"), str) or not data["source"].strip():
        raise ValueError("Enter a repository path or Git URL.")
    ref = data.get("ref", "HEAD")
    paths = data.get("paths", [])
    limit = data.get("limit")
    if not isinstance(ref, str) or not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
        raise ValueError("Enter a Git ref and optional repository-relative paths.")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("The revision count must be a positive integer.")
    if request.server.forecast_only:
        raise ValueError("Connecting repositories is disabled in forecast-only mode.")
    started = request.server.start_job("index", request.server.index, data["source"], ref.strip() or "HEAD",
                                       limit, source_path_filters(paths))
    _job_started(request, started)


def graph(request, options: dict[str, list[str]]) -> None:
    revision = options.get("revision", [None])[0]
    scope = options.get("scope", [None])[0]
    with closing(request.server.read_index()) as connection:
        index = Index(connection)
        row = index.find(revision)
        current = index.graph(row, scope)
        previous_row = connection.execute("SELECT * FROM git_advisor_snapshots WHERE position = ?",
                                          (row["position"] - 1,)).fetchone()
        previous = index.graph(previous_row, scope) if previous_row is not None else Graph()
        delta = graph_delta(previous, current) if previous_row is not None else None
    request.json({"revision": row["sha"], "scope": scope, "delta": delta} | current.as_record())

def embedding_space(request, options: dict[str, list[str]]) -> None:
    model_module = learning_module()
    from git_advisor.research.embedding_space import describe

    scope = options.get("scope", ["."])[0].replace("\\", "/").strip().strip("/") or "."
    artifact = forecast_artifact(request, scope)
    error = None
    model = None
    if artifact.is_file():
        try:
            model = model_module.load(artifact)
        except ValueError as problem:
            error = str(problem)
    with closing(request.server.read_index()) as connection:
        result = describe(Index(connection), scope, model)
    if error:
        result["forecast_status"] = error
    request.json(result)

def project_space(request, options: dict[str, list[str]], route: str) -> None:
    learning_module()
    from git_advisor.research.project_space import build

    revision = options.get("revision", [None])[0]
    scope = options.get("scope", ["."])[0]
    depth = int(options.get("depth", ["3"])[0])
    count = options.get("k", [None])[0]
    with closing(request.server.read_index()) as connection:
        index = Index(connection)
        if route == "/api/group-motion":
            from git_advisor.research.group_motion import build as motion

            result = motion(index, revision, scope, depth, int(count) if count is not None else None, 120,
                            include_vectors=True)
        else:
            result = build(index, revision, scope, depth)
    if route == "/api/project-clusters":
        from git_advisor.research.project_clusters import cluster

        result = cluster(result, int(count) if count is not None else None)
    request.json(result)

def optimize_embedding(request, data) -> None:
    from git_advisor.research.planning import record

    value = record(data, {"packet_id"}, ("objective",))
    try:
        from git_advisor.research.embedding_optimizer import optimize
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        raise ValueError("Install the embeddings extra to simulate graph changes.") from error
    packet = request.server.planning_log.read(value["packet_id"])["packet"]
    with closing(request.server.read_index()) as connection:
        result = optimize(Index(connection), packet["request"], value.get("objective"))
        if result["base_graph_sha256"] != packet["repository"]["base_graph_sha256"]:
            raise ValueError("The indexed base graph changed. Compare the plans again.")
        request.json(result)

def reuse(request, data) -> None:
    plan = ReusePlan.from_record(data)
    with closing(request.server.read_index()) as connection:
        index = Index(connection)
        row = index.find(plan.revision)
        sha, graph = row["sha"], index.graph(row)
        settings = index.settings()
        source = settings.get("source_name", settings.get("git_dir"))
        catalog = reuse_catalog(index, sha, settings)
    request.json(shortlist(replace(plan, revision=sha), catalog, graph, source, sha, request.server.reuse_examples))

def prospective_forecast(request, data) -> None:
    if not isinstance(data, dict) or "request" not in data or data.keys() - {"request", "scope", "depth", "clusters"}:
        raise ValueError("Provide a forecast request with optional scope, depth, and clusters.")
    scope = forecast_scope(data)
    depth, count = data.get("depth", 3), data.get("clusters")
    if type(depth) is not int or depth < 1 or (count is not None and (type(count) is not int or count < 2)):
        raise ValueError("Use a positive module depth and at least two groups if a group count is supplied.")
    learning_module()
    from git_advisor.research.prospective import forecast, record_bytes

    with closing(request.server.read_index()) as connection:
        result = forecast(Index(connection), data["request"], scope, depth, count)
    request.reply(record_bytes(result), "application/json")

def forecast_artifact(request, scope: str) -> Path:
    scoped = model_path(request.server.database, scope)
    return scoped if scoped.is_file() else model_path(request.server.database)

def bubble_forecast(request, data) -> None:
    base_revision = revision(data)
    scope = forecast_scope(data)
    depth, count = data.get("depth", 3), data.get("clusters")
    if type(depth) is not int or (count is not None and type(count) is not int):
        raise ValueError("Enter whole numbers for module depth and groups.")
    action = Action(required_text(data.get("action"), "a change type").lower(),
                    required_text(data.get("intent"), "a planned change"))
    learning_module()
    from git_advisor.research.bubble_forecast import forecast, planned_file_paths

    paths = tuple(planned_file_paths(data.get("planned_paths", [])))
    with closing(request.server.read_index()) as connection:
        request.json(forecast(Index(connection), base_revision, scope, depth, count, action, paths=paths))

def forecast_space(request, data) -> None:
    base_revision = revision(data)
    scope = forecast_scope(data)
    if "proposal" in data:
        change = Proposal.parse(data["proposal"])
    else:
        change = Action(required_text(data.get("action"), "a change type").lower(),
                        required_text(data.get("intent"), "a change description"), provenance="proposed_plan")
    basis = data.get("basis", "motifs")
    if basis == "structure" and isinstance(change, Action):
        learning_module()
        from git_advisor.research.structure_forecast import build

        with closing(request.server.read_index()) as connection:
            request.json(build(Index(connection), base_revision, scope, change.label, change.intent))
        return
    if basis != "motifs":
        raise ValueError("Use exact structural history for a planned action or typed motifs for a placement comparison.")
    model_module = learning_module()
    from git_advisor.research.embedding_space import predict_space

    artifact = forecast_artifact(request, scope)
    if not artifact.is_file():
        raise ValueError("Train a predictor for the selected scope and base commit.")
    model = model_module.load(artifact)
    if model.metadata["scope"] != scope:
        raise ValueError("Train a predictor for the selected scope.")
    with closing(request.server.read_index()) as connection:
        request.json(predict_space(Index(connection), base_revision, model, change))

def placement(request, data) -> None:
    base_revision = revision(data)
    proposal = Proposal.parse(data.get("proposal"))
    with closing(request.server.read_index()) as connection:
        index = Index(connection)
        report = evaluate(index, base_revision, proposal)
        predictor = model_path(request.server.database)
        if predictor.is_file():
            try:
                model_module = learning_module()
                report["forecast"] = model_module.forecast(index, base_revision, proposal, model_module.load(predictor), report)
            except (OSError, ValueError) as error:
                report["forecast"] = {"status": "unavailable", "reason": str(error)}
        else:
            report["forecast"] = {"status": "not_trained"}
    request.json(report)

