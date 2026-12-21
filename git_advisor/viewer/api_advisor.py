"""Advisor API handlers: advise, optimize-structure, select-tests, verify-refactor, gate, report, census, freshness, indexes."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

from git_advisor.core.census import census, load_config, write_config
from git_advisor.core.git import Repository
from git_advisor.core.index import Index
from git_advisor.core.index_cache import cache_dir
from git_advisor.core.source import file_uri_path
from git_advisor.advisor.advise import advise
from git_advisor.advisor.audit.topology import build_graph_report
from git_advisor.advisor.freshness import check_index_freshness
from git_advisor.advisor.gate import gate
from git_advisor.advisor.gate import _locate_repo
from git_advisor.advisor.test_selector import select_tests
from git_advisor.advisor.verifier import record_verification, verify_refactor
from git_advisor.research.jepa_data import learning_module
from git_advisor.research.placement import repo_path, required_text
from git_advisor.research.planning import record

from .api_research import forecast_scope


def _settings_for(connection) -> dict:
    try:
        return Index(connection).settings()
    except sqlite3.Error:
        return {}


def _indexes_payload(server) -> dict:
    current = server.database.resolve()
    candidates: dict[str, dict] = {}
    scan_dirs: list[Path] = []
    for directory in (current.parent, cache_dir()):
        if directory.is_dir() and directory not in scan_dirs:
            scan_dirs.append(directory)
    for directory in scan_dirs:
        try:
            paths = sorted(directory.glob("*.sqlite")) + sorted(directory.glob("*.sqlite3"))
        except OSError:
            continue
        for path in paths:
            try:
                resolved = path.resolve()
            except OSError:
                continue
            key = str(resolved)
            if key in candidates:
                continue
            record_row = {"database": key, "name": resolved.name, "source": None, "snapshots": 0,
                          "tip_sha": None, "is_current": resolved == current, "is_available": True}
            try:
                with closing(server.read_index_at(resolved)) as connection:
                    index = Index(connection)
                    settings = index.settings()
                    record_row["source"] = settings.get("source_name") or settings.get("source_key")
                    record_row["snapshots"] = connection.execute(
                        "SELECT COUNT(*) FROM git_advisor_snapshots").fetchone()[0]
                    tip = connection.execute(
                        "SELECT sha FROM git_advisor_snapshots ORDER BY position DESC LIMIT 1").fetchone()
                    record_row["tip_sha"] = tip[0][:12] if tip else None
            except (OSError, ValueError, sqlite3.Error):
                continue
            candidates[key] = record_row
    # Ensure current --db is always first even when it is empty or missing
    current_record = candidates.get(str(current), {
        "database": str(current), "name": current.name, "source": None, "snapshots": 0,
        "tip_sha": None, "is_current": True, "is_available": current.is_file(),
    })
    current_record["is_current"] = True
    others = [row for key, row in candidates.items() if key != str(current)]
    others.sort(key=lambda row: (-(row.get("snapshots") or 0), row["database"]))
    return {"schema": "viewer-indexes-v1", "current_database": str(current),
            "search_directories": [str(directory) for directory in scan_dirs],
            "indexes": [current_record, *others]}


def handle_get(request, path: str, options: dict, *, read_only: bool = False) -> None:
    server = request.server
    try:
        if path == "/api/freshness":
            if not server.database.is_file():
                request.json({"schema": "freshness-view-v1", "status": "detached", "database": str(server.database)})
                return
            with closing(server.read_index()) as connection:
                index = Index(connection)
                try:
                    row = index.find(options.get("revision", [None])[0])
                    tip_sha = row["sha"]
                    scope = options.get("scope", [".",])[0] or "."
                    settings = index.settings()
                    focus = [options.get("file", [None])[0]] if options.get("file", [None])[0] else []
                    report = check_index_freshness(index, focus)
                finally:
                    pass
            if isinstance(report, dict) and report.get("status") == "detached":
                # When the local repo is missing we still report index-level metadata for the badge.
                report = {"status": "detached", "commits_behind": 0}
            payload = {"schema": "freshness-view-v1", "database": str(server.database),
                       "revision": tip_sha, "scope": scope, "settings": {
                           "excludes": list(settings.get("excludes", [])),
                           "scip_covered_files": int(settings.get("scip_covered_files", 0) or 0),
                       }} | report
            request.json(payload)
            return

        if path == "/api/report":
            if not server.database.is_file():
                raise ValueError("No repository index is available.")
            with closing(server.read_index()) as connection:
                index = Index(connection)
                report = build_graph_report(index, revision=options.get("revision", [None])[0],
                                            scope=options.get("scope", [".",])[0] or ".",
                                            limit=int(options.get("limit", ["20"])[0] or 20))
            if options.get("format", [""])[0] == "markdown":
                request.reply(report["markdown"].encode("utf-8"), "text/markdown")
            else:
                request.json(report)
            return

        if path == "/api/census":
            if not server.database.is_file():
                raise ValueError("No repository index is available.")
            with closing(server.read_index()) as connection:
                settings = Index(connection).settings()
            source = settings.get("source_name") or settings.get("source_key")
            if not source:
                raise ValueError("The index has no source repository to scan for census.")
            local = file_uri_path(str(source))
            repo_path_value = Path(local if local is not None else str(source)).expanduser()
            if str(source).startswith("remote:") or not repo_path_value.exists():
                raise ValueError("Census requires a local clone of the indexed repository.")
            repo = Repository(repo_path_value, allow_lazy_fetch=False)
            result = census(repo, "HEAD", tuple(settings.get("paths", ())))
            config = load_config(repo.path)
            result = result | {"config": config, "config_path": str(repo.path / ".git-advisor.json"),
                               "config_exists": (repo.path / ".git-advisor.json").is_file(),
                               "applied_excludes": config.get("exclude", []),
                               "apply_allowed": not read_only}
            request.json(result)
            return

        if path == "/api/indexes":
            request.json(_indexes_payload(server))
            return

        raise ValueError("Unknown advisor API endpoint.")
    except (OSError, ValueError, sqlite3.Error) as error:
        request.json({"error": str(error)}, 400)


def handle_advise(request, data) -> None:
    learning_module()
    value = record(data, {"intent"}, ("revision", "scope", "top_k", "horizon", "anchors", "train_ranker",
                                      "llm_context", "include_snippets", "max_tokens"))
    anchors = value.get("anchors", [])
    if not isinstance(anchors, list) or any(not isinstance(item, str) for item in anchors):
        raise ValueError("Anchors must be a list of repository-relative paths.")
    top_k = value.get("top_k", 5)
    horizon = value.get("horizon", 10)
    train_ranker = value.get("train_ranker", True)
    llm_context = value.get("llm_context", False)
    include_snippets = value.get("include_snippets", False)
    max_tokens = value.get("max_tokens", 18000)
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError("top_k must be an integer between 1 and 20.")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer.")
    for key, flag in (("train_ranker", train_ranker), ("llm_context", llm_context),
                      ("include_snippets", include_snippets)):
        if type(flag) is not bool:
            raise ValueError(f"{key} must be a boolean.")
    if type(max_tokens) is not int or not 100 <= max_tokens <= 18000:
        raise ValueError("max_tokens must be an integer between 100 and 18000.")
    with closing(request.server.read_index()) as connection:
        result = advise(
            Index(connection), required_text(value["intent"], "a change description"),
            revision=value.get("revision"), scope=forecast_scope(value), top_k=top_k, horizon=horizon,
            anchors=tuple(anchors), train_ranker=train_ranker, include_llm_context=llm_context,
            include_snippets=include_snippets, max_tokens=max_tokens,
        )
    result["freshness"] = result.get("envelope", {}).get("freshness", {})
    request.json(result)


def handle_optimize_structure(request, data) -> None:
    learning_module()
    value = record(data, set(), ("revision", "scope", "horizon", "limit", "llm_context"))
    llm_context = value.get("llm_context", False)
    if type(llm_context) is not bool:
        raise ValueError("llm_context must be a boolean.")
    with closing(request.server.read_index()) as connection:
        result = optimize_structure(Index(connection), revision=value.get("revision"),
                                    scope=forecast_scope(value), horizon=value.get("horizon", 10),
                                    limit=value.get("limit", 10), include_llm_context=llm_context)
    request.json(result["llm_context"] if llm_context else result)


def optimize_structure(index, **kwargs):
    from git_advisor.advisor.audit import optimize_structure as _optimize
    return _optimize(index, **kwargs)


def handle_select_tests(request, data) -> None:
    value = record(data, set(), ("touched_files", "touched_symbols", "candidate_id", "intent", "revision",
                                  "scope", "limit"))
    touched_files = value.get("touched_files", [])
    touched_symbols = value.get("touched_symbols", [])
    if not isinstance(touched_files, list) or not all(isinstance(x, str) for x in touched_files):
        raise ValueError("touched_files must be a list of strings.")
    if not isinstance(touched_symbols, list) or not all(isinstance(x, str) for x in touched_symbols):
        raise ValueError("touched_symbols must be a list of strings.")
    limit = value.get("limit", 5)
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("limit must be an integer between 1 and 50.")
    with closing(request.server.read_index()) as connection:
        result = select_tests(
            Index(connection), touched_files=touched_files, touched_symbols=touched_symbols,
            intent=value.get("intent", ""), revision=value.get("revision"), scope=forecast_scope(value),
            candidate_id=value.get("candidate_id"), limit=limit,
        )
    request.json(result)


def handle_verify_refactor(request, data) -> None:
    value = record(data, set(), ("revision", "scope", "candidate_id", "edits", "intent", "test_cmd", "timeout",
                                  "record", "strict_api", "async"))
    test_cmd = value.get("test_cmd")
    if test_cmd is not None and (not isinstance(test_cmd, list) or not all(isinstance(x, str) and x for x in test_cmd)):
        raise ValueError("test_cmd must be a non-empty list of command arguments.")
    record_flag = value.get("record", False)
    if type(record_flag) is not bool:
        raise ValueError("record must be a boolean.")
    strict_api = value.get("strict_api", False)
    if type(strict_api) is not bool:
        raise ValueError("strict_api must be a boolean.")
    timeout = value.get("timeout", 120)
    if type(timeout) is not int or not 1 <= timeout <= 600:
        raise ValueError("timeout must be an integer between 1 and 600 seconds.")
    arguments = {"revision": value.get("revision"), "scope": forecast_scope(value),
                 "candidate_id": value.get("candidate_id"), "edits": value.get("edits"),
                 "intent": value.get("intent"), "test_cmd": test_cmd, "timeout": timeout,
                 "record_db": None, "strict_api": strict_api}
    # Synchronous path stays default for existing HTTP clients; async: true runs a background job.
    if data.get("async") is True:
        started = request.server.start_job("verify-refactor", request.server.verify_job, arguments | {"record": record_flag})
        if not started:
            request.json({"error": "A repository job is already running."}, 409)
            return
        request.json({"status": "running"}, 202)
        return
    with closing(request.server.read_index()) as connection:
        result = verify_refactor(Index(connection), **arguments)
    if record_flag:
        result["verification_id"] = record_verification(request.server.database, result)
    request.json(result)


def handle_gate(request, data) -> None:
    if not isinstance(data, dict):
        raise ValueError("Provide a JSON object for gate options.")
    allowed = {"staged", "files", "revision", "scope", "threshold", "blast_radius_threshold", "risk",
               "strict_api", "repo"}
    if set(data) - allowed:
        raise ValueError("Expected gate fields " + ", ".join(sorted(allowed)) + ".")
    staged = data.get("staged", False)
    strict_api = data.get("strict_api", False)
    if type(staged) is not bool or type(strict_api) is not bool:
        raise ValueError("staged and strict_api must be booleans.")
    files = data.get("files", [])
    if files is not None and (not isinstance(files, list) or not all(isinstance(x, str) for x in files)):
        raise ValueError("files must be a list of repository-relative paths.")
    threshold = data.get("threshold", data.get("blast_radius_threshold", 10))
    if type(threshold) is not int or threshold < 0:
        raise ValueError("threshold must be a nonnegative integer.")
    risk = data.get("risk")
    if risk not in {None, "low", "medium", "high"}:
        raise ValueError("risk must be one of low, medium, high.")
    repo_override = Path(data["repo"]) if data.get("repo") else None
    with closing(request.server.read_index()) as connection:
        index = Index(connection)
        try:
            result = gate(index, staged=staged, files=tuple(files or ()),
                          revision=data.get("revision"), scope=data.get("scope", ".") or ".",
                          blast_radius_threshold=threshold, risk=risk, strict_api=strict_api,
                          repo_path_override=repo_override)
        except ValueError as error:
            if "Unable to locate the local Git repository" not in str(error):
                raise
            # Fallback: locate via index settings and explicit worktree helper.
            settings = index.settings()
            source = settings.get("source_name") or settings.get("source_key") or ""
            local = file_uri_path(str(source)) or str(source)
            repo = Repository(Path(local).expanduser(), allow_lazy_fetch=False)
            result = gate(index, staged=staged, files=tuple(files or ()), revision=data.get("revision"),
                          scope=data.get("scope", ".") or ".", blast_radius_threshold=threshold, risk=risk,
                          strict_api=strict_api, repo_path_override=repo.path)
    request.json(result)


def handle_exclude(request, data) -> None:
    if not isinstance(data, dict):
        raise ValueError("Provide a JSON object with exclude patterns.")
    patterns = data.get("exclude", data.get("patterns"))
    if not isinstance(patterns, list) or not all(isinstance(item, str) and item.strip() for item in patterns):
        raise ValueError("exclude must be a list of non-empty pattern strings.")
    if set(data) - {"exclude", "patterns", "dry_run"}:
        raise ValueError("Expected exclude (list) and optional dry_run.")
    dry_run = bool(data.get("dry_run", False))
    with closing(request.server.read_index()) as connection:
        settings = Index(connection).settings()
    source = settings.get("source_name") or settings.get("source_key") or ""
    local = file_uri_path(str(source)) or str(source)
    repo_dir = Path(local).expanduser()
    if str(source).startswith("remote:") or not repo_dir.exists():
        raise ValueError("Applying .git-advisor.json requires a local clone of the indexed repository.")
    existing = load_config(repo_dir).get("exclude", [])
    merged = list(dict.fromkeys([*existing, *[item.strip() for item in patterns]]))
    preview = {"schema": "git-advisor-config-v1", "path": str(repo_dir / ".git-advisor.json"),
               "exclude": merged, "added": [item for item in merged if item not in existing]}
    if dry_run:
        request.json(preview | {"written": False})
        return
    if request.server.read_only:
        request.json({"error": "This viewer is read-only."}, 403)
        return
    write_config(repo_dir, merged)
    request.json(preview | {"written": True})


def handle_indexes(server) -> dict:
    return _indexes_payload(server)
