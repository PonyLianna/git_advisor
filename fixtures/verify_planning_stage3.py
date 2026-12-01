"""Implement and score the two FastAPI plans from the saved Stage 2 decision."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import monotonic, sleep, time

from git_advisor import paired, prospective
from git_advisor.git import Repository, decode
from git_advisor.graph import graph_delta
from git_advisor.index import Index, write_index
from git_advisor.planning import PlanningLog


BASE = "af086764b3615706f278f79273e86df682338108"
USERS = "backend/app/api/routes/users.py"
CRUD = "backend/app/crud.py"
SUITE = Path(__file__).with_name("fastapi_email_plan_acceptance.py").resolve()
CASES = {"crud-helper": {CRUD, USERS}, "route-helper": {USERS}}


def git(path: Path, *arguments: str) -> bytes:
    return Repository(path, allow_lazy_fetch=False).run(*arguments)


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def keep_record(path: Path, value: dict | list) -> dict:
    if path.exists():
        data = path.read_bytes()
        if data != prospective.record_bytes(value):
            raise ValueError(f"The existing record differs from this run at {path}.")
        return {"file": str(path.resolve()), "sha256": sha256(data).hexdigest()}
    return prospective.write_record(path, value)


def register(output: Path, packet_path: Path, index_path: Path) -> None:
    bundle = read(packet_path)
    official = PlanningLog(index_path.with_suffix(".planning.sqlite")).read(bundle["packet_id"])
    decision, packet = official["decision"], official["packet"]
    if bundle != official or not decision or decision["base_sha"] != BASE:
        raise ValueError("Use the saved Stage 2 evidence and pre-edit decision for this FastAPI pilot.")
    if {row["id"]: set(row["planned_paths"]) for row in packet["request"]["alternatives"]} != CASES:
        raise ValueError("The handoff must describe the registered CRUD and route alternatives.")
    if packet["forecast"]["status"] != "available" or decision["choice"] not in CASES:
        raise ValueError("Both alternatives need saved forecasts and a recorded choice.")

    common = packet["forecast"]["common"]
    if not prospective.timestamp(common["captured_at"]) < prospective.timestamp(decision["recorded_at"]):
        raise ValueError("The planning decision must follow the captured forecasts.")
    forecasts = []
    for row in packet["alternatives"]:
        filename = f"{row['id']}-forecast.json"
        reference = prospective.write_record(output / filename, common | row["forecast"])
        forecasts.append(reference | {"file": filename})
    manifest = {"task_id": packet["request"]["task"]["id"], "validation_suite_sha256": sha256(SUITE.read_bytes()).hexdigest(),
                "forecasts": forecasts}
    prospective.write_record(output / "registration.json", manifest)
    sealed = paired.decide(output / "registration.json")
    sealed["choices"]["codex_planning_packet"] = decision["choice"]
    prospective.write_record(output / "decisions.json", sealed | {"planning_packet_id": bundle["packet_id"],
                             "planning_decision": decision})
    print(f"Registered {len(forecasts)} unchanged forecasts and the {decision['choice']} decision.", flush=True)


def worktree(output: Path, repo: Path, name: str) -> Path:
    pool = output / "git"
    if not pool.exists():
        subprocess.run(["git", "clone", "--quiet", "--template=", "--local", "--no-hardlinks", "--no-checkout",
                        str(repo), str(pool)], check=True, timeout=90)
    checkout = output / name
    if not checkout.exists():
        git(pool, "worktree", "add", "--detach", "--quiet", str(checkout), BASE)
    return checkout


def validate(output: Path, runtime: Path, checkout: Path, case: str, commit: str, suite_hash: str) -> tuple[dict, dict]:
    if sha256(SUITE.read_bytes()).hexdigest() != suite_hash:
        raise ValueError("The acceptance script changed after registration.")
    if not (runtime / "fastapi").is_dir():
        raise ValueError("Install the hash-pinned acceptance runtime before validating.")
    if git(checkout, "status", "--porcelain"):
        raise ValueError(f"Validate a clean checkout for {case}.")
    backend = checkout / "backend"
    environment = {name: os.environ[name] for name in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP") if name in os.environ}
    environment["PYTHONPATH"] = os.pathsep.join((str(runtime), str(backend)))
    start = monotonic()
    result = subprocess.run([sys.executable, "-X", "utf8", "-B", "-S", str(SUITE)], cwd=backend, env=environment,
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    log = output / f"{case}-acceptance.log"
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    checks = json.loads(result.stdout) if result.returncode == 0 else {"passed": False, "returncode": result.returncode}
    record = {"revision": commit, "suite_sha256": suite_hash, "passed": checks["passed"],
              "elapsed_seconds": round(monotonic() - start, 3), "completed_at": datetime.now(timezone.utc).isoformat()}
    print(f"{case}: {'passed' if record['passed'] else 'failed'} ({record['elapsed_seconds']}s)", flush=True)
    return record, checks | {"log": log.name}


def replace_expected(source: str, before: str, after: str, count: int = 1) -> str:
    if source.count(before) != count:
        raise ValueError("The pinned source differs from the registered transformation.")
    return source.replace(before, after)


def implement(checkout: Path, case: str) -> None:
    if case == "crud-helper":
        function, target, lookup, session_type = "is_email_in_use", CRUD, "get_user_by_email", "Session"
        anchor = "\n\ndef authenticate("
        invoke = f"crud.{function}"
    else:
        function, target, lookup, session_type = "_is_email_in_use", USERS, "crud.get_user_by_email", "SessionDep"
        invoke = function
    helper = (f"\n\ndef {function}(\n    *, session: {session_type}, email: str, exclude_user_id: uuid.UUID | None = None\n"
              f") -> bool:\n    existing_user = {lookup}(session=session, email=email)\n"
              "    return existing_user is not None and (\n"
              "        exclude_user_id is None or existing_user.id != exclude_user_id\n    )")

    route_file = checkout / USERS
    routes = route_file.read_text(encoding="utf-8")
    routes = replace_expected(routes, "    user = crud.get_user_by_email(session=session, email=user_in.email)\n    if user:\n",
                              f"    if {invoke}(session=session, email=user_in.email):\n", count=2)
    for user_id in ("current_user.id", "user_id"):
        routes = replace_expected(routes,
                                  "        existing_user = crud.get_user_by_email(session=session, email=user_in.email)\n"
                                  f"        if existing_user and existing_user.id != {user_id}:\n",
                                  f"        if {invoke}(\n            session=session, email=user_in.email, exclude_user_id={user_id}\n        ):\n")
    if target == USERS:
        routes = replace_expected(routes, "router = APIRouter()", "router = APIRouter()\n" + helper)
    else:
        target_file = checkout / CRUD
        source = replace_expected(target_file.read_text(encoding="utf-8"), anchor, helper + anchor)
        target_file.write_text(source, encoding="utf-8", newline="\n")
    route_file.write_text(routes, encoding="utf-8", newline="\n")


def commit_plan(output: Path, checkout: Path, case: str, decided_at: str) -> str:
    repo = Repository(checkout, allow_lazy_fetch=False)
    head = repo.resolve("HEAD")
    if head == BASE:
        if repo.run("status", "--porcelain"):
            raise ValueError(f"Start {case} from a clean pinned checkout.")
        implement(checkout, case)
        repo.run("diff", "--check")
        changed = set(decode(repo.run("diff", "--name-only")).splitlines())
        if changed != CASES[case]:
            raise ValueError(f"The {case} implementation edited files outside its registration.")
        repo.run("add", "--", *sorted(changed))
        delay = int(prospective.timestamp(decided_at).timestamp()) + 1 - time()
        if delay > 0:
            sleep(delay + .05)
        hooks = output / "empty-hooks"
        hooks.mkdir(exist_ok=True)
        repo.run("-c", f"core.hooksPath={hooks.as_posix()}", "-c", "commit.gpgsign=false", "-c", "user.name=Stage 3 benchmark",
                 "-c", "user.email=forecast-fixture@example.invalid", "commit", "--quiet", "-m", f"refactor: share email availability ({case})")
        head = repo.resolve("HEAD")
    if repo.commit(head).parents != [BASE] or set(decode(repo.run("diff", "--name-only", BASE, head)).splitlines()) != CASES[case]:
        raise ValueError(f"The {case} checkout must be a direct successor matching its registered paths.")
    (output / f"{case}.patch").write_bytes(repo.run("diff", "--binary", BASE, head))
    return head


def branch_index(output: Path, source: Path, checkout: Path, head: str, case: str, sealed: dict) -> Path:
    branch = output / f"{case}.sqlite"
    if branch.exists():
        with closing(sqlite3.connect(branch.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            if Index(connection).find(None)["sha"] != head:
                raise ValueError(f"Unexpected revision in the saved index for {case}.")
        return branch
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as original:
        index = Index(original)
        base = index.find(BASE)
        if sha256(base["graph"].encode()).hexdigest() != sealed["base"]["base_graph_sha256"] or index.find(None)["sha"] != BASE:
            raise ValueError("The source graph index must match the base used for the forecast.")
        settings = index.settings()
        with closing(sqlite3.connect(branch)) as destination:
            original.backup(destination)
    result = write_index(branch, Repository(checkout, allow_lazy_fetch=False), head, sealed["base"]["index"]["first_revision"],
                         None, tuple(settings["paths"]), source_key=settings["source_key"], source_name=settings["source_name"])
    if result["indexed"] != 1:
        raise ValueError("The branch index should extend the frozen index by exactly one snapshot.")
    return branch


def measure_graph(index: Index, head: str, scope: str, plan: dict, predicted: list[str]) -> dict:
    before, after = (index.graph(index.find(revision), scope) for revision in (BASE, head))
    delta = graph_delta(before, after)
    cross_file, affected, by_type = [], set(), Counter()
    for sign, graph, verb in (("added", after, "add"), ("removed", before, "remove")):
        for node in delta[f"{sign}_nodes"]:
            affected.add(node["path"])
            by_type[f"{sign} {node['kind']} node"] += 1
        for edge in delta[f"{sign}_edges"]:
            source, target = (graph.nodes[edge[key]] for key in ("source", "target"))
            affected.update((source.path, target.path))
            by_type[f"{sign} {edge['relation']} edge"] += 1
            if source.path != target.path:
                cross_file.append({"change": verb, "relation": edge["relation"], "from": f"{source.path}::{source.name}",
                                   "to": f"{target.path}::{target.name}", "evidence_path": edge["path"], "line": edge["line"]})
    outside = affected - set(plan["planned_paths"])
    return {"graph_changes": dict(by_type), "cross_file_edges": cross_file, "affected_files": sorted(affected),
            "affected_outside_planned_paths": sorted(outside), "predicted_review": predicted,
            "review_hits": sorted(outside & set(predicted))}


def run(output: Path, packet_path: Path, index_path: Path, repo: Path, runtime: Path) -> None:
    sealed = read(output / "decisions.json")
    bundle = read(packet_path)
    if PlanningLog(index_path.with_suffix(".planning.sqlite")).read(sealed["planning_packet_id"]) != bundle:
        raise ValueError("The planning packet or saved decision no longer matches the registration.")
    suite_hash = sealed["validation_suite_sha256"]
    baseline = worktree(output, repo, "baseline")
    if git(baseline, "rev-parse", "HEAD").strip().decode() != BASE:
        raise ValueError("Validate the original base before modifying alternatives.")
    control, baseline_checks = validate(output, runtime, baseline, "baseline", BASE, suite_hash)
    if not control["passed"]:
        raise ValueError("The pinned baseline failed acceptance. See baseline-acceptance.log before editing alternatives.")
    packet = bundle["packet"]
    alternatives = {row["id"]: row for row in packet["alternatives"]}
    plans = {row["id"]: row for row in packet["request"]["alternatives"]}
    outcomes, details = [], {}
    for case in CASES:
        checkout = worktree(output, repo, case)
        head = commit_plan(output, checkout, case, sealed["decided_at"])
        validation, checks = validate(output, runtime, checkout, case, head, suite_hash)
        branch = branch_index(output, index_path, checkout, head, case, sealed)
        forecast = sealed["candidates"][case]
        manifest = output / f"{case}-outcome.json"
        keep_record(manifest, [{"forecast": f"{case}-forecast.json", "forecast_sha256": forecast["forecast_sha256"], "revision": head}])
        with closing(sqlite3.connect(branch.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            index = Index(connection)
            report = prospective.score(index, manifest)
            ranked = [row["path"] for row in alternatives[case]["impact"]["modules"]]
            measured = measure_graph(index, head, sealed["base"]["scope"], plans[case], ranked)
        filename = f"{case}-score.json"
        ref = keep_record(output / filename, report)
        outcomes.append({"report": ref | {"file": filename}, "validation": validation})
        details[case] = measured | {"acceptance": checks, "changed_files": sorted(CASES[case]), "revision": head,
                                    "patch": f"{case}.patch"}
    manifest = output / "outcomes.json"
    prospective.write_record(manifest, {"decision": {"file": "decisions.json",
                             "sha256": sha256((output / "decisions.json").read_bytes()).hexdigest()}, "outcomes": outcomes})
    report = paired.compare(manifest) | {"baseline_validation": control | baseline_checks,
                 "planning_packet_id": sealed["planning_packet_id"], "graph_details": details}
    prospective.write_record(output / "report.json", report)
    print(json.dumps({key: report["policies"][key] for key in ("codex_planning_packet", "paths_only")}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "run"))
    parser.add_argument("--output", type=Path, default=Path(".pilot/planning-stage-3"))
    parser.add_argument("--packet", type=Path, default=Path(".pilot/planning-stage-2/packet.json"))
    parser.add_argument("--index", type=Path, default=Path(".pilot/planning-stage-2/fastapi.sqlite"))
    parser.add_argument("--repo", type=Path, default=Path(".pilot/fastapi-template.git"))
    parser.add_argument("--runtime", type=Path)
    args = parser.parse_args()
    if args.phase == "register":
        register(args.output.resolve(), args.packet.resolve(), args.index.resolve())
    else:
        runtime = args.runtime or args.output / "runtime"
        run(args.output.resolve(), args.packet.resolve(), args.index.resolve(), args.repo.resolve(), runtime.resolve())
