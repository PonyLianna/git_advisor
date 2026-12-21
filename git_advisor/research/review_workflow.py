"""Freeze a reviewed choice and record its validated implementation."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryFile
from time import monotonic

from git_advisor.core.git import Repository, decode
from git_advisor.research.graph_actions import observed_call_cycles, parse_operation, score
from git_advisor.research.jepa_data import index_identity
from git_advisor.research.llm_review import DEFAULT_IMPACT_BUDGET, REPORT_SCHEMA, RESPONSE_SCHEMA, json_bytes, make_context, verified_context, verify_response
from git_advisor.research.placement import required_text
from git_advisor.research.planning import PlanningLog, packet_bytes, record, text_list


DECISION_SCHEMA = "llm-reviewed-choice-v1"
OUTCOME_SCHEMA = "llm-reviewed-outcome-v1"


def utc(value: str) -> datetime:
    result = datetime.fromisoformat(required_text(value, "a timestamp"))
    if result.tzinfo is None:
        raise ValueError("Use timestamps that include a timezone.")
    return result.astimezone(timezone.utc)


def seal(value: dict) -> dict:
    return value | {"sha256": sha256(json_bytes(value)).hexdigest()}


def verify_seal(value: dict) -> None:
    if not isinstance(value, dict) or seal({key: item for key, item in value.items() if key != "sha256"}) != value:
        raise ValueError("The review artifact checksum does not match its contents.")


def checks_for(value: dict, acceptance: list[str]) -> dict:
    value = record(value, {"checks"}, ("forbid_new_call_cycles",))
    checks = value["checks"]
    forbid = value.get("forbid_new_call_cycles", False)
    if not isinstance(checks, list) or type(forbid) is not bool:
        raise ValueError("Provide a list of checks and a boolean cycle constraint.")
    for item in checks:
        item = record(item, {"name", "command"})
        required_text(item["name"], "a check name")
        command = item["command"]
        if (not isinstance(command, list) or not 1 <= len(command) <= 32
                or any(not isinstance(arg, str) or not arg or "\0" in arg for arg in command)):
            raise ValueError("Each check needs an executable and an array of command arguments.")
    if Counter(item["name"] for item in checks) != Counter(acceptance) or len(set(acceptance)) != len(acceptance):
        raise ValueError("Freeze one named check for each distinct task acceptance criterion.")
    return {"checks": checks, "forbid_new_call_cycles": forbid}


def verify_review(context: dict, value: dict) -> None:
    if not isinstance(value, dict) or value.get("schema") != REPORT_SCHEMA:
        raise ValueError("Supply a validated LLM review JSON file.")
    response = {key: value.get(key) for key in ("context_id", "packet_id", "base_sha", "model", "claims",
                                               "next_checks", "assumptions")}
    expected = verify_response(context, response | {"schema": RESPONSE_SCHEMA, "choice": value.get("recommendation")})
    utc(value.get("reviewed_at"))
    if any(value.get(key) != item for key, item in expected.items() if key != "reviewed_at"):
        raise ValueError("The review differs from its verified evidence citations.")


def freeze(log: PlanningLog, context: dict, review: dict, checks: dict, choice: dict) -> dict:
    context = verified_context(log, context)
    verify_review(context, review)
    saved = log.read(context["packet_id"])
    suite = checks_for(checks, saved["packet"]["request"]["task"]["acceptance_checks"])
    existing = saved["decision"]
    if utc(review["reviewed_at"]) > (utc(existing["recorded_at"]) if existing else datetime.now(timezone.utc)):
        raise ValueError("Validate the model review before freezing the human choice.")
    decision = log.decide(choice | {"packet_id": context["packet_id"]})
    return seal({"schema": DECISION_SCHEMA, "packet": saved["packet"], "context": context, "review": review,
                 "decision": decision, "suite": suite})


def verify_choice(value: dict) -> dict:
    verify_seal(value)
    record(value, {"schema", "packet", "context", "review", "decision", "suite", "sha256"})
    if value["schema"] != DECISION_SCHEMA:
        raise ValueError("Use a frozen reviewed choice.")
    packet = value["packet"]
    identifier = sha256(packet_bytes(packet)).hexdigest()
    context = value["context"]
    expected = make_context({"packet_id": identifier, "packet": packet}, context["profile"],
                            impact_budget=context.get("impact_budget", DEFAULT_IMPACT_BUDGET))
    if expected != context:
        raise ValueError("The saved context does not match its planning packet.")
    verify_review(context, value["review"])
    if checks_for(value["suite"], packet["request"]["task"]["acceptance_checks"]) != value["suite"]:
        raise ValueError("The saved check suite is incomplete.")
    decision = record(value["decision"], {"schema", "packet_id", "base_sha", "recorded_at", "choice", "rationale",
                                           "next_checks", "author"})
    if (decision["schema"] != "planning-decision-v1" or decision["packet_id"] != identifier
            or decision["base_sha"] != context["base_sha"]):
        raise ValueError("The human decision must match its planning packet and revision.")
    if decision["choice"] is not None and decision["choice"] not in [item["id"] for item in context["alternatives"]]:
        raise ValueError("The human decision must name an alternative or defer.")
    required_text(decision["rationale"], "a decision rationale")
    required_text(decision["author"], "a decision author")
    text_list(decision["next_checks"], "next checks")
    if utc(value["review"]["reviewed_at"]) > utc(decision["recorded_at"]):
        raise ValueError("The human decision predates the cited review.")
    return value


def pinned_base(index, value: dict):
    base = index.find(value["decision"]["base_sha"])
    repository = value["packet"]["repository"]
    if (sha256(base["graph"].encode()).hexdigest() != repository["base_graph_sha256"]
            or index_identity(index) != repository["index"]):
        raise ValueError("Extend the pinned index with the same history, extractor and path filters.")
    return base


def observe(index, value: dict, revision: str) -> dict:
    packet, decision = value["packet"], value["decision"]
    if decision["choice"] is None:
        raise ValueError("A deferred decision has no implementation to score.")
    base, after = pinned_base(index, value), index.find(revision)
    if after["sha"] != revision:
        raise ValueError("Supply the full indexed implementation commit SHA.")
    commit = json.loads(after["commit_record"])
    committed = datetime.fromtimestamp(commit["timestamp"], timezone.utc)
    if not commit["parents"] or commit["parents"][0] != base["sha"] or committed <= utc(decision["recorded_at"]):
        raise ValueError("Use a direct first-parent successor committed after the frozen choice.")

    request = packet["request"]
    scope = request["scope"]
    old_graph, new_graph = index.graph(base, scope), index.graph(after, scope)
    plan = next(plan for plan in packet["alternatives"] if plan["id"] == decision["choice"])
    declaration = plan.get("declared_structure", {})
    operations = tuple(parse_operation(fact["operation"]) for fact in declaration.get("facts", []))
    observed = score(old_graph, new_graph, operations)
    estimate = (plan.get("forecast") or {}).get("predictions", {}).get("hurdle", {})
    size = estimate.get("size_point_estimate")
    paths = sorted({change["path"] for change in json.loads(after["changes"])})
    planned = next(row["planned_paths"] for row in request["alternatives"] if row["id"] == decision["choice"])
    return {"revision": revision, "committed_at": committed.isoformat(), "scope": scope, "paths": paths,
            "outside_planned_paths": sorted(set(paths) - set(planned)), "graph": observed,
            "outcome_graph_sha256": sha256(after["graph"].encode()).hexdigest(),
            "new_call_cycles": observed_call_cycles(old_graph, new_graph),
            "historical_size_estimate": size, "size_absolute_error": abs(size - observed["total"]) if size is not None else None}


def clean_checkout(repo: Repository, revision: str) -> None:
    root = Path(decode(repo.run("rev-parse", "--show-toplevel")).strip()).resolve()
    if repo.path != root or repo.resolve("HEAD") != revision or repo.run("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Use a clean checkout root at the exact implementation commit.")


def run_check(item: dict, checkout: Path, timeout: int) -> dict:
    command = list(item["command"])
    if command[0] == "{python}":
        command[0] = sys.executable
    started = monotonic()
    status, error = None, None
    with TemporaryFile() as stdout, TemporaryFile() as stderr:
        try:
            status = subprocess.run(command, cwd=checkout, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                    timeout=timeout, check=False).returncode
        except subprocess.TimeoutExpired:
            error = "Check exceeded its timeout."
        except OSError as caught:
            error = str(caught)
        logs = {}
        for name, stream in (("stdout", stdout), ("stderr", stderr)):
            stream.seek(0)
            data = stream.read(8193)
            logs[name] = decode(data[:8192]) + ("\n[output truncated]" if len(data) > 8192 else "")
    return {"name": item["name"], "passed": status == 0, "return_code": status, "error": error,
            "elapsed_seconds": round(monotonic() - started, 3), **logs}


def accepted(value: dict, observation: dict, checks: list[dict]) -> bool:
    return all(row["passed"] for row in checks) and not (
        value["suite"]["forbid_new_call_cycles"] and observation["new_call_cycles"])


def outcome(index, choice: dict, revision: str, checkout: Path, timeout: int) -> dict:
    choice = verify_choice(choice)
    observation = observe(index, choice, revision)
    repo = Repository(checkout, allow_lazy_fetch=False)
    clean_checkout(repo, revision)
    checks = [run_check(item, repo.path, timeout) for item in choice["suite"]["checks"]]
    clean_checkout(repo, revision)
    return seal({"schema": OUTCOME_SCHEMA, "reviewed_choice": choice, "observation": observation,
                 "checks": checks, "accepted": accepted(choice, observation, checks)})


def replay(value: dict, index=None) -> dict:
    if isinstance(value, dict) and value.get("schema") == DECISION_SCHEMA:
        choice = verify_choice(value)
        if index is not None:
            pinned_base(index, choice)
        return choice
    verify_seal(value)
    record(value, {"schema", "reviewed_choice", "observation", "checks", "accepted", "sha256"})
    if value["schema"] != OUTCOME_SCHEMA:
        raise ValueError("Use a saved reviewed choice or outcome.")
    choice = verify_choice(value["reviewed_choice"])
    observation, checks = value["observation"], value["checks"]
    if (not checks or [row["name"] for row in checks] != [row["name"] for row in choice["suite"]["checks"]]
            or any(type(row["passed"]) is not bool or (row["return_code"] is not None and type(row["return_code"]) is not int)
                   or row["passed"] != (row["return_code"] == 0) for row in checks)
            or type(value["accepted"]) is not bool or accepted(choice, observation, checks) != value["accepted"]):
        raise ValueError("The outcome differs from the registered acceptance checks.")
    if index is not None and observe(index, choice, observation["revision"]) != observation:
        raise ValueError("The outcome differs from the indexed graph and commit.")
    return value
