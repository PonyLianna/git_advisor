"""Freeze candidate choices and compare their later outcomes on a common task."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from git_advisor.research.placement import required_text
from git_advisor.research.prospective import FORECAST_SCHEMA, REPORT_SCHEMA, timestamp


DECISION_SCHEMA = "paired-decision-v1"
COMPARISON_SCHEMA = "paired-comparison-v1"
MODELS = ("text_retrieval", "structural_ridge", "hurdle")


def checked_record(root: Path, reference: dict, schema: str) -> tuple[dict, str]:
    if not isinstance(reference, dict) or reference.keys() != {"file", "sha256"}:
        raise ValueError("Reference each record with file and sha256.")
    path = root / required_text(reference["file"], "a record filename")
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if digest != reference["sha256"]:
        raise ValueError(f"The checksum differs for {path}.")
    record = json.loads(data)
    if not isinstance(record, dict) or record.get("schema") != schema:
        raise ValueError(f"Expected {schema} in {path}.")
    return record, digest


def read_manifest(path: Path, fields: set[str], optional: set[str] | frozenset[str] = frozenset()) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or not fields <= value.keys() or value.keys() - fields - optional:
        raise ValueError("The manifest requires " + ", ".join(sorted(fields)) + ".")
    return value


def decide(manifest: Path) -> dict:
    value = read_manifest(manifest, {"task_id", "validation_suite_sha256", "forecasts"}, {"agent_choices"})
    task = required_text(value["task_id"], "a task ID")
    suite = required_text(value["validation_suite_sha256"], "the validation suite checksum")
    if not re.fullmatch(r"[0-9a-f]{64}", suite):
        raise ValueError("Use a SHA-256 checksum for the common validation suite.")
    if not isinstance(value["forecasts"], list) or len(value["forecasts"]) < 2:
        raise ValueError("Provide forecasts for at least two alternatives to the same task.")
    decided = datetime.now(timezone.utc)
    candidates = {}
    common = None
    for reference in value["forecasts"]:
        forecast, digest = checked_record(manifest.parent, reference, FORECAST_SCHEMA)
        request = forecast["request"]
        candidate = request["case_id"]
        if candidate in candidates or timestamp(forecast["captured_at"]) > decided:
            raise ValueError("Use unique candidate IDs and forecasts captured before the decision.")
        paths = request.get("planned_paths", [])
        provenance = {field: forecast[field] for field in ("index", "scope", "depth", "base_graph_sha256", "assignment")}
        provenance["base_sha"] = request["base_sha"]
        if common is not None and common != provenance:
            raise ValueError("Alternatives must share the same indexed base graph, scope, and group map.")
        common = provenance
        predictions = forecast["predictions"]
        estimates = {name: predictions[name]["size_point_estimate"] for name in MODELS if name in predictions}
        if any(type(estimate) not in {int, float} or not isfinite(estimate) or estimate < 0 for estimate in estimates.values()):
            raise ValueError("Candidate forecasts must contain finite, nonnegative size estimates.")
        candidates[candidate] = {"forecast_sha256": digest, "intent": request["intent"], "planned_paths": paths,
                                 "size_estimates": estimates, "captured_at": forecast["captured_at"]}

    def path_order(candidate: str) -> tuple[bool, int, str]:
        paths = candidates[candidate]["planned_paths"]
        return not paths, len(paths), candidate

    choices = {"paths_only": min(candidates, key=path_order)}
    for model in (model for model in MODELS if all(model in row["size_estimates"] for row in candidates.values())):
        choices[model] = min(candidates, key=lambda candidate: (candidates[candidate]["size_estimates"][model],
                                                              path_order(candidate)))
    external = value.get("agent_choices")
    if external is not None:
        if (not isinstance(external, dict) or external.keys() != {"agent_without_forecast", "agent_with_forecast"}
                or not all(isinstance(candidate, str) and candidate in candidates for candidate in external.values())):
            raise ValueError("Agent choices must name surveyed alternatives for both agent arms.")
        choices.update(external)
    return {"schema": DECISION_SCHEMA, "task_id": task, "decided_at": decided.isoformat(),
            "validation_suite_sha256": suite, "base": common, "candidates": candidates,
            "objective": "minimize_exact_graph_edits_among_validated_alternatives", "choices": choices}


def compare(manifest: Path) -> dict:
    value = read_manifest(manifest, {"decision", "outcomes"})
    decision, decision_hash = checked_record(manifest.parent, value["decision"], DECISION_SCHEMA)
    alternatives = decision["candidates"]
    if not isinstance(value["outcomes"], list) or len(value["outcomes"]) != len(alternatives):
        raise ValueError("Provide one scored and validated outcome for every preregistered alternative.")
    base = decision["base"]
    decided = timestamp(decision["decided_at"])
    scored = datetime.now(timezone.utc)
    outcomes, revisions = {}, set()
    for entry in value["outcomes"]:
        if not isinstance(entry, dict) or entry.keys() != {"report", "validation"}:
            raise ValueError("Each alternative needs a prospective score report and validation evidence.")
        report, report_hash = checked_record(manifest.parent, entry["report"], REPORT_SCHEMA)
        if report["index"] != base["index"] or len(report["cases"]) != 1:
            raise ValueError("Score each alternative on its own branch index with the registered base history.")
        case = report["cases"][0]
        candidate = case["case_id"]
        alternative = alternatives.get(candidate)
        if (alternative is None or candidate in outcomes or case["revision"] in revisions
                or case["forecast_sha256"] != alternative["forecast_sha256"]
                or case["captured_at"] != alternative["captured_at"]
                or case["base_sha"] != base["base_sha"] or case["scope"] != base["scope"]):
            raise ValueError("Outcomes must match the registered forecasts and use distinct successor commits.")
        committed = timestamp(case["outcome_committed_at"])
        validation = entry["validation"]
        fields = {"revision", "suite_sha256", "passed", "elapsed_seconds", "completed_at"}
        if (not isinstance(validation, dict) or validation.keys() != fields
                or validation["revision"] != case["revision"]
                or validation["suite_sha256"] != decision["validation_suite_sha256"]
                or type(validation["passed"]) is not bool):
            raise ValueError("Every outcome must record a pass or fail for the registered suite and revision.")
        elapsed = validation["elapsed_seconds"]
        if type(elapsed) not in {int, float} or not isfinite(elapsed) or elapsed < 0:
            raise ValueError("Validation elapsed time must be finite and nonnegative.")
        if not decided < committed <= timestamp(required_text(validation["completed_at"], "validation completion time")) <= scored:
            raise ValueError("Freeze choices before committing alternatives, then validate each committed outcome.")
        changed_facts = case["changed_facts"]
        if type(changed_facts) is not int or changed_facts < 0:
            raise ValueError("The outcome must contain a nonnegative count of changed graph facts.")
        revisions.add(case["revision"])
        outcomes[candidate] = {"report_sha256": report_hash, "revision": case["revision"],
                               "outcome_committed_at": case["outcome_committed_at"], "changed_facts": changed_facts,
                               "validation": validation}

    feasible = [outcome["changed_facts"] for outcome in outcomes.values() if outcome["validation"]["passed"]]
    optimum = min(feasible) if feasible else None
    decisions = {}
    for policy, selected in decision["choices"].items():
        outcome = outcomes[selected]
        passed = outcome["validation"]["passed"]
        decisions[policy] = {"candidate": selected, "passed": passed, "changed_facts": outcome["changed_facts"],
                             "validation_seconds": outcome["validation"]["elapsed_seconds"],
                             "regret_facts": outcome["changed_facts"] - optimum if passed else None}
    return {"schema": COMPARISON_SCHEMA, "task_id": decision["task_id"], "decision_sha256": decision_hash,
            "base_sha": base["base_sha"], "decided_at": decision["decided_at"], "objective": decision["objective"],
            "best_validated_size": optimum, "outcomes": outcomes, "policies": decisions}
