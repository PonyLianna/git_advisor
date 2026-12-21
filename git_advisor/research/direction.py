"""Action-conditioned history in a language-independent Git change space."""

from collections import Counter
from dataclasses import dataclass
import json
from math import sqrt
from pathlib import PurePosixPath
import re
from statistics import median

from git_advisor.core.graph import ENCODER_VERSION, embed
from git_advisor.core.index import Index
from git_advisor.research.placement import repo_path, required_text, under


VERSION = "git-change-direction-v1"
ACTION_TAGS = {"feat", "fix", "refactor", "docs", "test", "perf", "build", "ci", "style", "deps", "chore", "revert"}
VERBS = {"feat": "add|introduce|implement|support|enable", "fix": "fix|correct|repair|prevent",
         "refactor": "refactor|move|rename|split|simplify|reorganize", "test": "test", "docs": "document"}
HALF_LIFE = 50
MIN_SUPPORT = 3


@dataclass(frozen=True)
class Change:
    position: int
    sha: str
    subject: str
    action: str
    action_source: str
    vector: dict[tuple[str, ...] | int, float]


def action_tag(commit: dict) -> tuple[str, str]:
    tag = commit.get("action")
    if tag in ACTION_TAGS:
        return tag, "commit_tag"
    subject = commit["subject"].strip()
    if subject.casefold().startswith("revert "):
        return "revert", "subject_verb"
    subject = subject.rsplit(": ", 1)[-1].casefold()
    for action, verbs in VERBS.items():
        if re.match(rf"(?:{verbs})\b", subject):
            return action, "subject_verb"
    return "unlabeled", "unknown"


def role(path: PurePosixPath) -> str:
    parts = [part.casefold() for part in path.parts]
    stem = path.stem.casefold()
    if any(part in {"test", "tests", "__tests__", "selftests"} for part in parts[:-1]) or stem.startswith("test_") or stem.endswith("_test"):
        return "test"
    if any(part in {"docs", "documentation"} for part in parts[:-1]) or stem in {"readme", "changelog"} or path.suffix in {".md", ".rst", ".adoc"}:
        return "documentation"
    if parts[-1] in {"makefile", "kconfig", "cmakelists.txt", "dockerfile"} or path.suffix in {".toml", ".yaml", ".yml", ".ini", ".cmake"}:
        return "configuration"
    return "file"


def length(vector: dict) -> float:
    return sqrt(sum(value * value for value in vector.values()))


def normalized(vector: dict) -> dict:
    size = length(vector)
    return {key: value / size for key, value in vector.items() if value} if size else {}


def footprint(changes: list[dict], scope: str, paths: list[str]) -> dict[tuple[str, ...], float]:
    vector = Counter()

    def include(path: str) -> bool:
        return bool(path) and under(path, scope) and (not paths or any(under(path, prefix) for prefix in paths))

    def tally(channel: str, name: str, weight: int) -> None:
        path = PurePosixPath(name)
        relative = path.relative_to(scope) if name != scope else PurePosixPath(path.name)
        vector[channel, "count"] += weight
        vector[channel, "role", role(path)] += weight
        vector[channel, "suffix", path.suffix.casefold() or "extensionless"] += weight
        if len(relative.parts) >= 2:
            vector[channel, "subdirectory", relative.parts[0]] += weight

    for item in changes:
        status = item["status"][0]
        path = item["path"]
        previous = item.get("previous_path") or ""
        if include(path):
            if status in {"A", "C", "R", "D"}:
                tally("inventory", path, -1 if status == "D" else 1)
                if status == "R":
                    tally("move", path, 1)
            else:
                tally("edit", path, 1)
        if status == "R" and include(previous):
            tally("inventory", previous, -1)
            if not include(path):
                tally("move", previous, 1)
    return normalized(vector)


def history(index: Index, through: str | None, scope: str, architecture: bool = False, *, exact: bool = False) -> tuple[list[Change], dict[str, int], dict]:
    from git_advisor.research.structure_embedding import coordinates, displacement

    tip = index.find(through)
    settings = json.loads(index.connection.execute("SELECT settings FROM git_advisor_index WHERE id = 1").fetchone()[0])
    paths = settings.get("paths", [])
    if paths and not any(under(scope, path) or under(path, scope) for path in paths):
        raise ValueError(f"Scope {scope!r} is outside the indexed paths.")
    seen, subjects, reverted = {}, {}, {}
    changes = []
    previous = None
    previous_structure = None
    graph_column = ""
    if architecture or exact:
        graph_column = ", vector" if scope == "." and not exact else ", graph"
    for row in index.connection.execute(
        f"SELECT commit_record, changes{graph_column} FROM git_advisor_snapshots WHERE position <= ? ORDER BY position", (tip["position"],)
    ):
        commit = json.loads(row["commit_record"])
        sha, subject, position = commit["sha"], commit["subject"], commit["position"]
        undo = commit.get("reverts")
        if undo is None:
            match = re.fullmatch(r'Revert "(.+)"', subject, flags=re.IGNORECASE)
            undo = subjects.get(match[1]) if match else None
        if undo in seen:
            reverted.setdefault(undo, position)
        seen[sha] = position
        subjects[subject] = None if subject in subjects else sha
        if exact:
            state = coordinates(index.graph(row, scope))
            vector = normalized(displacement(previous_structure, state)) if previous_structure is not None else {}
            previous_structure = state
        elif architecture:
            state = json.loads(row["vector"]) if scope == "." else embed(index.graph(row, scope))
            vector = normalized({axis: after - before for axis, (before, after) in enumerate(zip(previous, state, strict=True))
                                 if before != after}) if previous is not None else {}
            previous = state
        else:
            vector = footprint(json.loads(row["changes"]), scope, paths) if position else {}
        if vector:
            tag, provenance = action_tag(commit)
            changes.append(Change(position, sha, subject, tag, provenance, vector))
    return changes, reverted, {"sha": tip["sha"], "position": tip["position"], "paths": paths}


def similarity(left: dict, right: dict) -> float | None:
    size = length(left) * length(right)
    return max(-1.0, min(1.0, sum(value * right.get(key, 0) for key, value in left.items()) / size)) if size else None


def estimate(vector: dict, previous: list[Change], position: int, action: str | None = None, *, evidence: bool = True) -> dict:
    samples = [row for row in previous if action is None or row.action == action]
    axis = Counter()
    for row in samples:
        weight = 2 ** (-(position - row.position) / HALF_LIFE)
        for key, value in row.vector.items():
            axis[key] += weight * value
    score = similarity(vector, axis) if len(samples) >= MIN_SUPPORT else None
    precedents = sorted(samples, key=lambda row: (similarity(vector, row.vector), row.position), reverse=True)[:3] if evidence and score is not None else []
    return {"score": score, "support": len(samples), "precedents": [
        {"sha": row.sha, "subject": row.subject, "action_source": row.action_source,
         "similarity": similarity(vector, row.vector)} for row in precedents]}


def parse_plan(payload: dict) -> tuple[str, list[dict]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("changes"), list):
        raise ValueError("Provide a JSON object with an action and a changes array.")
    action = required_text(payload.get("action"), "an action tag").casefold()

    def path(value) -> str:
        value = required_text(value, "a repo-relative file path").replace("\\", "/")
        parts = PurePosixPath(value)
        if parts.is_absolute() or re.match(r"^[A-Za-z]:", value) or not parts.parts or ".." in parts.parts:
            raise ValueError("Use repo-relative paths for planned files.")
        return str(parts)

    changes = []
    for item in payload["changes"]:
        if not isinstance(item, dict) or item.get("status") not in ("A", "M", "D", "R", "C", "T"):
            raise ValueError("Use A, M, D, R, C, or T as the planned Git status.")
        status = item["status"]
        previous = path(item.get("previous_path")) if status == "R" else None
        changes.append({"status": status, "path": path(item.get("path")), "previous_path": previous})
    return action, changes


def review(index: Index, revision: str | None, scope: str, payload: dict) -> dict:
    scope = repo_path(scope)
    action, changes = parse_plan(payload)
    past, _, base = history(index, revision, scope)
    vector = footprint(changes, scope, base["paths"])
    if not vector:
        raise ValueError("The plan has no file changes within the selected indexed scope.")
    return {"encoder": VERSION, "base": base["sha"], "scope": scope, "action": action,
            "half_life_commits": HALF_LIFE, "conditioned": estimate(vector, past, base["position"], action),
            "unconditioned": estimate(vector, past, base["position"])}


def review_graph_change(index: Index, revision: str | None, scope: str, *, exact: bool = False) -> dict:
    from git_advisor.research.structure_embedding import VERSION as STRUCTURE_VERSION

    scope = repo_path(scope)
    past, _, tip = history(index, revision, scope, architecture=True, exact=exact)
    observed = past[-1] if past and past[-1].sha == tip["sha"] else None
    report = {"encoder": STRUCTURE_VERSION if exact else ENCODER_VERSION, "revision": tip["sha"], "scope": scope}
    if observed is None:
        return report | {"status": "no_observable_delta"}
    return report | {"status": "observed_delta", "action": observed.action, "action_source": observed.action_source,
                     "conditioned": estimate(observed.vector, past[:-1], observed.position - 1, observed.action)
                     if observed.action != "unlabeled" else {"score": None, "support": 0},
                     "unconditioned": estimate(observed.vector, past[:-1], observed.position - 1)}


def backtest(index: Index, through: str | None, scope: str, architecture: bool = False) -> dict:
    scope = repo_path(scope)
    records, reverted, base = history(index, through, scope, architecture)
    training_end = base["position"] // 2
    calibration_end = base["position"] * 3 // 4
    calibration, trials = [], []
    past = []
    for row in records:
        if row.position > training_end:
            conditioned = estimate(row.vector, past, row.position - 1, row.action, evidence=False) if row.action != "unlabeled" else {"score": None, "support": 0}
            all_actions = estimate(row.vector, past, row.position - 1, evidence=False)
            result = {"sha": row.sha, "subject": row.subject, "action": row.action, "action_source": row.action_source,
                      "conditioned": conditioned["score"], "support": conditioned["support"], "unconditioned": all_actions["score"],
                      "reverted_at": reverted.get(row.sha)}
            (calibration if row.position <= calibration_end else trials).append(result)
        past.append(row)

    # Calibrate per action using only scores and revert evidence visible by the cutoff.
    thresholds = {}
    for tag in ACTION_TAGS:
        values = sorted(row["conditioned"] for row in calibration if row["action"] == tag and row["conditioned"] is not None
                        and (row["reverted_at"] is None or row["reverted_at"] > calibration_end))
        if len(values) >= 5:
            thresholds[tag] = values[(len(values) - 1) // 4]
    for trial in trials:
        threshold = thresholds.get(trial["action"])
        trial["review_flag"] = trial["conditioned"] < threshold if threshold is not None and trial["conditioned"] is not None else None
    paired = [trial for trial in trials if trial["conditioned"] is not None and trial["unconditioned"] is not None]
    return {"encoder": ENCODER_VERSION if architecture else VERSION, "scope": scope, "through": base["sha"],
            "indexed_transitions": base["position"],
            "scope_events": len(records), "calibration_events": len(calibration), "held_out_events": len(trials),
            "conditioned_coverage": len(paired), "observed_reverts": sum(row["reverted_at"] is not None for row in trials),
            "thresholds": thresholds, "paired_medians": {name: median(row[name] for row in paired) if paired else None
                                                        for name in ("conditioned", "unconditioned")}, "trials": trials}
