"""Measure graph residual forecasts on chronological, partially disclosed changes."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import log1p
from pathlib import Path
from statistics import mean, median_low

from fixtures.benchmark_reuse_retrieval import PROJECTS
from git_advisor.extract import Extractor
from git_advisor.git import Repository, TreeEntry, decode
from git_advisor.graph import Graph
from git_advisor.graph_actions import Endpoint, NodeOperation, Operation, delta_footprint, footprint, parse_operation, project, residual_history, score
from git_advisor.prospective import write_record
from git_advisor.structure_embedding import coordinates, displacement


SCHEMA = "residual-transfer-v1"
CUTOFF = datetime(2024, 1, 1, tzinfo=timezone.utc)
BUDGET = 3
TRAIN_LIMIT = 180
TEST_LIMIT = 160
NEIGHBORS = 7


def read(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def signed_counts(values: Counter) -> list[list]:
    return [[*key, count] for key, count in sorted(values.items())]


def counts(record: list[list]) -> Counter:
    return Counter({tuple(row[:-1]): row[-1] for row in record})


def history(repo: Repository, tip: str, scope: str) -> tuple[list, list]:
    latest, parents, dates = {}, {}, {}
    log = decode(repo.run("rev-list", "--topo-order", "--reverse", "--timestamp", "--parents", tip))
    for line in log.splitlines():
        raw_time, child, *ancestors = line.split()
        dates[child] = int(raw_time)
        parents[child] = ancestors
        latest[child] = max([dates[child], *(latest[ancestor] for ancestor in ancestors)])

    raw = repo.run("log", "--no-merges", "--full-history", "--no-renames", "--no-abbrev", "--raw",
                  "--format=%x1e%H", "-z", tip, "--", scope)
    eligible = []
    for record in raw.split(b"\x1e")[1:]:
        sha, _, diff = record.partition(b"\0")
        child = decode(sha)
        if len(parents[child]) != 1 or not diff:
            continue
        base = parents[child][0]
        if latest[base] > dates[child]:
            continue
        fields = iter(diff.removeprefix(b"\n").rstrip(b"\0").split(b"\0"))
        files = {}
        for header in fields:
            old_mode, new_mode, before, after, _ = header.split()
            path = decode(next(fields))
            if path.endswith(".py"):
                files[path] = (decode(before) if old_mode in {b":100644", b":100755"} else None,
                               decode(after) if new_mode in {b"100644", b"100755"} else None)
        if 1 <= len(files) <= BUDGET and all(old and new for old, new in files.values()):
            eligible.append((base, child, files))

    train, test, seen = [], [], set()
    for base, child, files in sorted(eligible, key=lambda row: (dates[row[1]], row[1])):
        fingerprint = tuple(sorted(files.items()))
        # Keep the earliest known instance when the same edits were cherry-picked later.
        if fingerprint not in seen:
            seen.add(fingerprint)
            cohort = train if latest[child] < CUTOFF.timestamp() else test
            cohort.append((base, child, files))
    return train[-TRAIN_LIMIT:], sorted(test, key=lambda item: sha256((SCHEMA + item[1]).encode()).digest())[:TEST_LIMIT]


def pair_graphs(repo: Repository, extractor: Extractor, scope: str, base: str, changes: dict) -> tuple[Graph, Graph]:
    old = {path: entry for path, entry in repo.files(base, (scope,)).items() if path.endswith(".py") and entry.kind == "file"}
    if any(path not in old or old[path].oid != before for path, (before, _) in changes.items()):
        raise ValueError("The archived file changes must start from the recorded first parent.")
    lineages = {path: f"file:{path}" for path in old}
    before = extractor.build(old, lineages)
    new = old | {path: TreeEntry(after, "file") for path, (_, after) in changes.items()}
    after = extractor.build(new, lineages)
    current = {entry.oid for entry in new.values()}
    extractor.blobs = {key: extractor.blobs[key] for key in current}
    extractor.python = {key: extractor.python[key] for key in current}
    return before, after


def disclosure(before: Graph, after: Graph, revision: str) -> NodeOperation | Operation | None:
    actions = [[], []]
    for key, sign in displacement(coordinates(before), coordinates(after)).items():
        verb, graph = ("add", after) if sign > 0 else ("remove", before)
        if key[0] == "node":
            node = graph.nodes[key[1]]
            if node.kind == "function" and node.name.isidentifier():
                actions[0].append(NodeOperation(verb, Endpoint.node(node)))
        elif key[2] == "CALLS" and key[1] in before.nodes and key[3] in before.nodes:
            actions[1].append(Operation.fact(verb, graph, key[1:]))
    eligible = actions[0] or actions[1]
    if not eligible:
        return None
    return min(eligible, key=lambda operation: sha256((revision + repr(operation)).encode()).digest())


def base_context(graph: Graph, operation: NodeOperation | Operation) -> list[float]:
    anchor = operation.node.path if isinstance(operation, NodeOperation) else operation.source.path
    nodes = {key for key, node in graph.nodes.items() if node.path == anchor}
    incoming, outgoing, callers = set(), set(), set()
    for source, relation, target in graph.edges:
        if relation == "CONTAINS":
            continue
        if source in nodes and target not in nodes:
            outgoing.add(graph.nodes[target].path)
        if target in nodes and source not in nodes:
            incoming.add(graph.nodes[source].path)
        if target in nodes and relation == "CALLS":
            callers.add(source)
    return [log1p(value) for value in (len(nodes), len(incoming), len(outgoing), len(callers))]


def observations(before: Graph, after: Graph, family: str, base: str, child: str, files: dict) -> tuple[dict | None, dict]:
    target = delta_footprint(displacement(coordinates(before), coordinates(after)))
    case_id = sha256(f"{SCHEMA}/{family}/{child}".encode()).hexdigest()[:16]
    observed = {"id": case_id, "family": family, "base": base, "child": child,
                "file_count": len(files), "extent": signed_counts(target), "total": sum(target.values())}
    action = disclosure(before, after, child)
    if action is None:
        return None, observed
    projection = project(before, (action,))
    if projection["rejected"]:
        return None, observed
    operations = tuple(parse_operation(row["operation"]) for row in projection["facts"])
    label = score(before, after, operations)
    if label["total"] != observed["total"]:
        raise ValueError("The signed declaration scorer and the exact delta disagree.")
    action_family = f"{action.change}_{'function' if isinstance(action, NodeOperation) else 'call'}"
    request = {"id": observed["id"], "family": family, "base": base, "primary_action": action_family,
               "declaration": asdict(action), "footprint": signed_counts(footprint(operations)),
               "context": base_context(before, action), "budget": BUDGET}
    return request, observed | {"matched": label["fulfilled"], "residual": label["residual"],
                                "projected": projection["declared_count"]}


def freeze(repos: Path, output: Path) -> None:
    training, requests, labels, windows = [], [], [], {}
    for family, (tip, scope, _, _) in PROJECTS.items():
        repo = Repository(repos / f"{family}.git", allow_lazy_fetch=False)
        extractor = Extractor(repo)
        train, test = history(repo, tip, scope)
        window = {"tip": tip, "scope": scope, "train_transitions": len(train),
                  "test_transitions": len(test), "train_disclosures": 0, "test_disclosures": 0}
        for split, transitions in (("train", train), ("test", test)):
            for base, child, files in transitions:
                before, after = pair_graphs(repo, extractor, scope, base, files)
                if any(diagnostic["kind"] == "syntax_error" and diagnostic["path"] in files
                       for graph in (before, after) for diagnostic in graph.diagnostics):
                    window[split + "_parser_exclusions"] = window.get(split + "_parser_exclusions", 0) + 1
                    continue
                request, actual = observations(before, after, family, base, child, files)
                if split == "train":
                    training.append({"observed": actual, "request": request})
                elif request is not None:
                    requests.append(request)
                    labels.append(actual)
                window[split + "_disclosures"] += int(request is not None)
                if len(before.diagnostics) or len(after.diagnostics):
                    window[split + "_parser_diagnostics"] = window.get(split + "_parser_diagnostics", 0) + 1
            print(f"{family} {split}: {len(transitions)} scoped transitions, {window[split+'_disclosures']} disclosed actions", flush=True)
        windows[family] = window
    if not training or not requests:
        raise ValueError("The chronological windows must yield training history and held-out cases.")
    train_ref = write_record(output / "training.json", {"schema": SCHEMA, "windows": windows, "rows": training})
    request_ref = write_record(output / "requests.json", {"schema": SCHEMA, "training_sha256": train_ref["sha256"],
                               "cutoff": CUTOFF.isoformat(), "windows": windows, "cases": requests})
    write_record(output / "labels.json", {"requests_sha256": request_ref["sha256"], "cases": labels})


def matching_projection(rows: list[dict], request: dict) -> list[dict]:
    return [row for row in rows if row["request"] is not None and row["request"]["primary_action"] == request["primary_action"]
            and row["request"]["footprint"] == request["footprint"]
            and row["observed"]["matched"] == row["observed"]["projected"]]


def vote(rows: list[dict], request: dict, *, by_context: bool) -> dict:
    if by_context:
        rows = sorted(rows, key=lambda row: (
            sum(abs(a - b) for a, b in zip(request["context"], row["request"]["context"], strict=True)),
            row["observed"]["id"]))[:NEIGHBORS]
    if len(rows) < 3:
        return {"support": len(rows), "median": None, "references": [row["observed"]["id"] for row in rows]}
    return {"support": len(rows), "median": median_low([row["observed"]["residual"] for row in rows]),
            "references": [row["observed"]["id"] for row in rows]}


def replay(output: Path) -> None:
    training, train_sha = read(output / "training.json")
    requests, request_sha = read(output / "requests.json")
    if train_sha != requests["training_sha256"]:
        raise ValueError("Use the training prefix sealed alongside these requests.")
    grouped, raw = defaultdict(list), defaultdict(list)
    for item in training["rows"]:
        observed = item["observed"]
        grouped[observed["family"]].append(item)
        raw[observed["family"]].append((observed["child"], counts(observed["extent"])))
    rows = []
    for request in requests["cases"]:
        family = request["family"]
        held_out = [item for repo, cases in grouped.items() if repo != family for item in cases]
        transferred = [(child, observed) for repo, cases in raw.items() if repo != family for child, observed in cases]
        footprint_needed = counts(request["footprint"])
        internal = residual_history(footprint_needed, raw[family])
        external = residual_history(footprint_needed, transferred)
        comparables = matching_projection(held_out, request)
        rows.append({"id": request["id"], "zero": {"median": 0},
                     "local_type": internal | {"median": internal.get("residual_median")},
                     "transfer_type": external | {"median": external.get("residual_median")},
                     "masked_median": vote(comparables, request, by_context=False),
                     "masked_nearest": vote(comparables, request, by_context=True)})
    write_record(output / "predictions.json", {"requests_sha256": request_sha, "training_sha256": train_sha, "rows": rows})


METHODS = ("zero", "local_type", "transfer_type", "masked_median", "masked_nearest")


def performance(rows: list[dict]) -> dict:
    result = {}
    for method in METHODS:
        comparisons = [(row[method]["median"], row["residual"]) for row in rows]
        answered = [(predicted, actual) for predicted, actual in comparisons if predicted is not None]
        changes = [abs(predicted - actual) - actual for predicted, actual in answered]
        result[method] = {"answered": len(answered), "mae_fallback_zero": mean(abs((p or 0) - y) for p, y in comparisons),
                          "on_answered": mean(abs(p - y) for p, y in answered) if answered else None,
                          "zero_on_answered": mean(y for _, y in answered) if answered else None,
                          "wins_vs_zero": sum(change < 0 for change in changes), "losses_vs_zero": sum(change > 0 for change in changes)}
    return result


def grade(output: Path) -> None:
    forecasts, forecast_sha = read(output / "predictions.json")
    requests, request_sha = read(output / "requests.json")
    labels, label_sha = read(output / "labels.json")
    if request_sha != forecasts["requests_sha256"] or request_sha != labels["requests_sha256"]:
        raise ValueError("Outcomes and predictions must share the frozen query manifest.")
    frozen = {row["id"]: row for row in requests["cases"]}
    answers = {row["id"]: row for row in labels["cases"]}
    predictions = {row["id"]: row for row in forecasts["rows"]}
    if not frozen or frozen.keys() != answers.keys() or frozen.keys() != predictions.keys():
        raise ValueError("Every held-out request needs an independently saved prediction and label.")
    rows = [frozen[key] | answers[key] | predictions[key] for key in frozen]
    fulfilled = [row for row in rows if row["matched"] == row["projected"]]
    if not fulfilled:
        raise ValueError("None of the previewed operations were realized exactly.")
    by_repo = {family: performance(group) for family in PROJECTS
               if (group := [row for row in fulfilled if row["family"] == family])}
    by_action = {action: {"cases": len(group), "methods": performance(group)}
                 for action in sorted({row["primary_action"] for row in fulfilled})
                 if (group := [row for row in fulfilled if row["primary_action"] == action])}
    summary = {"held_out": len(rows), "fulfilled": len(fulfilled), "actual_residual": sum(row["residual"] for row in fulfilled),
               "positive_residual_cases": sum(row["residual"] > 0 for row in fulfilled), "methods": performance(fulfilled),
               "by_repo": by_repo, "by_action": by_action}
    print(json.dumps({key: value for key, value in summary.items() if key not in {"by_repo", "by_action"}}, indent=2), flush=True)
    write_record(output / "report.json", {"schema": SCHEMA, "predictions_sha256": forecast_sha, "labels_sha256": label_sha,
                 "requests_sha256": request_sha, "windows": requests["windows"], "summary": summary, "cases": rows})


def archived_transfer(output: Path, archive: Path) -> None:
    from fixtures.benchmark_declared_forecasts import CLICK, PACKET, QEP
    from git_advisor.prospective import timestamp

    training, train_sha = read(output / "training.json")
    requests, _ = read(output / "requests.json")
    old_forecasts, old_sha = read(archive / "predictions.json")
    if requests["training_sha256"] != train_sha or timestamp(requests["cutoff"]) != CUTOFF:
        raise ValueError("The training prefix must match the sealed benchmark cutoff and manifest.")
    plans = {
        "archived_pythonqepest": {row["case_id"]: row["planned_paths"] for row in read(QEP / "plans.json")[0]["cases"]},
        "archived_click": {"rename": [read(CLICK / "forecasts.json")[0]["anchor"]]},
        "reconstructed_fastapi": {row["id"]: row["planned_paths"] for row in read(PACKET)[0]["packet"]["request"]["alternatives"]},
    }
    rows = []
    for item in old_forecasts["cases"]:
        if timestamp(item["original_capture"]) <= CUTOFF:
            raise ValueError("The training data must predate all archived plan captures.")
        key, cohort = item["case_id"], item["cohort"]
        budget = len(plans[cohort][key])
        needed = footprint(tuple(parse_operation(row["operation"]) for row in item["projection"]["facts"]))
        prior = [(row["observed"]["child"], counts(row["observed"]["extent"])) for row in training["rows"]
                 if row["observed"]["file_count"] <= budget]
        # The three donor repositories differ from all three archive families.
        forecast = residual_history(needed, prior) if needed else {"status": "no_declarations", "support": 0}
        rows.append({"id": f"{cohort}/{key}", "cohort": cohort, "budget": budget,
                     "zero": {"median": 0}, "transferred": forecast | {"median": forecast.get("residual_median")}})
    frozen = write_record(output / "archive-transfer-predictions.json", {"training_sha256": train_sha,
                          "archived_predictions_sha256": old_sha, "cases": rows})

    outcomes, outcome_sha = read(archive / "report.json")
    if outcomes["predictions_sha256"] != old_sha:
        raise ValueError("The archive labels must match the original declaration forecasts.")
    labels = {f"{row['cohort']}/{row['case_id']}": row for row in outcomes["cases"]}
    for row in rows:
        label = labels[row["id"]]
        if label["fulfilled"] != label["declared_only"]:
            raise ValueError("Archived residuals require each projected fact to be fulfilled.")
        row["residual"] = label["residual"]
    summary = {}
    for cohort in plans:
        cases = [row for row in rows if row["cohort"] == cohort]
        answered = [row for row in cases if row["transferred"]["median"] is not None]
        summary[cohort] = {"cases": len(cases), "answered": len(answered), "zero_mae": mean(row["residual"] for row in cases),
                           "transfer_mae_fallback": mean(abs((row["transferred"]["median"] or 0) - row["residual"]) for row in cases)}
    print(json.dumps(summary, indent=2), flush=True)
    write_record(output / "archive-transfer-report.json", {"predictions_sha256": frozen["sha256"], "archive_report_sha256": outcome_sha,
                 "summary": summary, "cases": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "replay", "grade", "archive"))
    parser.add_argument("--repos", type=Path, default=Path(".pilot/python-only-transfer/repos"))
    parser.add_argument("--archive", type=Path, default=Path(".pilot/planning-stage-4/scope-control"))
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.phase == "freeze":
        freeze(options.repos, options.output)
    elif options.phase == "archive":
        archived_transfer(options.output, options.archive)
    else:
        {"replay": replay, "grade": grade}[options.phase](options.output)
