"""Forecast and verify the independently requested Click converter rename."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from fixtures.collateral_edges import Endpoint, Operation, assess
from fixtures.replay_collateral import declarations
from fixtures.verify_action_direction import action_rankings, index_backend, load_graph
from fixtures.verify_cross_repository import now
from git_advisor.git import Repository
from git_advisor.prospective import timestamp, write_record


BASE = "08b803cf32ceb2ae6a772c62d5da42757a897d44"
ANCHOR = "src/click/types.py"
SCOPE = ("src/click",)
ORIGINAL = Endpoint(ANCHOR, "function", "convert_type")
RENAMED = replace(ORIGINAL, name="_convert_type")
ISSUE = "https://github.com/pallets/click/issues/3847"
PROBE = Path(__file__).with_name("click_rename_acceptance.py")
TESTS = ("tests/test_options.py", "tests/test_utils/test_prompt.py", "tests/test_types/test_convert_type.py")


def test_digest() -> str:
    return sha256(PROBE.read_bytes() + "\n".join(TESTS).encode()).hexdigest()


def validate(run: Path, repo: Repository, revision: str, name: str) -> dict:
    snapshot = (run / "snapshots" / name).resolve()
    files = repo.files(revision, (*SCOPE, "tests", "pyproject.toml"))
    blobs = repo.blobs(sorted({entry.oid for entry in files.values() if entry.kind == "file"}))
    for path, entry in files.items():
        if entry.kind == "file":
            target = snapshot / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blobs[entry.oid])
    env = os.environ | {"PYTHONPATH": str(snapshot / "src"), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    probe = subprocess.run([sys.executable, "-X", "utf8", "-B", str(PROBE.resolve())], cwd=snapshot,
                           env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=70)
    tests = subprocess.run([sys.executable, "-X", "utf8", "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS],
                           cwd=snapshot, env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=90)
    log = run / f"{name}-validation.log"
    log.write_text(probe.stdout + probe.stderr + tests.stdout + tests.stderr, encoding="utf-8")
    if probe.returncode or tests.returncode:
        raise ValueError(f"Snapshot {name} failed the registered checks. See {log}.")
    return json.loads(probe.stdout) | {"revision": revision, "tested_at": now(), "log": str(log),
                                     "tests": TESTS, "pytest_summary": tests.stdout.strip().splitlines()[-1],
                                     "suite_sha256": test_digest()}


def rename_rules(graph) -> tuple[Operation, ...]:
    matches = [node.id for node in graph.nodes.values() if Endpoint.node(node) == ORIGINAL]
    if len(matches) != 1 or any(Endpoint.node(node) == RENAMED for node in graph.nodes.values()):
        raise ValueError("The registered base must have one original endpoint and no renamed endpoint.")
    known = set()
    for key in graph.edges:
        source, relation, target = key
        if relation == "CONTAINS" or matches[0] not in (source, target):
            continue
        operation = Operation.fact("remove", graph, key)
        known.add(operation)
        known.add(replace(operation, change="add",
                          source=RENAMED if source == matches[0] else operation.source,
                          target=RENAMED if target == matches[0] else operation.target))
    return tuple(sorted(known))


def capture(run: Path) -> dict:
    source_bytes = (run / "source.json").read_bytes()
    source = json.loads(source_bytes)
    if source["url"] != ISSUE or source["state"] != "open" or timestamp(source["updated_at"]) > timestamp(now()):
        raise ValueError("Use the archived record of the independently authored open issue.")
    repo = Repository(run / "repo")
    control = validate(run, repo, BASE, "base")
    if control["renamed"]:
        raise ValueError("The base already has the requested behavior.")
    index_backend(run, run / "base.sqlite", BASE, None, SCOPE)
    graph, digest = load_graph(run / "base.sqlite", BASE)
    intent = "Make the Click parameter type conversion helper private and preserve conversion behavior."
    ranks = action_rankings(graph, intent, ANCHOR, "dependent")
    known = rename_rules(graph)
    impact = Counter(endpoint.path for op in known for endpoint in (op.source, op.target) if endpoint.path != ANCHOR)
    ranks["rankings"]["rename_rule"] = sorted(impact, key=lambda path: (-impact[path], path))[:5]
    record = {"schema": "external-rename-forecast-v1", "captured_at": now(), "base_sha": BASE,
              "base_graph_sha256": digest, "anchor": ANCHOR, "scope": SCOPE, "source": ISSUE,
              "source_sha256": sha256(source_bytes).hexdigest(), "validation_suite_sha256": test_digest(),
              "baseline_validation": control, "intent": intent, "rename": [asdict(ORIGINAL), asdict(RENAMED)],
              "deduced_edges": [asdict(op) for op in known], **ranks}
    receipt = write_record(run / "forecasts.json", record)
    return write_record(run / "capture-receipt.json", receipt)


def score(run: Path) -> dict:
    data = (run / "forecasts.json").read_bytes()
    saved = json.loads(data)
    digest = sha256(data).hexdigest()
    receipt = json.loads((run / "capture-receipt.json").read_bytes())
    if (digest != receipt["sha256"] or saved["source_sha256"] != sha256((run / "source.json").read_bytes()).hexdigest()
            or saved["validation_suite_sha256"] != test_digest()):
        raise ValueError("The forecast, original source, or validation protocol changed after capture.")
    repo = Repository(run / "repo")
    revision = repo.resolve("refs/verification/candidate")
    commit = repo.commit(revision)
    if commit.parents != [BASE] or commit.timestamp <= timestamp(saved["captured_at"]).timestamp():
        raise ValueError("The candidate must be a direct child committed after the forecast was sealed.")
    observed = validate(run, repo, revision, "candidate")
    if not observed["renamed"]:
        raise ValueError("The candidate did not meet the reported rename requirement.")
    database = run / "candidate.sqlite"
    index_backend(run, database, revision, BASE, SCOPE)
    before, base_digest = load_graph(database, BASE)
    if base_digest != saved["base_graph_sha256"]:
        raise ValueError("The scored base does not match the sealed graph.")
    after, _ = load_graph(database, revision)
    paths = frozenset((ANCHOR,))
    raw = assess(before, after, paths, (), noncontainment=True)
    residual = assess(before, after, paths, declarations(saved["deduced_edges"]), noncontainment=True)
    raw_modules = raw.residual_paths - paths
    residual_modules = residual.residual_paths - paths
    return write_record(run / "report.json", {
        "schema": "external-rename-report-v1", "source": ISSUE, "base_sha": BASE,
        "forecast_sha256": digest, "revision": revision, "validation": observed,
        "raw_signed_edits": raw.label.global_edges, "raw_modules": sorted(raw_modules),
        "raw_recall_at_5": {name: len(raw_modules.intersection(rank)) / len(raw_modules) if raw_modules else None
                            for name, rank in saved["rankings"].items()},
        "matched_deduced_edits": len(residual.fulfilled), "unrealized_deduced_edits": len(residual.unmatched),
        "ambiguous_deduced_edits": len(residual.ambiguous), "residual_signed_edits": residual.label.global_edges,
        "residual_modules": sorted(residual_modules),
        "residual_recall_at_5": {name: len(residual_modules.intersection(rank)) / len(residual_modules)
                                 if residual_modules else None for name, rank in saved["rankings"].items()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("capture", "score"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    os.environ["GIT_NO_LAZY_FETCH"] = "1"
    print(json.dumps((capture if args.phase == "capture" else score)(args.run.resolve()), indent=2))
