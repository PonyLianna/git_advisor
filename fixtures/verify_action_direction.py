"""Capture and score a same-base contract and internal-refactor pair."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from fixtures.collateral_edges import Operation, assess
from fixtures.replay_collateral import declarations
from fixtures.replay_impact_paths import TOP_K, adjacency, context, forecast, path_evidence, python_graph
from fixtures.verify_cross_repository import endpoint, now
from git_advisor.git import Repository
from git_advisor.index import Index
from git_advisor.prospective import timestamp, write_record


BASE = "f8c6c147b12bb1c4d3253cc1b06f8b5ef81b10dd"
ANCHOR = "backend/app/crud.py"
SCOPE = ("backend/app", "backend/tests")
ACCEPTANCE = Path(__file__).with_name("fastapi_lookup_acceptance.py")
PLANS = (
    {
        "case_id": "contract",
        "intent": "Add a compatible find_user_by_email entry point delegating to the existing lookup. "
                  "Adopt the new entry point in callers outside the CRUD module. Preserve lookup and API behavior.",
        "preferred_side": "dependent",
        "declared_edges": [{"change": "add", "relation": "CALLS",
                            "source": endpoint(ANCHOR, "function", "find_user_by_email"),
                            "target": endpoint(ANCHOR, "function", "get_user_by_email")}],
    },
    {
        "case_id": "internal",
        "intent": "Extract construction of the email lookup query behind the existing lookup using an existing dependency. "
                  "Preserve the lookup signature, all callers, and the query results.",
        "preferred_side": "dependency",
        "declared_edges": [],
    },
)


def load_graph(database: Path, sha: str, *, require_complete: bool = True):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        index = Index(db)
        row = index.find(sha)
        graph = python_graph(index.graph(row))
        errors = sorted({item["path"] for item in graph.diagnostics if item["kind"] == "syntax_error"})
        if require_complete and errors:
            raise ValueError(f"Python syntax extraction failed in {database}: {', '.join(errors)}")
        return graph, sha256(row["graph"].encode()).hexdigest()


def runtime_python(run: Path) -> str:
    interpreter = run / "runtime-python.txt"
    return interpreter.read_text(encoding="utf-8").strip() if interpreter.exists() else sys.executable


def index_backend(run: Path, database: Path, revision: str, start: str | None, scope: tuple[str, ...]) -> None:
    script = ("import sys; from pathlib import Path; from git_advisor.git import Repository; "
              "from git_advisor.index import write_index; db, repo, ref, start, *paths = sys.argv[1:]; "
              "write_index(Path(db), Repository(Path(repo)), ref, start or None, 2 if start else 1, tuple(paths))")
    subprocess.run([runtime_python(run), "-B", "-c", script, str(database), str(run / "repo"),
                    revision, start or "", *scope], check=True, timeout=90)


def validate(run: Path, repo: Repository, name: str, sha: str) -> dict:
    root = run / "snapshots" / name
    files = repo.files(sha, ("backend/app",))
    blobs = repo.blobs(sorted({entry.oid for entry in files.values() if entry.kind == "file"}))
    for path, entry in files.items():
        if entry.kind == "file":
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blobs[entry.oid])
    backend = (root / "backend").resolve()
    (backend / "app" / "frontend").mkdir(exist_ok=True)
    runtime = str((run / ("runtime314" if (run / "runtime-python.txt").exists() else "runtime")).resolve())
    result = subprocess.run(
        [runtime_python(run), "-X", "utf8", "-B", str(ACCEPTANCE.resolve())],
        cwd=backend, env=os.environ | {"PYTHONPATH": os.pathsep.join((runtime, str(backend))), "PYTHONNOUSERSITE": "1"},
        capture_output=True, encoding="utf-8", errors="replace", timeout=90,
    )
    logs = run / f"{name}-acceptance.log"
    logs.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise ValueError(f"{name} failed the common acceptance suite. See {logs}.")
    evidence = json.loads(result.stdout)
    return evidence | {"case_id": name, "revision": sha, "validated_at": now(),
                       "suite_sha256": sha256(ACCEPTANCE.read_bytes()).hexdigest(), "log": str(logs)}


def action_rankings(graph, intent: str, anchor: str, preferred: str) -> dict:
    query = context(graph, intent, (anchor,))
    hops = adjacency(graph).get(anchor, ())
    degree = dict(zip(query.modules, query.relative[:, 1], strict=True))
    directions = {"dependent", "dependency"}
    if preferred not in directions:
        raise ValueError("Use a dependent or dependency direction.")

    def prioritize(module: str, side: str):
        direct = any(hop.target == module and hop.direction == side for hop in hops)
        tier = 0 if direct else 1 if side in query.roles.get(module, "").split("+") else 2
        return tier, query.distances.get(module, float("inf")), -degree[module], module

    ranks = {"distance": forecast(query, {})["rankings"]["distance"]}
    for name, side in (("action_direction", preferred), ("opposite_direction", (directions - {preferred}).pop())):
        ranks[name] = sorted(query.modules, key=lambda module: prioritize(module, side))[:TOP_K]
    return {"rankings": ranks,
            "path_evidence": {module: path_evidence(query, module) for ranked in ranks.values() for module in ranked},
            "direct_roles": {path: sorted({hop.direction for hop in hops if hop.target == path}) for path in query.modules}}


def capture(run: Path) -> dict:
    repo = Repository(run / "repo")
    repo.resolve(BASE)
    base_db = run / "base.sqlite"
    index_backend(run, base_db, BASE, None, SCOPE)
    before, digest = load_graph(base_db, BASE)
    base_acceptance = validate(run, repo, "base", BASE)
    if not base_acceptance["passed"]:
        raise ValueError("The common suite failed on the pinned base.")
    write_record(run / "base-validation.json", base_acceptance)
    if {hop.direction for hop in adjacency(before).get(ANCHOR, ())} != {"dependent", "dependency"}:
        raise ValueError("The base anchor needs both incoming and outgoing dependency paths.")
    cases = []
    for plan in PLANS:
        cases.append(plan | action_rankings(before, plan["intent"], ANCHOR, plan["preferred_side"]))
    receipt = write_record(run / "forecasts.json", {
        "schema": "paired-action-direction-v1", "captured_at": now(), "base_sha": BASE, "base_graph_sha256": digest,
        "scope": SCOPE, "anchor": ANCHOR, "validation_suite_sha256": base_acceptance["suite_sha256"],
        "parser_python": base_acceptance["python"], "cases": cases,
    })
    return write_record(run / "capture-receipt.json", receipt)


def boundary_changes(before, after, fulfilled: tuple[Operation, ...]) -> list[dict]:
    changed = []
    for sign, observed, alternate in (("add", after, before), ("remove", before, after)):
        for key in sorted(observed.edges.keys() - alternate.edges.keys()):
            source, relation, target = key
            edge = observed.edges[key]
            if relation == "CONTAINS":
                continue
            left, right = observed.nodes[source], observed.nodes[target]
            if (left.path == ANCHOR) == (right.path == ANCHOR) or Operation.fact(sign, observed, key) in fulfilled:
                continue
            side = "dependency" if left.path == ANCHOR else "dependent"
            changed.append({"change": sign, "relation": relation, "side": side,
                            "source": left.path, "source_symbol": left.name,
                            "target": right.path, "target_symbol": right.name,
                            "outside": right.path if side == "dependency" else left.path,
                            "evidence_path": edge.path, "line": edge.line})
    return changed


def score(run: Path) -> dict:
    raw = (run / "forecasts.json").read_bytes()
    saved = json.loads(raw)
    frozen = json.loads((run / "capture-receipt.json").read_bytes())
    forecast_hash = sha256(raw).hexdigest()
    if forecast_hash != frozen["sha256"] or saved["validation_suite_sha256"] != sha256(ACCEPTANCE.read_bytes()).hexdigest():
        raise ValueError("The forecast or common validation suite changed since registration.")
    repo = Repository(run / "repo")
    prior = run / "superseded-legacy-parser"
    legacy = {}
    ignored = []
    if prior.exists():
        legacy_bytes = (prior / "forecasts.json").read_bytes()
        legacy_receipt = json.loads((prior / "capture-receipt.json").read_bytes())
        legacy_record = json.loads(legacy_bytes)
        if (sha256(legacy_bytes).hexdigest() != legacy_receipt["sha256"]
                or legacy_record["base_sha"] != saved["base_sha"] or legacy_record["anchor"] != saved["anchor"]
                or legacy_record["scope"] != saved["scope"]):
            raise ValueError("The first capture is incompatible with the revised pair.")
        legacy = {case["case_id"]: case for case in legacy_record["cases"]}
        old_graph, old_digest = load_graph(prior / "base.sqlite", saved["base_sha"], require_complete=False)
        if old_digest != legacy_record["base_graph_sha256"]:
            raise ValueError("The original parser snapshot no longer matches its capture.")
        ignored = sorted({item["path"] for item in old_graph.diagnostics if item["kind"] == "syntax_error"})
    results = []
    for case in saved["cases"]:
        name = case["case_id"]
        sha = repo.resolve(f"refs/verification/{name}")
        commit = repo.commit(sha)
        if commit.parents != [saved["base_sha"]] or commit.timestamp <= timestamp(saved["captured_at"]).timestamp():
            raise ValueError(f"{name} must be implemented after capture as a direct child of the registered base.")
        validation = validate(run, repo, name, sha)
        if not validation["passed"] or validation["suite_sha256"] != saved["validation_suite_sha256"]:
            raise ValueError(f"{name} failed the registered acceptance checks.")
        database = run / f"{name}.sqlite"
        index_backend(run, database, sha, saved["base_sha"], tuple(saved["scope"]))
        before, digest = load_graph(database, saved["base_sha"])
        if digest != saved["base_graph_sha256"]:
            raise ValueError(f"{name} was indexed against a different base graph.")
        after, _ = load_graph(database, sha)
        measured = assess(before, after, frozenset((saved["anchor"],)),
                          declarations(case["declared_edges"]), noncontainment=True)
        boundary = boundary_changes(before, after, measured.fulfilled)
        counts = dict(Counter(change["side"] for change in boundary))
        affected = measured.residual_paths - {saved["anchor"]}
        ranks = case["rankings"]
        recall = {model: len(affected.intersection(ranking)) / len(affected) if affected else None
                  for model, ranking in ranks.items()}
        result = {
            "case_id": name, "revision": sha, "validation": validation, "expected_side": case["preferred_side"],
            "boundary_edge_counts": counts,
            "aligned_boundary_share": counts.get(case["preferred_side"], 0) / len(boundary) if boundary else None,
            "affected_modules": sorted(affected), "matched_declared_edges": len(measured.fulfilled),
            "recall_at_5": recall,
            "boundary_changes": boundary,
        }
        if name in legacy:
            result["original_parser_recall_at_5"] = {
                model: len(affected.intersection(ranking)) / len(affected) if affected else None
                for model, ranking in legacy[name]["rankings"].items()
            }
        results.append(result)
    return write_record(run / "report.json", {"schema": "paired-action-direction-report-v1",
                        "base_sha": saved["base_sha"], "anchor": saved["anchor"], "forecast_sha256": forecast_hash,
                        "parser_python": saved["parser_python"], "original_parser_skipped_files": ignored,
                        "cases": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("capture", "score"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    os.environ["GIT_NO_LAZY_FETCH"] = "1"
    print(json.dumps((capture if args.phase == "capture" else score)(args.run), indent=2))
