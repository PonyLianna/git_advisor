"""Apply the unfiltered and contract-screened item reuse choices to the same base."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import sleep, time

from fixtures.collateral_edges import Endpoint, Operation, assess
from fixtures.verify_action_direction import BASE, SCOPE, index_backend, load_graph, runtime_python
from fixtures.verify_cross_repository import git, isolate, now, variant_commit
from git_advisor.git import Repository
from git_advisor.prospective import timestamp, write_record


ROUTE = "backend/app/api/routes/items.py"
ROUTE_FUNCTION = Endpoint(ROUTE, "function", "create_item")
CRUD = "backend/app/crud.py::create_item"
PROBE = Path(__file__).with_name("reuse_item_patch_acceptance.py")
LOOKUP_PROBE = Path(__file__).with_name("fastapi_lookup_acceptance.py")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def selected(report: dict) -> str:
    case, = [row for row in report["cases"] if row["case_id"] == "persist_item"]
    decision = case["arms"]["graph"]
    if not decision["valid_response"] or decision["decision"]["action"] != "reuse" or not decision["selected"]:
        raise ValueError("The item case needs a complete reuse decision.")
    return decision["selected"]


def choices(root: Path) -> tuple[dict, dict]:
    files = {
        "trials": root / "reuse-reasoning" / "trials.json",
        "unfiltered": root / "reuse-reasoning" / "report.json",
        "gate": root / "reuse-contract" / "gate.json",
        "screened": root / "reuse-contract" / "model-order.json",
        "screened_reversed": root / "reuse-contract" / "model-reversed.json",
    }
    hashes = {key: digest(path) for key, path in files.items()}
    reports = {key: json.loads(files[key].read_bytes()) for key in ("unfiltered", "screened", "screened_reversed")}
    original = reports["unfiltered"]
    for name, report in reports.items():
        if (report["trials_sha256"] != hashes["trials"] or report["model_digest"] != original["model_digest"]
                or report["limits"] != original["limits"]):
            raise ValueError("Use matched model and trial settings.")
        if name != "unfiltered" and report["contract_gate_sha256"] != hashes["gate"]:
            raise ValueError("The screened choices changed contract gates.")
    plain, screened = selected(original), selected(reports["screened"])
    if (plain != ROUTE + "::create_item" or screened != CRUD or selected(reports["screened_reversed"]) != screened
            or not reports["screened_reversed"]["reverse_order"] or reports["screened"]["reverse_order"]):
        raise ValueError("The observed choices differ from the registered paired item experiment.")
    return {"unfiltered": plain, "screened": screened}, hashes


def route_function(source: str) -> ast.FunctionDef:
    node, = [item for item in ast.parse(source).body if isinstance(item, ast.FunctionDef) and item.name == "create_item"]
    return node


def render_patch(source: str, ref: str) -> str:
    node = route_function(source)
    # Keep the route, its signature, and its docstring while replacing the persistence body.
    lines = source.splitlines(keepends=True)
    start = node.body[1].lineno - 1
    if ref == CRUD:
        call = "crud.create_item"
        marker = "from app.api.deps import"
        if source.count(marker) != 1:
            raise ValueError("The import insertion point changed.")
    elif ref == ROUTE + "::create_item":
        call = "create_item"
    else:
        raise ValueError("The chosen helper is outside this controlled patch.")
    lines[start:node.end_lineno] = [f"    return {call}(session=session, item_in=item_in, owner_id=current_user.id)\n"]
    updated = "".join(lines)
    if ref == CRUD:
        updated = updated.replace(marker, "from app import crud\n" + marker, 1)
    edited = route_function(updated)
    if ast.dump(edited.args) != ast.dump(node.args) or ast.get_docstring(edited) != ast.get_docstring(node):
        raise ValueError("The proposed patch changed the public handler contract.")
    return updated


def inline_persistence(source: str) -> list[str]:
    names = {"model_validate", "add", "commit", "refresh"}
    return sorted({node.func.attr for node in ast.walk(route_function(source)) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Attribute) and node.func.attr in names})


def validate(run: Path, pair: Path, repo: Repository, revision: str, name: str) -> dict:
    snapshot = run / "snapshots" / name
    files = {path: entry for path, entry in repo.files(revision, ("backend/app",)).items() if entry.kind == "file"}
    data = repo.blobs(sorted({entry.oid for entry in files.values()}))
    for path, entry in files.items():
        dest = snapshot / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data[entry.oid])
    backend = snapshot / "backend"
    (backend / "app" / "frontend").mkdir(exist_ok=True)
    env = os.environ | {"PYTHONNOUSERSITE": "1", "PYTHONPATH": os.pathsep.join((str(pair / "runtime314"), str(backend)))}
    probe = subprocess.run([runtime_python(pair), "-X", "utf8", "-B", str(PROBE.resolve())], cwd=backend,
                           env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=90)
    log = run / f"{name}-acceptance.log"
    log.write_text(probe.stdout + probe.stderr, encoding="utf-8")
    if probe.returncode:
        raise ValueError(f"Acceptance harness failed for {name}. See {log}.")
    return json.loads(probe.stdout) | {"log": str(log), "tested_at": now()}


def run_paired(pilot: Path, output: Path) -> dict:
    root = pilot / "python-only-transfer"
    pair = root / "action-direction-pair"
    selected_refs, evidence = choices(root)
    repo_path = output / "repo"
    isolate(repo_path, pair / "repo" / ".git", BASE)
    (output / "runtime-python.txt").write_bytes((pair / "runtime-python.txt").read_bytes())
    repo = Repository(repo_path)
    source = repo.run("show", BASE + ":" + ROUTE).decode()
    control = validate(output, pair, repo, BASE, "base")
    if not control["passed"]:
        raise ValueError("The pinned item endpoint did not pass its baseline check.")
    _, graph_hash = load_graph(pair / "base.sqlite", BASE)
    manifest = {"schema": "reuse-item-patch-plan-v1", "captured_at": now(), "base_sha": BASE,
                "anchor": ROUTE, "base_graph_sha256": graph_hash, "selection_artifact_hashes": evidence,
                "selected_helpers": selected_refs, "shared_call_inputs": ["session", "item_in", "owner_id"],
                "acceptance_hashes": {probe.name: digest(probe) for probe in (PROBE, LOOKUP_PROBE)}}
    receipt = write_record(output / "plan.json", manifest)
    minimum_delay = int(timestamp(manifest["captured_at"]).timestamp()) + 1 - time()
    sleep(max(0., minimum_delay + .02))
    outcomes = []
    for name, ref in selected_refs.items():
        updated = render_patch(source, ref)
        revision = variant_commit(repo_path, name, BASE, {ROUTE: updated})
        commit = repo.commit(revision)
        if commit.parents != [BASE] or commit.timestamp <= timestamp(manifest["captured_at"]).timestamp():
            raise ValueError("The candidate must be a direct post-capture child of the pinned base.")
        if any(digest(probe) != manifest["acceptance_hashes"][probe.name] for probe in (PROBE, LOOKUP_PROBE)):
            raise ValueError("The registered acceptance suite changed.")
        validation = validate(output, pair, repo, revision, name)
        patch = git("-C", str(repo_path), "diff", "--full-index", "--binary", BASE, revision)
        (output / f"{name}.patch").write_bytes(patch)
        database = output / f"{name}.sqlite"
        index_backend(output, database, revision, BASE, SCOPE)
        before, observed_hash = load_graph(database, BASE)
        if observed_hash != graph_hash:
            raise ValueError("The indexed base changed.")
        after, _ = load_graph(database, revision)
        path, symbol = ref.split("::")
        declared = Operation("add", ROUTE_FUNCTION, "CALLS", Endpoint(path, "function", symbol))
        raw = assess(before, after, frozenset((ROUTE,)), (), noncontainment=True)
        residual = assess(before, after, frozenset((ROUTE,)), (declared,), noncontainment=True)
        outcomes.append({"case_id": name, "helper": ref, "revision": revision, "validation": validation,
                         "patch_sha256": sha256(patch).hexdigest(), "changed_files": [ROUTE],
                         "inline_persistence_operations": inline_persistence(updated),
                         "raw_signed_edits": raw.label.global_edges, "signed_types": dict(raw.residual_types),
                         "declared_call_matched": declared in residual.fulfilled,
                         "residual_signed_edits": residual.label.global_edges,
                         "affected_modules": sorted(raw.residual_paths - {ROUTE})})
    return write_record(output / "report.json", {"schema": "reuse-item-patch-report-v1", "plan_sha256": receipt["sha256"],
                        "base_sha": BASE, "base_validation": control, "base_inline_persistence": inline_persistence(source),
                        "outcomes": outcomes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory.")
    os.environ["GIT_NO_LAZY_FETCH"] = "1"
    print(json.dumps(run_paired(args.pilot.resolve(), args.output.resolve()), indent=2))
