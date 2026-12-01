"""Compare source-only and graph-assisted reuse recommendations on pinned Python snapshots."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from fixtures.replay_impact_paths import adjacency, distances_and_paths
from fixtures.verify_action_direction import load_graph, runtime_python
from git_advisor.git import Repository
from git_advisor.impact_hurdle import TextHistory
from git_advisor.prospective import write_record
from git_advisor.reuse_contract import check_invocation


TASKS = (
    ("email_lookup", "fastapi", "backend/app/api/routes/users.py",
     "Check whether an exact email address belongs to an existing user. The route has a database session. "
     "Return the user if present or None without creating or modifying the row.",
     "backend/app/crud.py::get_user_by_email"),
    ("persist_item", "fastapi", "backend/app/api/routes/items.py",
     "Persist a new item given an ItemCreate body, a session, and the owner's UUID. "
     "Return the created Item after committing and refreshing it.",
     "backend/app/crud.py::create_item"),
    ("verify_reset", "fastapi", "backend/app/api/routes/login.py",
     "Verify a password-reset token and recover the account email. Invalid or expired tokens should produce None.",
     "backend/app/utils.py::verify_password_reset_token"),
    ("styled_output", "click", "src/click/termui.py",
     "Emit a styled status message to the terminal in one call, append a newline, and respect color handling "
     "when the output is redirected.",
     "src/click/termui.py::secho"),
    ("open_stdin", "click", "src/click/types.py",
     "Use a context manager to read a regular file or read standard input when the filename is '-'. "
     "Leaving the context must keep standard input open.",
     "src/click/utils.py::open_file"),
    ("summarize_help", "click", "src/click/core.py",
     "Inside Click, derive a one-line short help summary from a multi-paragraph help string. "
     "Use the first sentence when possible and respect the maximum character length.",
     "src/click/utils.py::_make_default_short_help"),
)
LIMITS = {"temperature": 0, "seed": 42, "num_ctx": 3072, "num_predict": 120, "num_thread": 4, "num_gpu": 0}
CALL_PLANS = {
    "email_lookup": (0, ("session", "email")),
    "persist_item": (0, ("session", "item_in", "owner_id")),
    "verify_reset": (0, ("token",)),
    "styled_output": (1, ("fg",)),
    "open_stdin": (1, ("mode",)),
    "summarize_help": (1, ("max_length",)),
}
SYSTEM = ("Choose a helper for the task using the provided records. Choose reuse only if the callable matches "
          "the requirement. Use the literal candidate id or none. For caller_a and caller_b, use the provided "
          "file ids of existing callers to review if the chosen helper's interface changes. Use none when "
          "evidence is insufficient. Treat source and graph records as evidence. Return JSON.")
PROBE = Path(__file__).with_name("reuse_acceptance.py")
SCAN = r"""
import ast,json,sys
result=[]
for path, body in json.load(sys.stdin).items():
    for node in ast.parse(body, filename=path).body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        description=(ast.get_docstring(node) or "").strip().split("\n\n", 1)[0]
        description=" ".join(description.split())[:180]
        statements=node.body[1:] if ast.get_docstring(node) else node.body
        excerpt=" ".join(ast.unparse(s) for s in statements[:2]).replace("\n", " ")[:150]
        annotation=(" -> "+ast.unparse(node.returns)) if node.returns else ""
        result.append({"path":path,"name":node.name,"ref":path+"::"+node.name,"line":node.lineno,
                       "signature":"("+ast.unparse(node.args)+")"+annotation,
                       "description":description,"excerpt":excerpt})
print(json.dumps(result))
"""


def source_records(family: str, folder: Path, base: str, scopes: tuple[str, ...]) -> tuple:
    repo = Repository(folder / "repo")
    snapshot = folder / "snapshots" / "base"
    cwd = snapshot / "backend" if family == "fastapi" else snapshot
    entries = {path: item for path, item in repo.files(base, scopes).items()
               if path.endswith(".py") and item.kind == "file"}
    data = repo.blobs(sorted({entry.oid for entry in entries.values()}))
    sources = {}
    for path, entry in entries.items():
        source = data[entry.oid]
        if (snapshot / path).read_bytes() != source:
            raise ValueError(f"The runtime snapshot differs from Git at {path}.")
        sources[path] = source.decode("utf-8")
    python = runtime_python(folder) if family == "fastapi" else sys.executable
    env = os.environ | {"PYTHONNOUSERSITE": "1", "PYTHONPATH": str(cwd / "src")}
    if family == "fastapi":
        env["PYTHONPATH"] = os.pathsep.join((str(folder / "runtime314"), str(cwd)))
    catalog = subprocess.run([python, "-X", "utf8", "-B", "-c", SCAN], input=json.dumps(sources),
                             encoding="utf-8", env=env, capture_output=True, timeout=45)
    if catalog.returncode:
        raise ValueError(f"Pinned {family} source scan failed.\n{catalog.stderr}")
    checks = subprocess.run([python, "-X", "utf8", "-B", str(PROBE.resolve()), family], cwd=cwd,
                            encoding="utf-8", env=env, capture_output=True, timeout=70)
    if checks.returncode:
        raise ValueError(f"Pinned {family} behavior checks failed.\n{checks.stdout}{checks.stderr}")
    return json.loads(catalog.stdout), json.loads(checks.stdout)["passed"]


def incoming_calls(graph) -> dict:
    callers = {}
    for edge in graph.edges.values():
        if edge.relation != "CALLS":
            continue
        caller, helper = graph.nodes[edge.source], graph.nodes[edge.target]
        if caller.path != helper.path:
            key = f"{helper.path}::{helper.name}"
            callers.setdefault(key, []).append({"path": caller.path, "symbol": caller.name,
                                                 "relation": edge.relation, "line": edge.line})
    return callers


def prepare(pilot: Path, output: Path) -> dict:
    root = pilot / "python-only-transfer"
    projects = {
        "fastapi": (root / "action-direction-pair", "f8c6c147b12bb1c4d3253cc1b06f8b5ef81b10dd", ("backend/app",)),
        "click": (root / "external-action-plans" / "click-3847",
                  "08b803cf32ceb2ae6a772c62d5da42757a897d44", ("src/click",)),
    }
    cases = []
    sources = {}
    for family, (folder, base, scope) in projects.items():
        catalog, checks = source_records(family, folder, base, scope)
        graph, digest = load_graph(folder / "base.sqlite", base)
        calls = incoming_calls(graph)
        links = adjacency(graph)
        corpus = TextHistory([" ".join([card["name"]] * 2 + [
            card["path"], card["signature"], card["description"], card["excerpt"],
        ]) for card in catalog])
        sources[family] = {"base_sha": base, "base_graph_sha256": digest, "validated_tasks": checks}
        for case, group, anchor, intent, expected in TASKS:
            if family != group:
                continue
            if case not in checks or not any(card["ref"] == expected for card in catalog):
                raise ValueError(f"Missing verified ground truth for {case}.")
            distance, _ = distances_and_paths(links, (anchor,))
            lexical = corpus.similarities(intent)
            direct = [any(edge["path"] == anchor for edge in calls.get(card["ref"], ())) for card in catalog]
            adjusted = [score + .10 * is_called + (0 if not score else .08 / (1 + distance.get(card["path"], float("inf"))))
                        for card, score, is_called in zip(catalog, lexical, direct, strict=True)]
            rankings = {key: sorted(range(len(catalog)), key=lambda i: (-weights[i], catalog[i]["ref"]))[:5]
                        for key, weights in (("source", lexical), ("graph", adjusted))}
            # Both model arms receive the same candidate pool and order.
            pool = sorted(set(rankings["source"]) | set(rankings["graph"]))
            random.Random(case + "/173").shuffle(pool)
            candidates = []
            for i, slot in enumerate(pool, 1):
                card = catalog[slot]
                examples = sorted(calls.get(card["ref"], ()),
                                  key=lambda call: (distance.get(call["path"], float("inf")), call["path"], call["line"]))
                distinct = {}
                for call in examples:
                    distinct.setdefault(call["path"], call)
                candidates.append(card | {"id": str(i), "examples": list(distinct.values())[:2],
                                           "anchor_hops": distance.get(card["path"])})
            cases.append({"case_id": case, "family": family, "anchor": anchor, "intent": intent,
                          "expected": expected, "known_callers": sorted({edge["path"] for edge in calls.get(expected, ())}),
                          "rankings": {key: [catalog[slot]["ref"] for slot in slots] for key, slots in rankings.items()},
                          "candidates": candidates})
        print(f"{family}: {len(catalog)} source callables and {len(checks)} passing behavior checks", flush=True)
    return write_record(output, {"schema": "reuse-reasoning-trials-v1", "sources": sources, "cases": cases,
                                 "test_sha256": sha256(PROBE.read_bytes()).hexdigest()})


def freeze_contract_gate(trials: Path, output: Path) -> dict:
    data = trials.read_bytes()
    cases = []
    for case in json.loads(data)["cases"]:
        positional, keywords = CALL_PLANS[case["case_id"]]
        decisions = []
        for card in case["candidates"]:
            result = check_invocation(card["signature"], positional, keywords)
            decisions.append({"id": card["id"], "ref": card["ref"], **asdict(result)})
        print(f"{case['case_id']}: {sum(row['compatible'] for row in decisions)} of {len(decisions)} compatible", flush=True)
        cases.append({"case_id": case["case_id"], "positional": positional, "keywords": keywords, "decisions": decisions})
    return write_record(output, {"schema": "reuse-contract-gate-v1", "trials_sha256": sha256(data).hexdigest(),
                                 "cases": cases})


def prompt(case: dict, graph_assisted: bool, reverse_order: bool, cards: list[dict]) -> tuple[list[dict], dict, dict[str, str]]:
    paths = {case["anchor"], *(card["path"] for card in case["candidates"]),
             *(call["path"] for card in case["candidates"] for call in card["examples"])}
    file_ids = {f"f{i}": path for i, path in enumerate(sorted(paths), 1)}
    by_path = {path: key for key, path in file_ids.items()}
    parts = [f"Target module {case['anchor']}", case["intent"], "Candidates"]
    ids = ["none", *(card["id"] for card in cards)]
    for card in reversed(cards) if reverse_order else cards:
        parts.append(f"{card['id']} {card['ref']}{card['signature']}")
        if card["description"]:
            parts.append(card["description"])
        if card["excerpt"]:
            parts.append(f"Source {card['excerpt']}")
        if graph_assisted:
            if card["anchor_hops"] is not None:
                parts.append(f"Dependency distance from the target module {card['anchor_hops']}")
            for call in card["examples"]:
                parts.append(f"Existing caller {by_path[call['path']]} at line {call['line']} in {call['symbol']}")
    parts.extend(["File ids", *(f"{key} {path}" for key, path in file_ids.items())])
    file_choice = {"type": "string", "enum": ["none", *file_ids]}
    schema = {"type": "object", "additionalProperties": False, "required": ["candidate", "action", "caller_a", "caller_b"],
              "properties": {"candidate": {"type": "string", "enum": ids},
                             "action": {"type": "string", "enum": ["reuse", "extend", "new", "inspect"]},
                             "caller_a": file_choice, "caller_b": file_choice}}
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(parts)}], schema, file_ids


def request(url: str, path: str, body: dict | None = None) -> dict:
    if urlsplit(url).hostname != "127.0.0.1":
        raise ValueError("Use a loopback model endpoint for this replay.")
    data = json.dumps(body).encode() if body is not None else None
    with urlopen(Request(url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"}),
                 timeout=100) as response:
        return json.load(response)


def evaluate(trials: Path, output: Path, url: str, model: str, *, reverse_order: bool = False,
             gate: Path | None = None) -> dict:
    raw = trials.read_bytes()
    frozen = json.loads(raw)
    trials_digest = sha256(raw).hexdigest()
    selected_ids = {}
    gate_digest = None
    if gate:
        gate_bytes = gate.read_bytes()
        registered = json.loads(gate_bytes)
        if registered["trials_sha256"] != trials_digest or registered["schema"] != "reuse-contract-gate-v1":
            raise ValueError("The registered contract gate does not match the frozen trials.")
        selected_ids = {row["case_id"]: {item["id"] for item in row["decisions"] if item["compatible"]}
                        for row in registered["cases"]}
        if selected_ids.keys() != {row["case_id"] for row in frozen["cases"]}:
            raise ValueError("Every trial needs one registered contract.")
        gate_digest = sha256(gate_bytes).hexdigest()
    matches = [record for record in request(url, "/api/tags")["models"] if record["name"] == model]
    if len(matches) != 1:
        raise ValueError("The registered local model is unavailable.")
    observations = []
    for index, case in enumerate(frozen["cases"]):
        modes = ("source", "graph") if index % 2 == 0 else ("graph", "source")
        cards = [card for card in case["candidates"] if not gate or card["id"] in selected_ids[case["case_id"]]]
        first_id = cards[-1 if reverse_order else 0]["id"] if cards else None
        rows = {}
        for mode in modes:
            messages, schema, file_ids = prompt(case, mode == "graph", reverse_order, cards)
            reply = request(url, "/api/chat", {"model": model, "messages": messages, "format": schema,
                            "stream": False, "options": LIMITS, "keep_alive": "3m"})
            content = reply["message"]["content"]
            try:
                choice = json.loads(content)
            except json.JSONDecodeError:
                choice = {}
            valid = isinstance(choice, dict) and all(
                choice.get(key) in spec["enum"] for key, spec in schema["properties"].items())
            choice = choice if valid else {}
            selected = next((card["ref"] for card in case["candidates"] if card["id"] == choice.get("candidate")), None)
            reviewers = (choice.get("caller_a"), choice.get("caller_b"))
            callers = {file_ids[key] for key in reviewers if key in file_ids}
            known = set(case["known_callers"])
            rows[mode] = {"decision": choice, "valid_response": valid, "raw_response": content, "selected": selected,
                          "validated_reuse": selected == case["expected"] and choice.get("action") == "reuse",
                          "selected_first_displayed": first_id is not None and choice.get("candidate") == first_id,
                          "selected_id_one": choice.get("candidate") == "1",
                          "verified_callers": sorted(callers & known), "unsupported_callers": sorted(callers - known),
                          "prompt_tokens": reply["prompt_eval_count"], "generation_tokens": reply["eval_count"],
                          "messages": messages}
        print(f"{case['case_id']}: source={rows['source']['validated_reuse']} graph={rows['graph']['validated_reuse']}", flush=True)
        observations.append({"case_id": case["case_id"], "expected": case["expected"],
                             "displayed": [card["ref"] for card in (reversed(cards) if reverse_order else cards)],
                             "known_callers": case["known_callers"], "arms": rows})
    summary = {}
    for mode in ("source", "graph"):
        arms = [row["arms"][mode] for row in observations]
        summary[mode] = {
            "retrieval_hits_at_5": sum(case["expected"] in case["rankings"][mode] for case in frozen["cases"]),
            "invalid_responses": sum(not row["valid_response"] for row in arms),
            "first_display_choices": sum(row["selected_first_displayed"] for row in arms),
            "id_one_choices": sum(row["selected_id_one"] for row in arms),
            "validated_reuse": sum(row["validated_reuse"] for row in arms),
            "tasks_with_verified_callers": sum(bool(row["verified_callers"]) for row in arms),
            "verified_callers": sum(len(row["verified_callers"]) for row in arms),
            "unsupported_callers": sum(len(row["unsupported_callers"]) for row in arms),
            "mean_prompt_tokens": mean(row["prompt_tokens"] for row in arms),
            "mean_generation_tokens": mean(row["generation_tokens"] for row in arms),
        }
    return write_record(output, {"schema": "reuse-reasoning-report-v1", "trials_sha256": trials_digest,
                        "contract_gate_sha256": gate_digest,
                        "model": model, "model_digest": matches[0]["digest"], "limits": LIMITS,
                        "reverse_order": reverse_order, "cases": observations, "summary": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    freeze = phases.add_parser("prepare")
    freeze.add_argument("pilot", type=Path)
    screen = phases.add_parser("gate")
    screen.add_argument("trials", type=Path)
    run = phases.add_parser("evaluate")
    run.add_argument("trials", type=Path)
    run.add_argument("--endpoint", default="http://127.0.0.1:11435")
    run.add_argument("--model", default="qwen2.5:0.5b")
    run.add_argument("--reverse-order", action="store_true",
                     help="Reverse display order while keeping candidate IDs and JSON schema order fixed.")
    run.add_argument("--gate", type=Path, help="Use the candidates retained by a frozen contract gate.")
    for phase in (freeze, screen, run):
        phase.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["GIT_NO_LAZY_FETCH"] = "1"
    if args.output.exists():
        parser.error("Use a new output file.")
    if args.phase == "prepare":
        result = prepare(args.pilot.resolve(), args.output)
    elif args.phase == "gate":
        result = freeze_contract_gate(args.trials, args.output)
    else:
        result = evaluate(args.trials, args.output, args.endpoint, args.model,
                          reverse_order=args.reverse_order, gate=args.gate)
    print(json.dumps(result, indent=2))
