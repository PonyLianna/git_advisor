"""Time paired local LLM decisions and validate their chosen patches on fresh controlled tasks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

from fixtures.benchmark_code_generation import digest, seal, sealed
from fixtures.benchmark_llm_latency import stream_answer
from fixtures.benchmark_llm_pairs import api, chat_request, model_identity, now
from fixtures.release_demo import commit_fixture, git
from fixtures.verify_llm_graph_evidence import GPU_OPTIONS
from fixtures.verify_prospective_residual import graph_at, graph_hash
from git_advisor.git import Repository, decode
from git_advisor.graph_actions import observed_call_cycles
from git_advisor.llm_review import read, save


ARMS = ("source", "graph")
FAMILIES = ("call_cycle", "canonical_reuse", "behavior_only")
OPTIONS = GPU_OPTIONS | {"num_predict": 192}
RUBRIC = (
    "Choose between the two specified Python changes to the pinned source. "
    "All acceptance checks are required. Infer what each alternative would do from the available evidence. "
    "Choose A or B, or null if the evidence is insufficient. Give a concise explanation. "
    "You are reviewing a plan. Do not claim to have run the tests."
)
RESPONSE = {"type": "object", "properties": {"choice": {"enum": ["A", "B", None]}, "reason": {"type": "string"}},
            "required": ["choice", "reason"], "additionalProperties": False}


def fresh_case(family: str, variant: int) -> dict:
    scope = f"case_{family}_{variant}"
    anchor = f"{scope}/normalize.py"
    undecorated = "def prepare(value):\n    return int(value)\n"
    canonical = f"def finish(value):\n    return {f'{variant}:'!r} + str(value)\n"
    files = {"__init__": "", "normalize": undecorated, "canonical": canonical}
    modules = ("layout", "display")
    first = variant % 2
    paths = []
    for i, module in enumerate(modules):
        chain = f"bridge_{i}"
        paths.append((module, chain))
        files[module] = f"from .{chain} import apply\n\ndef render(value):\n    return apply(value)\n"
    for i, (_, chain) in enumerate(paths):
        if family == "call_cycle" and i == first:
            files[chain] = ("from . import normalize\nfrom .canonical import finish\n\n"
                            "def apply(value):\n    return finish(normalize.prepare(value))\n")
        elif family == "canonical_reuse" and i == first:
            files[chain] = canonical.replace("def finish(", "def apply(")
        else:
            value = "abs(value)" if family == "behavior_only" and i == first else "value"
            files[chain] = f"from .canonical import finish\n\ndef apply(value):\n    return finish({value})\n"
    checks = ["Preserve the default integer conversion and add a keyword-only detailed=False option.",
              f"In detailed mode return the formatted value prefixed by {str(variant) + ':'!r}, including negative values.",
              "Do not introduce a cycle in indexed function calls."]
    if family == "canonical_reuse":
        checks.append("Detailed mode must call canonical.finish through the selected rendering path.")
    alternatives = {letter: {"module": module, "description": f"In detailed mode call {module}.render with the converted value."}
                    for letter, module in zip("AB", modules, strict=True)}
    # Both arms see the full source except for the transitive bridge files in the two structural families.
    # The behavior-only control includes those bodies because the typed edges are the same for both plans.
    visible = ["normalize", *modules, "canonical"]
    if family == "behavior_only":
        visible.extend(chain for _, chain in paths)
    return {"family": family, "scope": scope, "anchor": anchor, "variant": variant,
            "files": {f"{scope}/{module}.py": code for module, code in files.items()},
            "task": "Add detailed rendering to normalize.prepare.", "checks": checks,
            "visible": [f"{scope}/{module}.py" for module in visible], "alternatives": alternatives}


def freeze(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    cases = [fresh_case(family, variant) for variant in range(1, 5) for family in FAMILIES]
    base = commit_fixture(output / "repository", {path: code for case in cases for path, code in case["files"].items()})
    repo = Repository(output / "repository", allow_lazy_fetch=False)
    for case in cases:
        case["base_graph_sha256"] = graph_hash(graph_at(repo, base, case["scope"]))
    seal(output, "registration", {"model": model_identity(), "proc": OPTIONS, "response_schema": RESPONSE,
                                  "rubric": RUBRIC, "base": base, "frozen_at": now(), "cases": cases,
                                  "suite_sha256": sha256(Path(__file__).read_bytes()).hexdigest()})


def packet(repo, base: str, case: dict, arm: str) -> dict:
    visible = {path: decode(repo.run("show", f"{base}:{path}")) for path in case["visible"]}
    result = {"task": case["task"], "acceptance_checks": case["checks"],
              "alternatives": case["alternatives"], "source": visible}
    if arm == "graph":
        graph = graph_at(repo, base, case["scope"])
        if graph_hash(graph) != case["base_graph_sha256"]:
            raise ValueError("The pinned base graph changed.")
        result["base_calls"] = sorted(f"{a.path}::{a.name} CALLS {b.path}::{b.name}" for edge in graph.edges.values()
                                      if edge.relation == "CALLS" for a, b in ((graph.nodes[edge.source], graph.nodes[edge.target]),))
    return result


def run(output: Path) -> None:
    spec, checksum = sealed(output, "registration")
    if spec["model"] != model_identity():
        raise ValueError("Use the registered local checkpoint and runtime.")
    repo = Repository(output / "repository", allow_lazy_fetch=False)
    # Warm the one shared model before either measurement arm starts.
    warm = api("chat", {"model": spec["model"]["name"], "stream": False, "think": False, "keep_alive": "5m",
                        "options": spec["proc"] | {"num_predict": 8},
                        "messages": [{"role": "user", "content": "Reply ready."}]})
    if not warm.get("done"):
        raise ValueError("The model warmup did not complete.")
    for i, case in enumerate(spec["cases"]):
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            path = output / "responses" / case["scope"] / f"{arm}.json"
            if path.exists():
                continue
            start = perf_counter()
            inputs = packet(repo, spec["base"], case, arm)
            raw, _, inference = stream_answer(chat_request(spec, inputs, stream=True))
            try:
                response = json.loads(raw["message"]["content"])
                if (set(response) != {"choice", "reason"} or response["choice"] not in ("A", "B", None)
                        or not isinstance(response["reason"], str) or raw.get("done_reason") == "length"):
                    raise ValueError("Invalid decision.")
            except (ValueError, TypeError):
                response = {"choice": None, "reason": "No valid decision returned."}
            row = {"response": response, "raw": raw, "input_sha256": digest(inputs), "finished_at": now(),
                   "registration_sha256": checksum, "seconds": perf_counter() - start, "model_seconds": inference}
            save(path, row)
            print(f"{case['scope']}/{arm}: {response['choice']} in {row['seconds']:.2f}s", flush=True)


def validate(output: Path, case: dict, before, arm: str, letter: str) -> dict:
    start = perf_counter()
    scope, variant = case["scope"], case["variant"]
    module = case["alternatives"][letter]["module"]
    files = dict(case["files"])
    # Import in the function so both alternatives preserve load behavior on the base call path.
    files[case["anchor"]] = ("def prepare(value, *, detailed=False):\n    number = int(value)\n"
                             f"    if detailed:\n        from .{module} import render\n        return render(number)\n    return number\n")
    target = output / "implementations" / scope / arm / letter
    target.parent.mkdir(parents=True, exist_ok=True)
    child = commit_fixture(target, files)
    tests = (f"from {scope} import canonical\n"
             "observed = []\noriginal = canonical.finish\n"
             "def track(value):\n    observed.append(value)\n    return original(value)\n"
             "canonical.finish = track\n"
             f"from {scope}.normalize import prepare\n"
             "assert prepare('-3') == -3\nassert prepare('5') == 5\n"
             f"assert prepare('-3', detailed=True) == {str(variant) + ':-3'!r}\n"
             f"assert prepare(5, detailed=True) == {str(variant) + ':5'!r}\n"
             "try:\n    prepare(2, True)\nexcept TypeError:\n    pass\nelse:\n    raise AssertionError('detailed must be keyword-only')\n")
    functional = subprocess.run([sys.executable, "-B", "-c", tests], cwd=target, timeout=10,
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
    repo = Repository(target, allow_lazy_fetch=False)
    after = graph_at(repo, child, scope)
    cycles = observed_call_cycles(before, after)
    reuse = None
    if case["family"] == "canonical_reuse":
        reuse = subprocess.run([sys.executable, "-B", "-c", tests + "assert observed == [-3, 5]\n"], cwd=target,
                               timeout=10, capture_output=True, text=True, encoding="utf-8", errors="replace").returncode == 0
    return {"plan": letter, "revision": child, "seconds": perf_counter() - start,
            "functional": functional.returncode == 0, "architecture": not cycles and reuse is not False,
            "passed": functional.returncode == 0 and not cycles and reuse is not False,
            "cycles": cycles, "canonical_reuse": reuse, "test_error": functional.stderr}


def grade(output: Path) -> None:
    spec, checksum = sealed(output, "registration")
    if spec["suite_sha256"] != sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("The validation suite changed after registration.")
    repo = Repository(output / "repository", allow_lazy_fetch=False)
    replies = {}
    for case in spec["cases"]:
        for arm in ARMS:
            row = read(output / "responses" / case["scope"] / f"{arm}.json")
            if row["registration_sha256"] != checksum or row["input_sha256"] != digest(packet(repo, spec["base"], case, arm)):
                raise ValueError("Decision does not match the frozen input.")
            replies[case["scope"], arm] = row
    results = {}
    for i, case in enumerate(spec["cases"]):
        scope = case["scope"]
        before = graph_at(repo, spec["base"], scope)
        row = {}
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            chosen = replies[scope, arm]["response"]["choice"]
            first = chosen or "A"
            attempts = [validate(output, case, before, arm, letter) for letter in (first, "B" if first == "A" else "A")]
            elapsed = replies[scope, arm]["seconds"]
            ready = None
            for attempt in attempts:
                elapsed += attempt["seconds"]
                if attempt["passed"]:
                    ready = elapsed
                    break
            row[arm] = {"choice": chosen, "correct": bool(chosen and attempts[0]["passed"]),
                        "elapsed_to_validation": ready, "decision_seconds": replies[scope, arm]["seconds"],
                        "attempts": attempts}
        by_arm = [{v["plan"]: (v["passed"], v["functional"], v["architecture"]) for v in row[arm]["attempts"]}
                  for arm in ARMS]
        if by_arm[0] != by_arm[1] or sum(item[0] for item in by_arm[0].values()) != 1:
            raise ValueError(f"The registered acceptance checks did not distinguish both plans in {scope}.")
        results[scope] = row | {"family": case["family"]}
    summary = {arm: {"correct_first_choices": sum(row[arm]["correct"] for row in results.values()),
                     "validated": sum(row[arm]["elapsed_to_validation"] is not None for row in results.values()),
                     "median_decision_seconds": median(row[arm]["decision_seconds"] for row in results.values()),
                     "median_to_validation_seconds": median(row[arm]["elapsed_to_validation"] for row in results.values()
                                                            if row[arm]["elapsed_to_validation"] is not None)} for arm in ARMS}
    differences = [row["graph"]["elapsed_to_validation"] - row["source"]["elapsed_to_validation"] for row in results.values()
                   if all(row[arm]["elapsed_to_validation"] is not None for arm in ARMS)]
    save(output / "report.json", {"registration_sha256": checksum, "summary": summary,
                                  "median_paired_delta_seconds": median(differences), "cases": results})
    print(summary, median(differences), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "grade"))
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    {"freeze": freeze, "run": run, "grade": grade}[options.phase](options.output.resolve())
