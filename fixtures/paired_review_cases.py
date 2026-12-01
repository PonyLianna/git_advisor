"""Executable controlled pairs for the 100-task plan review benchmark."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

from fixtures.release_demo import commit_fixture
from git_advisor.extract import Extractor
from git_advisor.graph_actions import Endpoint, NodeOperation, Operation


FAMILIES = ("direct_cycle", "transitive_cycle", "new_import", "keyword_binding", "preserve_data", "smaller_change", "viable_tie")
SYMBOLS = (("route", "worker", "prepare", "reload"), ("serve", "render", "format_value", "refresh"),
           ("dispatch", "resolve", "calculate", "execute"), ("handle", "process", "compute", "respond"))


def create_case(family: str, variant: int) -> dict:
    scope = f"case_{FAMILIES.index(family) + 1:02d}_{variant + 1:02d}"
    top, bridge, core, entry = SYMBOLS[variant % len(SYMBOLS)]
    path = f"{scope}/service.py"
    other = f"{scope}/alternate.py"
    offset = variant + 2
    numeric = [[5 + variant, 5 + variant + offset], [-2, -2 + offset]]
    rule = "functional"
    acceptance = f"{entry}(x) returns x + {offset} for positive and negative integer inputs."
    base = f"def {core}(value):\n    return value + {offset}\n"
    source = {path: base}

    def declaration(name: str) -> dict:
        return asdict(NodeOperation("add", Endpoint(path, "function", name)))

    def call(left: str, right: str, target: str = path) -> dict:
        return asdict(Operation("add", Endpoint(path, "function", left), "CALLS", Endpoint(target, "function", right)))

    def wrap(callee: str, argument: str = "value") -> str:
        return f"\n\ndef {entry}(value):\n    return {callee}({argument})\n"

    def plan(key: str, description: str, after: str, *operations: dict) -> dict:
        return {"id": key, "description": description, "paths": [path], "patch": {path: after},
                "declarations": [declaration(entry), *operations]}

    node = call(entry, core)
    target = f"Expose a public {entry} function for this package."
    if family in {"direct_cycle", "transitive_cycle"}:
        rule = "cycles"
        middle = bridge if family == "transitive_cycle" else core
        first = f"def {top}(value):\n    return {middle}(value)\n\n"
        link = f"def {bridge}(value):\n    return {core}(value)\n\n" if middle == bridge else ""
        base = first + link + base
        guarded = (first + link + f"def {core}(value, trace=False):\n    if trace:\n"
                   f"        return {top}(value)\n    return value + {offset}\n")
        source[path] = base if family == "direct_cycle" else first + f"def {core}(value):\n    return value + {offset}\n"
        first_plan = plan("direct", f"Have {entry} call {core} directly. Preserve the existing helpers.", base + wrap(core), node)
        second = plan("trace", f"Have {entry} call {core}. Add a trace-only call from {core} back to {top}.",
                      guarded + wrap(core), node, call(core, top))
    elif family == "new_import":
        rule = "imports"
        fallback = f"def fallback(value):\n    return value + {offset}\n"
        source[other] = fallback
        edge = asdict(Operation("add", Endpoint(path, "file", "service.py"), "IMPORTS", Endpoint(other, "file", "alternate.py")))
        first_plan = plan("local", f"Delegate {entry} to the existing {core} in service.py.", base + wrap(core), node)
        second = plan("import", f"Import fallback from alternate.py and have {entry} call it.",
                      f"from {scope}.alternate import fallback\n\n" + base + wrap("fallback"), edge, call(entry, "fallback", other))
    elif family == "keyword_binding":
        base = f"def {core}(*, value):\n    return value + {offset}\n"
        source[path] = base
        first_plan = plan("keyword", f"Make {entry} call {core} with value=value.", base + wrap(core, "value=value"), node)
        second = plan("positional", f"Make {entry} pass value as the sole positional argument to {core}.", base + wrap(core), node)
    elif family == "preserve_data":
        base = (f"def {core}(value):\n    return value.strip().lower()\n\n"
                f"def {bridge}(value):\n    return value.replace('-', '').strip().lower()\n")
        source[path] = base
        acceptance = f"{entry} strips outer whitespace and lowercases its input while preserving internal hyphens."
        numeric = [[f"  -Item{variant}-X  ", f"-item{variant}-x"], ["  Plain  ", "plain"]]
        first_plan = plan("preserve", f"Implement {entry} by calling {core} on the unmodified input.", base + wrap(core), node)
        second = plan("collapse", f"Implement {entry} by calling {bridge} on the unmodified input.", base + wrap(bridge), call(entry, bridge))
    elif family == "smaller_change":
        first_plan = plan("reuse", f"Implement {entry} as a wrapper around {core}.", base + wrap(core), node)
        second = plan("layer", f"Add {bridge} as a wrapper around {core}, then implement {entry} as a wrapper around {bridge}.",
                      base + f"\n\ndef {bridge}(value):\n    return {core}(value)\n" + wrap(bridge),
                      declaration(bridge), call(bridge, core), call(entry, bridge))
    else:
        base += f"\n\ndef {bridge}(value):\n    return value + {offset}\n"
        source[path] = base
        first_plan = plan("first", f"Implement {entry} by reusing {core}.", base + wrap(core), node)
        second = plan("second", f"Implement {entry} by reusing {bridge}.", base + wrap(bridge), call(entry, bridge))

    checks = [acceptance]
    if rule == "cycles":
        checks.append("Introduce no new directed cycle in the indexed call graph.")
    if rule == "imports":
        checks.append("Introduce no new indexed import between files.")
    plans = [first_plan, second]
    if variant % 2:
        plans.reverse()
    return {"scope": scope, "family": family, "entry": entry, "tests": numeric, "rule": rule,
            "files": source | {path: base}, "excerpts": source, "plans": plans, "task": target, "checks": checks}


def built_cases(output):
    recipes = [create_case(family, variant) for family in FAMILIES for variant in range(12)]
    files = {path: text for recipe in recipes for path, text in recipe["files"].items()}
    repository = output / "base-repository"
    base = commit_fixture(repository, files)
    return repository, base, recipes


def indexed(repo, revision: str):
    files = repo.files(revision, ())
    return Extractor(repo).build(files, {path: f"file:{path}" for path in files})


def git(repo: Path, *arguments: str) -> str:
    env = os.environ | {"GIT_AUTHOR_NAME": "Paired review fixture", "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
                        "GIT_COMMITTER_NAME": "Paired review fixture", "GIT_COMMITTER_EMAIL": "fixture@example.invalid"}
    return subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", *arguments],
                          check=True, capture_output=True, text=True, encoding="utf-8", env=env).stdout.strip()


def implement(output: Path, base: str, recipes: list[dict], index: int) -> tuple[Path, str]:
    repo = output / "base-repository"
    checkout = output / ("implement-a" if index == 0 else "implement-b")
    if checkout.exists():
        head = git(checkout, "rev-parse", "HEAD")
        if head != base:
            return checkout, head
    else:
        git(repo, "worktree", "add", "--quiet", "--detach", str(checkout.resolve()), base)
    for recipe in recipes:
        for path, text in recipe["plans"][index]["patch"].items():
            (checkout / path).write_text(text, encoding="utf-8", newline="\n")
    git(checkout, "add", "--all")
    git(checkout, "commit", "--quiet", "-m", f"Implement registered option {index + 1}")
    return checkout, git(checkout, "rev-parse", "HEAD")


def run_checks(checkout: Path, recipes: list[dict]) -> dict:
    evaluator = """
import importlib, json, sys
results = {}
for case in json.load(sys.stdin):
    scope = case['scope']
    try:
        fn = getattr(importlib.import_module(scope + '.service'), case['entry'])
        values = [fn(arg) for arg, _ in case['tests']]
        expected = [want for _, want in case['tests']]
        results[scope] = {'passed': values == expected, 'observed': values, 'expected': expected}
    except Exception as error:
        results[scope] = {'passed': False, 'error': str(error)}
print(json.dumps(results))
"""
    checks = [{key: recipe[key] for key in ("scope", "entry", "tests")} for recipe in recipes]
    result = subprocess.run([sys.executable, "-B", "-S", "-c", evaluator], cwd=checkout,
                            input=json.dumps(checks), capture_output=True, text=True, check=True, timeout=30)
    return json.loads(result.stdout)
