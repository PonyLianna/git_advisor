"""Validate generated patches in detached checkouts and compare paired outcomes."""

import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from textwrap import dedent
from time import perf_counter

from fixtures import code_generation_cases as controlled
from fixtures.benchmark_code_generation import ARMS, OLD, STUDY, SUITES, digest, packet, response, sealed
from fixtures.benchmark_llm_pairs import added_architecture_findings, calls_between
from fixtures.paired_review_cases import git, indexed
from fixtures.verify_llm_graph_evidence import observed_alternatives
from fixtures.verify_prospective_residual import graph_at, validate
from git_advisor.git import Repository
from git_advisor.graph_actions import observed_call_cycles, score
from git_advisor.llm_review import read, save


REGRESSIONS = {
    "flask": ("src", "tests/test_config.py", "tests/test_json.py", "tests/test_helpers.py", "tests/test_templating.py",
              "-k", "not test_async_view"),
    "httpx": (".", "tests/models/test_queryparams.py", "tests/models/test_url.py", "--noconftest", "-o", "filterwarnings="),
}
ARCHIVED_KEYWORDS = {
    "httpx-preserve-query-values": ("QueryParams.set", "keep_tail"),
    "httpx-limit-query-values": ("QueryParams.get_list", "limit"),
    "pytest-location-basename": ("getlocation", "basename_only"),
    "pytest-terminal-line-ending": ("TerminalWriter.line", "end"),
}
CONTROLLED_KEYWORDS = {"call_cycle": "framed", "import_direction": "label", "ordered_values": "keep_tail",
                       "normalization": "keep_hyphens", "lookup_fallback": "aliases"}


def suite_for(group: str) -> Path:
    index = ("llm-paired-fresh-outcomes", "llm-cycle-fresh-outcomes", "llm-jepa-fresh-outcomes",
             "llm-jepa-disagreement-outcomes").index(group)
    return Path(__file__).with_name(f"paired_llm_{SUITES[index]}_acceptance.py").resolve()


def run_regressions(checkout: Path, family: str, log: Path) -> dict | None:
    if family not in REGRESSIONS:
        return None
    src, *arguments = REGRESSIONS[family]
    env = {name: value for name, value in os.environ.items() if not name.startswith(("PYTHON", "PYTEST"))}
    env.update(PYTHONPATH=str((checkout / src).resolve()), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    start = perf_counter()
    try:
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "pytest", "-q", "-p", "no:cacheprovider", *arguments],
                                cwd=checkout, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=45)
        log.write_text(result.stdout + result.stderr, encoding="utf-8")
        return {"passed": result.returncode == 0, "exit_code": result.returncode,
                "summary": result.stdout.strip().splitlines()[-1:] or ["No test summary"], "seconds": perf_counter() - start}
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "Upstream regression subset timed out."}


def apply_blocks(repo: Path, case: dict, answer: dict) -> None:
    blocks = {block["id"]: block for block in case["brief"]["blocks"]}
    edits = defaultdict(list)
    for edit in answer["edits"]:
        block = blocks[edit["block"]]
        edits[block["path"]].append((block["start"] - 1, block["source"], edit["code"]))
    updates = {}
    for path, placements in edits.items():
        target = repo / path
        original = target.read_bytes().decode("utf-8")
        newline = "\r\n" if "\r\n" in original else "\n"
        lines = original.replace("\r\n", "\n").splitlines(keepends=True)
        for start, before, replacement in sorted(placements, reverse=True):
            end = start + len(before.splitlines())
            if "".join(lines[start:end]) != before.replace("\r\n", "\n"):
                raise ValueError(f"Editable block does not match pinned source in {path} at line {start + 1}.")
            replacement = replacement.replace("\r\n", "\n").rstrip("\n") + "\n"
            lines[start:end] = replacement.splitlines(keepends=True)
        modified = "".join(lines).replace("\n", newline)
        compile(modified, path, "exec")
        if modified != original:
            updates[target] = modified
    if not updates:
        raise ValueError("The response produced no code change.")
    for target, source in updates.items():
        target.write_bytes(source.encode("utf-8"))


def call_targets(graph, path: str, name: str, wanted_path: str | None = None) -> set:
    anchors = {key for key, node in graph.nodes.items() if node.path == path and node.name == name}
    return {(graph.nodes[target].path, graph.nodes[target].name) for source, kind, target in graph.edges
            if source in anchors and kind == "CALLS" and (wanted_path is None or graph.nodes[target].path == wanted_path)}


def function_nodes(checkout: Path, path: str) -> dict:
    tree = ast.parse((checkout / path).read_bytes())
    return {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


def parameters(args: ast.arguments) -> list[tuple]:
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    return ([("positional-only" if i < len(args.posonlyargs) else "positional-or-keyword", arg.arg,
              ast.dump(value) if value is not None else None) for i, (arg, value) in enumerate(zip(positional, defaults))]
            + ([("vararg", args.vararg.arg, None)] if args.vararg else [])
            + [("keyword-only", arg.arg, ast.dump(value) if value is not None else None)
               for arg, value in zip(args.kwonlyargs, args.kw_defaults)]
            + ([("kwarg", args.kwarg.arg, None)] if args.kwarg else []))


def archived_api(key: str, checkout: Path, case: dict) -> list[str]:
    trees, problems = {}, []
    for block in case["brief"]["blocks"]:
        path, symbol = block["path"], block["symbol"]
        if path not in trees:
            trees[path] = ast.parse((checkout / path).read_bytes())
        new = trees[path]
        for part in symbol.split("."):
            new = next((item for item in new.body if getattr(item, "name", None) == part), None)
            if new is None:
                break
        old = ast.parse(dedent(block["source"])).body[0]
        if not isinstance(new, (ast.FunctionDef, ast.AsyncFunctionDef)):
            problems.append(f"{symbol}: removed original definition")
            continue
        old_params, new_params = parameters(old.args), parameters(new.args)
        names = {name for _, name, _ in old_params}
        if [row for row in new_params if row[1] in names] != old_params:
            problems.append(f"{symbol}: changed an existing parameter kind or default")
        if any(kind in {"positional-only", "positional-or-keyword", "keyword-only"} and default is None
               for kind, name, default in new_params if name not in names):
            problems.append(f"{symbol}: added a required argument to an existing API")
        if [ast.dump(item) for item in new.decorator_list] != [ast.dump(item) for item in old.decorator_list]:
            problems.append(f"{symbol}: changed an existing decorator")
        if key in ARCHIVED_KEYWORDS:
            expected_symbol, keyword = ARCHIVED_KEYWORDS[key]
            if symbol == expected_symbol and not any(kind == "keyword-only" and name == keyword for kind, name, _ in new_params):
                problems.append(f"{symbol}: {keyword} must be keyword-only")
    return problems


def shared_helper(graph, checkout: Path, path: str, left: str, right: str, marker: str = "", *,
                  forbid_public_calls: bool = False) -> bool:
    common = call_targets(graph, path, left) & call_targets(graph, path, right)
    common -= {(path, left), (path, right)}
    if not common:
        return False
    if forbid_public_calls and ((path, right) in call_targets(graph, path, left) or (path, left) in call_targets(graph, path, right)):
        return False
    if not marker:
        return any(candidate == path for candidate, _ in common)
    functions = function_nodes(checkout, path)
    return all(marker not in ast.unparse(functions[symbol]) for symbol in (left, right)) and any(
        marker in ast.unparse(function_nodes(checkout, other)[name]) for other, name in common
        if name in function_nodes(checkout, other))


def controlled_architecture(before, after, recipe: dict, tests: dict, checkout: Path, original: Path) -> dict:
    rules, scope = recipe["rules"], recipe["scope"]

    def path(module):
        return f"{scope}/{module}.py"

    issues = {"call_cycles": observed_call_cycles(before, after)}
    if contract := rules.get("requires_call"):
        calls = [row["required_helper_ran"] for row in tests.get("checks", []) if row["required_helper_ran"] is not None]
        if not calls or not all(calls):
            issues["missing_shared_call"] = contract
    if blocked := rules.get("forbids_import"):
        a, b = blocked
        # Inspect imports within functions as well as module-level indexed edges.
        for node in ast.walk(ast.parse((checkout / path(a)).read_bytes())):
            if isinstance(node, ast.ImportFrom) and (
                    node.module in {f"{scope}.{b}", b} or node.module in (None, scope) and any(x.name == b for x in node.names)):
                issues["forbidden_import"] = blocked
            if isinstance(node, ast.Import) and any(alias.name in {b, f"{scope}.{b}"} for alias in node.names):
                issues["forbidden_import"] = blocked
    if signatures := rules.get("preserve_signature"):
        module, symbol = signatures
        old = function_nodes(original, path(module)).get(symbol)
        new = function_nodes(checkout, path(module)).get(symbol)
        if new is None or ast.dump(old.args) != ast.dump(new.args):
            issues["modified_signature"] = signatures
    if shared := rules.get("shared_implementation"):
        module, first, second = shared
        if not shared_helper(after, checkout, path(module), first, second, forbid_public_calls=True):
            issues["missing_shared_helper"] = shared
    return issues


def archived_architecture(key: str, original: dict, before, after, checkout: Path) -> dict:
    issues = added_architecture_findings(before, after) if original.get("scope_architecture_checks") else {}
    if constraint := original.get("no_bidirectional_call"):
        calls = calls_between(after, constraint["path"], constraint["names"])
        issues["bidirectional_calls"] = sorted(calls) if len(calls) == 2 else []
    if key == "flask-template-compilation":
        if not shared_helper(after, checkout, "src/flask/templating.py", "render_template_string", "stream_template_string", ".from_string("):
            issues["missing_shared_helper"] = ["render_template_string", "stream_template_string"]
    elif key == "pytest-own-mark-lookup":
        if not shared_helper(after, checkout, "src/_pytest/mark/structures.py", "get_mro_mark_groups", "get_unpacked_marks",
                             '__dict__.get('):
            issues["missing_shared_helper"] = ["get_mro_mark_groups", "get_unpacked_marks"]
    return issues


def checked_reply(output: Path, checksum: str, key: str, case: dict, arm: str) -> dict:
    row = read(output / "responses" / key / f"{arm}.json")
    if (row["case"], row["arm"], row["registration_sha256"], row["input_sha256"], row["answer"]) != (
            key, arm, checksum, digest(packet(case, arm)), response(row["raw"], case)):
        raise ValueError(f"Saved response does not match the registration for {key}/{arm}.")
    return row


def worktree(source: Path, revision: str, target: Path) -> None:
    if target.exists():
        if git(target, "rev-parse", "HEAD") != revision or git(target, "status", "--porcelain", "--untracked-files=no"):
            git(target, "reset", "--hard", revision)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    git(source, "worktree", "add", "--detach", "--quiet", str(target), revision)


def commit(checkout: Path, label: str) -> str:
    git(checkout, "add", "-u")
    git(checkout, "-c", "core.hooksPath=/dev/null", "commit", "--quiet", "-m", label)
    return git(checkout, "rev-parse", "HEAD")


def diff_details(repo: Repository, base: str, revision: str, path: Path, *scope: str) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(repo.run("diff", "--no-ext-diff", base, revision, "--", *scope))
    stats = [row.split("\t", 2) for row in repo.run("diff", "--numstat", base, revision, "--", *scope).decode().splitlines()]
    return {"diff": str(path), "files": len(stats), "insertions": sum(int(x) for x, _, _ in stats),
            "deletions": sum(int(y) for _, y, _ in stats)}


def grade_controlled(output: Path, cases: dict, recipes: dict, replies: dict) -> dict:
    base = next(iter(cases.values()))["base"]
    source = output / "controlled-base"
    before = indexed(Repository(source, allow_lazy_fetch=False), base)
    results = defaultdict(dict)
    for arm in ARMS:
        checkout = output / "controlled-results" / arm
        worktree(source, base, checkout)
        applicable = []
        for key, case in cases.items():
            answer = replies[key][arm]["answer"]
            if not answer["valid"]:
                results[key][arm] = rejected(answer["error"])
                continue
            try:
                apply_blocks(checkout, case, answer)
                applicable.append(key)
            except (SyntaxError, ValueError) as error:
                results[key][arm] = rejected(str(error))
        if not applicable:
            continue
        revision = commit(checkout, f"Apply {arm} controlled patches")
        repo = Repository(checkout, allow_lazy_fetch=False)
        after = indexed(repo, revision)
        for key in applicable:
            recipe = recipes[key]
            path = output / "patches" / key / f"{arm}.patch"
            diff = diff_details(repo, base, revision, path, key)
            started = perf_counter()
            tests = controlled.execute(checkout, recipe)
            if keyword := CONTROLLED_KEYWORDS.get(recipe["family"]):
                module, symbol, *_ = recipe["tests"][0]
                node = function_nodes(checkout, f"{key}/{module}.py").get(symbol)
                checks = [] if node is not None and any(arg.arg == keyword for arg in node.args.kwonlyargs) else [keyword]
                tests.update(api_contract_violations=checks, passed=tests["passed"] and not checks)
            prior, current = before.scope(key), after.scope(key)
            findings = controlled_architecture(prior, current, recipe, tests, checkout, source)
            results[key][arm] = outcome(tests, findings, None, prior, current, revision, diff, perf_counter() - started)
    return results


def rejected(reason: str) -> dict:
    return {"applied": False, "functional": False, "architecture": None, "accepted": False, "error": reason}


def outcome(tests: dict, findings: dict, regression: dict | None, before, after, revision: str, diff: dict,
            validation_seconds: float) -> dict:
    architecture = not any(findings.values())
    return {"applied": True, "functional": tests["passed"], "architecture": architecture,
            "accepted": tests["passed"] and architecture and (regression is None or regression["passed"]),
            "architecture_findings": findings, "functional_checks": tests, "regressions": regression,
            "changes": diff, "changed_facts": score(before, after, ())["total"], "revision": revision,
            "validation_seconds": validation_seconds}


def grade_archived(pilot: Path, output: Path, key: str, case: dict, original: dict, replies: dict) -> tuple[str, dict]:
    family, base, scope = case["family"], case["base"], case["scope"]
    baseline = pilot / case["group"] / key
    suite = suite_for(case["group"])
    pool = output / "repo-pools" / family
    saved = output / "real-results" / key
    saved.mkdir(parents=True, exist_ok=True)
    source = Repository(pool, allow_lazy_fetch=False)
    before = graph_at(source, base, scope)
    recorded = observed_alternatives(pilot, key, original)
    reference = min((name for name, row in recorded.items() if row["functional"] and row["architecture"]),
                    key=lambda name: (recorded[name]["changed_facts"], name))
    results = {}
    for arm in (*ARMS, "reference"):
        checkout = saved / arm
        started = perf_counter()
        if arm == "reference":
            revision = recorded[reference]["revision"]
            # This local fixture pool also contains both archived candidate commits.
            worktree(baseline / "git", revision, checkout)
        else:
            answer = replies[arm]["answer"]
            if not answer["valid"]:
                results[arm] = rejected(answer["error"])
                continue
            worktree(pool, base, checkout)
            try:
                apply_blocks(checkout, case, answer)
            except (SyntaxError, ValueError) as error:
                results[arm] = rejected(str(error))
                continue
            revision = commit(checkout, f"Apply generated patch for {key} ({arm})")
        try:
            tests = validate(saved, key, arm, revision, suite)
        except (subprocess.TimeoutExpired, json.JSONDecodeError) as error:
            tests = {"passed": False, "error": str(error)}
        api = archived_api(key, checkout, case)
        tests.update(api_contract_violations=api, passed=tests["passed"] and not api)
        regression = run_regressions(checkout, family, saved / f"{arm}-upstream.log")
        patched = Repository(checkout, allow_lazy_fetch=False)
        after = graph_at(patched, revision, scope)
        findings = archived_architecture(key, original, before, after, checkout)
        diff = diff_details(patched, base, revision, output / "patches" / key / f"{arm}.patch")
        results[arm] = outcome(tests, findings, regression, before, after, revision, diff, perf_counter() - started)
    results["reference"]["selected_reference"] = reference
    print(f"Checked {key}: " + ", ".join(f"{arm}={row['accepted']}" for arm, row in results.items()), flush=True)
    return key, results


def summary(rows: list[dict]) -> dict:
    results = {}
    for arm in ARMS:
        outcomes = [row[arm] for row in rows]
        seconds = sorted(row["generation_seconds"] for row in outcomes)
        results[arm] = {field: sum(row[field] is True for row in outcomes)
                        for field in ("applied", "functional", "architecture", "accepted")}
        results[arm].update(median_generation_seconds=median(seconds), p95_generation_seconds=seconds[ceil(len(seconds) * 0.95) - 1],
                            total_generation_seconds=sum(seconds), median_prompt_tokens=median(row["prompt_tokens"] for row in outcomes))
    pairs = [tuple(row[arm]["accepted"] for arm in ARMS) for row in rows]
    results["paired_accepted"] = {name: pairs.count(pair) for name, pair in (("both", (True, True)), ("source_only", (True, False)),
                                                                         ("graph_only", (False, True)), ("neither", (False, False)))}
    results["median_paired_generation_increase_seconds"] = median(row["graph"]["generation_seconds"] - row["source"]["generation_seconds"]
                                                                  for row in rows)
    matched = [row for row in rows if row["source"]["accepted"] and row["graph"]["accepted"]]
    if matched:
        results["both_accepted_size"] = {arm: {
            "median_changed_facts": median(row[arm]["changed_facts"] for row in matched),
            "median_changed_lines": median(row[arm]["changes"]["insertions"] + row[arm]["changes"]["deletions"] for row in matched),
            "median_changed_files": median(row[arm]["changes"]["files"] for row in matched)} for arm in ARMS}
    references = [row["reference"] for row in rows if "reference" in row]
    if references:
        results["reference"] = {field: sum(row[field] is True for row in references)
                                for field in ("functional", "architecture", "accepted")}
    return results


def grade(pilot: Path, output: Path) -> None:
    spec, checksum = sealed(output, "registration")
    acceptance, acceptance_sha = sealed(output, "acceptance")
    originals, previous = sealed(pilot / OLD, "registration")
    if (spec["schema"], spec["acceptance_sha256"], acceptance["previous_study"]) != (STUDY, acceptance_sha, previous):
        raise ValueError("Use the original registered case set and checks.")
    replies = {key: {arm: checked_reply(output, checksum, key, case, arm) for arm in ARMS}
               for key, case in spec["cases"].items()}
    controlled_cases = {key: case for key, case in spec["cases"].items() if case["kind"] == "controlled"}
    archived_cases = {key: case for key, case in spec["cases"].items() if case["kind"] == "archived"}
    baselines = {}
    for family in sorted({row["family"] for row in archived_cases.values()}):
        pool = output / "repo-pools" / family
        if not pool.exists():
            pool.parent.mkdir(exist_ok=True)
            donor = pilot / "python-only-transfer" / "repos" / f"{family}.git"
            subprocess.run(["git", "clone", "--quiet", "--local", "--shared", "--no-checkout", str(donor), str(pool)], check=True)
        key, case = next((k, c) for k, c in archived_cases.items() if c["family"] == family)
        checkout = pilot / case["group"] / key / "baseline"
        baselines[family] = run_regressions(checkout, family, output / f"{family}-baseline-upstream.log")
        if baselines[family] is not None and not baselines[family]["passed"]:
            raise ValueError(f"The upstream regression subset failed on the untouched {family} base.")
    outcomes = grade_controlled(output, controlled_cases, acceptance["controlled"], replies)
    print(f"Ran functional and architecture checks for {len(outcomes)} controlled pairs.", flush=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = [workers.submit(grade_archived, pilot, output, key, case, originals["cases"][key], replies[key])
                   for key, case in archived_cases.items()]
        outcomes.update(item.result() for item in pending)
    groups = defaultdict(list)
    for key, case in spec["cases"].items():
        for arm in ARMS:
            reply = replies[key][arm]
            outcomes[key][arm].update(note=reply["answer"].get("note"), valid_response=reply["answer"]["valid"],
                                      generation_seconds=reply["seconds"], prompt_tokens=reply["raw"]["prompt_eval_count"],
                                      generated_tokens=reply["raw"]["eval_count"])
        groups[case["kind"]].append(outcomes[key])
        groups[case["family"]].append(outcomes[key])
    table = summary(list(outcomes.values()))
    graders = {Path(__file__), Path(controlled.__file__), *(suite_for(case["group"]) for case in archived_cases.values())}
    save(output / "report.json", {"schema": STUDY, "registration_sha256": checksum, "summary": table,
                                  "groups": {key: summary(rows) for key, rows in groups.items()},
                                  "upstream_baselines": baselines, "cases": outcomes,
                                  "grader_sha256": {file.name: sha256(file.read_bytes()).hexdigest() for file in sorted(graders)}})
    print(json.dumps(table, indent=2), flush=True)
