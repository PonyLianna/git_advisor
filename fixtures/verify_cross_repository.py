"""Run a small prospective check on pinned FastAPI, Linux, and Bright Nights snapshots."""

import argparse
import ast
from datetime import datetime, timezone
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter, sleep
from types import SimpleNamespace

from fixtures.replay_collateral import capture, score
from fixtures.replay_local_jepa import Timeline
from git_advisor.git import Repository
from git_advisor.index import write_index
from git_advisor.native_graph import NativeGraph, walk
from git_advisor.prospective import write_record


PROJECTS = {
    "fastapi": ("fastapi-template.git", "af086764b3615706f278f79273e86df682338108", "fastapi-scale.sqlite",
                ("backend/app", "frontend/src")),
    "linux": ("linux-leds.git", "8e04e5382aa989ae9a36dc0cb3f3c90347d5607f", "linux-led-review.sqlite",
              ("drivers/leds/leds-gpio.c", "drivers/leds/leds-gpio-study.h", "include/linux/leds.h")),
    "cataclysm": ("cataclysm-bn.git", "b1271ee847c7c95260a84b46f625d50a5ddbd0bc", "cataclysm-bn.sqlite",
                  ("src/overmap/note_label_utils.cpp", "src/overmap/note_label_utils.h",
                   "src/overmap/note_label_separators_study.h")),
}
ROUTE = "backend/app/api/routes/utils.py"
EMAIL_MODULE = "backend/app/email_delivery_study.py"
LED = "drivers/leds/leds-gpio.c"
LED_HEADER = "drivers/leds/leds-gpio-study.h"
NOTE = "src/overmap/note_label_utils.cpp"
NOTE_HEADER = "src/overmap/note_label_separators_study.h"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git(*args: str, data: bytes | None = None, index: Path | None = None) -> bytes:
    env = os.environ | {"GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0",
                        "GIT_AUTHOR_NAME": "Verification Fixture", "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
                        "GIT_COMMITTER_NAME": "Verification Fixture", "GIT_COMMITTER_EMAIL": "fixture@example.invalid"}
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    result = subprocess.run(["git", "--no-optional-locks", *args], env=env, input=data, capture_output=True, timeout=120)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace"))
    return result.stdout


def isolate(repo: Path, source: Path, base: str) -> None:
    git("init", "--quiet", str(repo))
    (repo / ".git/objects/info/alternates").write_bytes((source.joinpath("objects").resolve().as_posix() + "\n").encode())
    # A disposable shallow boundary retains the actual upstream tree and SHA.
    (repo / ".git/shallow").write_bytes((base + "\n").encode("ascii"))
    git("-C", str(repo), "cat-file", "-e", base + "^{commit}")


def variant_commit(repo: Path, name: str, base: str, files: dict[str, str]) -> str:
    index = repo.parent / (name + ".index")
    prefix = ("-C", str(repo))
    git(*prefix, "read-tree", base, index=index)
    for path, body in files.items():
        data = body.encode()
        blob = git(*prefix, "hash-object", "-w", "--stdin", data=data).decode().strip()
        git(*prefix, "update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", index=index)
        target = repo.parent / "scoped-patches" / name / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    tree = git(*prefix, "write-tree", "--missing-ok", index=index).decode().strip()
    ref = "refs/verification/" + name
    existing = git(*prefix, "for-each-ref", "--format=%(objectname)", ref).decode().strip()
    if existing:
        if git(*prefix, "rev-parse", existing + "^{tree}", existing + "^1").decode().split() != [tree, base]:
            raise ValueError("The existing candidate commit differs from the registered fixture.")
        return existing
    sha = git(*prefix, "commit-tree", tree, "-p", base, "-m", "Cross-repository verification " + name).decode().strip()
    git(*prefix, "update-ref", ref, sha)
    return sha


def endpoint(path: str, kind: str = "file", name: str | None = None) -> dict:
    return {"path": path, "kind": kind, "name": name or Path(path).name}


def plans(project: str) -> list[dict]:
    settings = {
        "fastapi": (ROUTE, EMAIL_MODULE, "test_email", "dispatch_test_email", "Extract test email dispatch into a helper"),
        "linux": (LED, LED_HEADER, "gpio_led_set", "study_led_level", "Extract GPIO LED level selection into a helper"),
        "cataclysm": (NOTE, NOTE_HEADER, "note_label_utils::strip_label_commands", "note_label_utils::study_trim_separators",
                      "Extract the final overmap label separator trim into a helper"),
    }
    original, separate, caller, helper, goal = settings[project]
    result = []
    for name, path in (("same-file", original), ("separate-file", separate)):
        new_file = path != original
        symbol = endpoint(path, "function", helper)
        result.append({"case_id": name, "task": project + "-helper-extraction", "intent": goal + f" in {path}.",
                       "planned_paths": [original, path] if new_file else [original],
                       "declared_edges": [{"change": "add", "source": endpoint(original, "function", caller),
                                           "relation": "CALLS", "target": symbol}],
                       "new_files": [endpoint(path)] if new_file else [],
                       "new_symbols": [{"owner": endpoint(path), "symbol": symbol}]})
    return result


def replace_once(source: str, needle: str, replacement: str) -> str:
    if source.count(needle) != 1:
        raise ValueError("The pinned source no longer matches the verification transformation.")
    return source.replace(needle, replacement, 1)


def patches(project: str, source: str) -> dict[str, dict[str, str]]:
    if project == "fastapi":
        start = source.index("    email_data = generate_test_email")
        end = source.index("    return Message", start)
        body = source[start:end]
        helper = "def dispatch_test_email(email_to: str) -> None:\n" + body
        updated = source[:start] + "    dispatch_test_email(email_to)\n" + source[end:]
        separate = replace_once(updated, "from app.utils import generate_test_email, send_email",
                                "from app.email_delivery_study import dispatch_test_email")
        return {"same-file": {ROUTE: updated + "\n\n" + helper},
                "separate-file": {ROUTE: separate, EMAIL_MODULE: "from app.utils import generate_test_email, send_email\n\n\n" + helper}}
    if project == "linux":
        assignment = "\tif (value == LED_OFF)\n\t\tlevel = 0;\n\telse\n\t\tlevel = 1;"
        updated = replace_once(source, assignment, "\tlevel = study_led_level(value);")
        helper = "static inline int study_led_level(enum led_brightness value)\n{\n\treturn value != LED_OFF;\n}\n"
        marker = "static void gpio_led_set("
        return {"same-file": {LED: replace_once(updated, marker, helper + "\n" + marker)},
                "separate-file": {LED: replace_once(updated, marker, '#include "leds-gpio-study.h"\n\n' + marker),
                                  LED_HEADER: helper}}
    start = source.index("    while (!note_text.empty() && note_text.back()")
    end = source.index("    return trim_whitespaces(note_text);", start)
    body = source[start:end]
    helper = "inline auto study_trim_separators(std::string note_text) -> std::string {\n" + body + "    return note_text;\n}\n"
    updated = source[:start] + "    note_text = study_trim_separators(note_text);\n\n" + source[end:]
    namespace = "namespace note_label_utils {"
    separate = replace_once(updated, '#include "note_label_utils.h"',
                            '#include "note_label_utils.h"\n#include "note_label_separators_study.h"')
    return {"same-file": {NOTE: replace_once(updated, namespace, namespace + "\n" + helper + "\n")},
            "separate-file": {NOTE: separate, NOTE_HEADER: "#pragma once\n#include <string>\n\n" + namespace + "\n" + helper + "}\n"}}


def validate(project: str, original: str, files: dict[str, str], native: NativeGraph) -> list[str]:
    if project == "fastapi":
        parsed = ast.parse(files[ROUTE])
        old_route = next(node for node in ast.parse(original).body if isinstance(node, ast.FunctionDef) and node.name == "test_email")
        new_route = next(node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == "test_email")
        assert [ast.dump(node) for node in old_route.decorator_list] == [ast.dump(node) for node in new_route.decorator_list]
        captured = []
        fake = {"Message": SimpleNamespace, "EmailStr": str,
                "generate_test_email": lambda email_to: SimpleNamespace(subject=f"Test {email_to}", html_content="body"),
                "send_email": lambda **kwargs: captured.append(kwargs)}
        # Exercise the selected route and helper with local stubs. Decorators are verified above.
        source = ast.parse(files.get(EMAIL_MODULE, files[ROUTE]))
        helper = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "dispatch_test_email")
        new_route.decorator_list = []
        module = ast.Module(body=[helper, new_route], type_ignores=[])
        exec(compile(module, ROUTE, "exec"), fake)
        result = fake["test_email"]("check@example.invalid")
        assert result.message == "Test email sent"
        assert captured == [{"email_to": "check@example.invalid", "subject": "Test check@example.invalid", "html_content": "body"}]
        return ["route decorators unchanged", "stubbed email dispatch and response passed"]

    main, dialect = (LED, "c") if project == "linux" else (NOTE, "cpp")
    parser = native.parsers[dialect]

    def syntax_errors(source: str) -> int:
        return sum(node.type == "ERROR" or node.is_missing for node in walk(parser.parse(source.encode()).root_node))

    for path, text in files.items():
        assert syntax_errors(text) <= (syntax_errors(original) if path == main else 0)
    combined = "\n".join(files.values())
    if project == "linux":
        assert "return value != LED_OFF;" in combined and "level = study_led_level(value);" in files[main]
        return ["C parse error count did not increase", "LED level expression and new call verified"]
    loops = [line for line in original.splitlines() if "while (!note_text.empty()" in line]
    assert len(loops) == 2 and all(line in combined for line in loops)
    assert "note_text = study_trim_separators(note_text);" in files[main]
    return ["C++ parse error count did not increase", "original trim loops and new call verified"]


def verify(data: Path, output: Path) -> dict:
    data, output = data.resolve(), output.resolve()
    native = NativeGraph()
    if not native.parsers:
        raise ValueError("Enable the workspace-local C and C++ parser packages for the cross-repository check.")
    output.mkdir(parents=True, exist_ok=False)
    validation_bytes = inspect.getsource(validate).encode()
    validation_hash = sha256(validation_bytes).hexdigest()
    (output / "validation-reference.py").write_bytes(validation_bytes)
    indexed_projects = {}
    for project, (git_dir, base, _, scope) in PROJECTS.items():
        folder = output / project
        folder.mkdir()
        repo = folder / "repo"
        isolate(repo, data / git_dir, base)
        database = folder / "base.sqlite"
        indexed = write_index(database, Repository(repo), base, None, None, scope)
        if indexed["tip"] != base:
            raise ValueError("The isolated index did not preserve the upstream base.")
        indexed_projects[project] = folder, repo, database, base

    for project, (folder, repo, database, base) in indexed_projects.items():
        sources = []
        for origin, (_, _, archive, _) in PROJECTS.items():
            if origin != project:
                archive_path = data / archive
                past = Timeline.open(archive_path)
                sources.append({"family": origin, "index": str(archive_path.resolve()), "through": past.commits[-1].sha})
        manifest = folder / "plans.json"
        write_record(manifest, {"base_sha": base, "available_at": now(), "validation_suite_sha256": validation_hash,
                                "held_out_family": project, "training": sources, "cases": plans(project)})
        frozen = folder / "forecasts.json"
        started = perf_counter()
        receipt = capture(database, manifest, frozen)
        elapsed = perf_counter() - started
        print(f"{project}: sealed forecasts with target family held out", flush=True)
        write_record(folder / "forecast-timing.json", {"fit_and_predict_seconds": elapsed, "sha256": receipt["sha256"]})

    # The three forecast files and their rule deductions now exist. Create the
    # prospective outcomes only after all folds are sealed.
    sleep(1.1)
    return finish(output, native)


def finish(output: Path, native: NativeGraph) -> dict:
    if not native.parsers:
        raise ValueError("Enable the workspace-local C and C++ parser packages for the cross-repository check.")
    output = output.resolve()
    original_suite = (output / "validation-reference.py").read_bytes()
    original_suite_hash = sha256(original_suite).hexdigest()
    current_suite = inspect.getsource(validate).encode()
    suite_hash = sha256(current_suite).hexdigest()
    amendment = None
    if original_suite_hash != suite_hash:
        expected = original_suite.replace(b'lambda email: SimpleNamespace(subject=f"Test {email}"',
                                          b'lambda email_to: SimpleNamespace(subject=f"Test {email_to}"', 1)
        if current_suite != expected:
            raise ValueError("The validation suite differs beyond the registered keyword repair.")
        record_path = output / "validation-amendment.json"
        if record_path.exists():
            amendment = json.loads(record_path.read_bytes())
        else:
            amendment = {"original_suite_sha256": original_suite_hash, "replacement_suite_sha256": suite_hash,
                         "registered_at": now(), "reason": "Align the email mock argument name with the real email_to keyword. "
                                                            "The registered assertions and their expected values are unchanged."}
            write_record(record_path, amendment)
            (output / "validation-reference-amended.py").write_bytes(current_suite)
        if amendment["replacement_suite_sha256"] != suite_hash:
            raise ValueError("The amended validation suite differs from the registered repair.")

    prepared = {}
    for project, (_, base, _, scope) in PROJECTS.items():
        folder = output / project
        frozen = folder / "forecasts.json"
        raw = frozen.read_bytes()
        forecast = json.loads(raw)
        if (forecast["base_sha"] != base or forecast["held_out_family"] != project
                or forecast["validation_suite_sha256"] != original_suite_hash
                or sha256((folder / "plans.json").read_bytes()).hexdigest() != forecast["plan_sha256"]):
            raise ValueError(f"The sealed forecast and plan for {project} disagree.")
        timing_file = folder / "forecast-timing.json"
        timing = json.loads(timing_file.read_bytes())["fit_and_predict_seconds"] if timing_file.exists() else None
        prepared[project] = folder, folder / "repo", frozen, sha256(raw).hexdigest(), timing

    results = {}
    for project, (folder, repo, frozen, digest, elapsed) in prepared.items():
        _, base, _, scope = PROJECTS[project]
        manifest = folder / "outcomes.json"
        if not manifest.exists():
            original_path = {"fastapi": ROUTE, "linux": LED, "cataclysm": NOTE}[project]
            original = git("-C", str(repo), "show", f"{base}:{original_path}").decode("utf-8")
            outcomes = []
            for name, changes in patches(project, original).items():
                revision = variant_commit(repo, name, base, changes)
                started = perf_counter()
                try:
                    checks = validate(project, original, changes, native)
                    passed = True
                except (AssertionError, SyntaxError) as error:
                    checks = [str(error) or "A scoped acceptance check failed."]
                    passed = False
                duration = perf_counter() - started
                tested = now()
                db = folder / (name + ".sqlite")
                write_index(db, Repository(repo), revision, None, None, scope)
                outcomes.append({"case_id": name, "index": db.name, "revision": revision, "passed": passed,
                                 "suite_sha256": suite_hash, "validated_at": tested, "checks": checks,
                                 "validation_seconds": duration})
            record = {"forecast_sha256": digest, "outcomes": outcomes}
            if amendment is not None:
                record["validation_amendment"] = amendment
            write_record(manifest, record)
        report_path = folder / "report.json"
        if not report_path.exists():
            score(frozen, manifest, report_path)
        report = json.loads(report_path.read_bytes())
        if report["forecast_sha256"] != digest:
            raise ValueError("The existing score report refers to a different forecast.")
        results[project] = {"base_sha": base, "scope": scope, "forecast_fit_and_predict_seconds": elapsed,
                            "report": str(report_path), "metrics": report["metrics"], "paired_ranking": report["paired_ranking"],
                            "cases": [{key: case[key] for key in ("case_id", "revision", "explicit_matched", "rules_matched",
                                                                  "global_edges", "scored_collateral", "shared_recall_at_5")}
                                      for case in report["cases"]]}
        print(f"{project}: two outcomes checked and scored", flush=True)
    summary = {"schema": "cross-repository-verification-v1", "native": native.identity, "folds": results}
    if amendment is not None:
        summary["validation_amendment"] = amendment
    return write_record(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="directory holding the pinned repositories and graph indexes")
    parser.add_argument("--output", type=Path, required=True, help="new directory for disposable fixtures and reports")
    parser.add_argument("--finish", action="store_true", help="score from already sealed forecasts in the output directory")
    args = parser.parse_args()
    result = finish(args.output, NativeGraph()) if args.finish else verify(args.archives, args.output)
    print(json.dumps(result, indent=2))
