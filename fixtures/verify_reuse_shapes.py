"""Replay the frozen return-shape gate and probe pinned Click helpers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from fixtures.replay_reuse_reasoning import CALL_PLANS, TASKS
from git_advisor.git import Repository
from git_advisor.reuse_contract import check_invocation, check_return_shape


CLICK_BASE = "08b803cf32ceb2ae6a772c62d5da42757a897d44"
SHAPES = {"open_stdin": "context_manager", "summarize_help": "text"}


def check(status: bool, detail: str) -> dict:
    return {"status": "passed" if status else "failed", "detail": detail}


def probe_click(folder: Path) -> list[dict]:
    repo = Repository(folder / "repo", allow_lazy_fetch=False)
    snapshot = folder / "snapshots" / "base"
    entries = {path: entry.oid for path, entry in repo.files(CLICK_BASE, ("src/click",)).items()
               if entry.kind == "file" and path.endswith(".py")}
    blobs = repo.blobs(sorted(set(entries.values())))
    available = {path.relative_to(snapshot).as_posix() for path in (snapshot / "src/click").rglob("*.py")}
    if available != entries.keys() or any((snapshot / path).read_bytes() != blobs[oid] for path, oid in entries.items()):
        raise ValueError("Click runtime files differ from the pinned Git snapshot.")
    sys.path.insert(0, str(snapshot / "src"))

    import click
    from click._compat import open_stream, strip_ansi
    from click.decorators import help_option
    from click.testing import CliRunner
    from click.utils import _make_default_short_help

    if not Path(click.__file__).resolve().is_relative_to(snapshot.resolve() / "src/click"):
        raise ValueError("Expected to import the pinned Click snapshot.")

    def stream_probe(helper) -> dict:
        @click.command()
        def read():
            with helper("-", mode="r") as handle:
                click.echo(handle.read(), nl=False)
            click.echo("closed" if handle.closed else "open")

        result = CliRunner().invoke(read, input="one\ntwo\n")
        if result.exception:
            return check(False, f"Using the result in a with block raised {type(result.exception).__name__}.")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            path.write_text("regular file", encoding="ascii")
            with helper(str(path), mode="r") as handle:
                text = handle.read()
        return check(result.exit_code == 0 and result.output == "one\ntwo\nopen\n" and text == "regular file" and handle.closed,
                     "Read a regular file and standard input, then checked both stream lifetimes.")

    description = "First sentence. Second sentence.\n\nAnother paragraph."
    help_checks = {}
    for ref, helper in (("src/click/utils.py::_make_default_short_help", _make_default_short_help),
                        ("src/click/decorators.py::help_option", help_option)):
        long = helper(description, max_length=30)
        short = helper(description, max_length=10)
        if long == "First sentence." and short == "First...":
            help_checks[ref] = check(True, "Returned the first sentence at 30 characters and truncated it at 10.")
        else:
            help_checks[ref] = check(False, f"Returned {type(long).__name__} and {type(short).__name__} at the two limits.")

    ansi_checks = {}
    for ref, helper in (("src/click/termui.py::style", click.style), ("src/click/termui.py::unstyle", click.unstyle),
                        ("src/click/_compat.py::strip_ansi", strip_ansi)):
        removed = helper("\x1b[31mready\x1b[0m") == "ready"
        unchanged = helper("already plain") == "already plain"
        ansi_checks[ref] = check(removed and unchanged, f"Removed ANSI styling: {removed}. Preserved plain text: {unchanged}.")

    runtime = {
        "open_stdin": {"src/click/utils.py::open_file": stream_probe(click.open_file),
                       "src/click/_compat.py::open_stream": stream_probe(open_stream)},
        "summarize_help": help_checks,
    }
    examples = []
    for case, family, anchor, intent, _ in TASKS:
        if family == "click" and case in runtime:
            positional, keywords = CALL_PLANS[case]
            label = {"open_stdin": "Open standard input", "summarize_help": "Summarize help text"}[case]
            examples.append({"label": label, "plan": {"revision": CLICK_BASE, "anchor": anchor, "intent": intent,
                            "positional": positional, "keywords": keywords, "return_shape": SHAPES[case]},
                            "checks": runtime[case]})
    examples.append({"label": "Remove ANSI styling", "plan": {"revision": CLICK_BASE, "anchor": "src/click/termui.py",
                     "intent": "Remove ANSI styling from a string and keep already plain terminal text unchanged.",
                     "positional": 1, "keywords": [], "return_shape": "text"}, "checks": ansi_checks})
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path(".pilot/python-only-transfer"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = (args.pilot / "reuse-reasoning/trials.json").read_bytes()
    cases = []
    for case in json.loads(source)["cases"]:
        key = case["case_id"]
        positional, keywords = CALL_PLANS[key]
        shape = SHAPES.get(key, "any")
        bound = [card for card in case["candidates"] if check_invocation(card["signature"], positional, keywords).compatible]
        decisions = [{"ref": card["ref"], "return_check": check_return_shape(card["signature"], shape)} for card in bound]
        cases.append({"case": key, "before_binding": len(case["candidates"]), "after_binding": len(bound),
                      "after_return_check": sum(card["return_check"] != "mismatch" for card in decisions),
                      "return_shape": shape, "decisions": decisions})
    examples = probe_click(args.pilot / "external-action-plans/click-3847")
    report = {"schema": "reuse-validation-v1", "trials_sha256": sha256(source).hexdigest(),
              "runtime": sys.version.split()[0], "frozen_cases": cases, "examples": examples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: sum(case[key] for case in cases)
                      for key in ("before_binding", "after_binding", "after_return_check")}))
    for example in examples:
        print(example["label"], {ref: result["status"] for ref, result in example["checks"].items()})


if __name__ == "__main__":
    main()
