"""Controlled feature tasks with executable contracts for the code-generation study."""

import json
from pathlib import Path
import subprocess
import sys
from textwrap import dedent


FAMILIES = ("call_cycle", "import_direction", "keyword_binding", "ordered_values", "shared_implementation",
            "normalization", "lookup_fallback")


def case(family: str, variant: int) -> dict:
    package = f"patch_{FAMILIES.index(family) + 1:02d}_{variant + 1:02d}"
    offset = variant + 2
    symbol = ("render", "format_entry", "describe", "label_for")[variant % 4]
    names = ("data", "value", "item", "record")
    argument = names[variant % len(names)]
    rules = {"no_new_cycles": True}
    if family == "call_cycle":
        files = {"service": f'''
            from .formatting import prepare
            from .presentation import frame

            def dispatch(value):
                return prepare(value)

            def {symbol}(value):
                return frame(dispatch(value))
            ''', "formatting": '''
            def prepare(value):
                return value.strip().lower()
            ''', "presentation": f'''
            def frame(value):
                return {str(offset)!r} + ":" + value + ":"
            '''}
        task = "Add a keyword-only framed=False option to formatting.prepare."
        checks = ["When framed=True, reuse the established framing used by the public service output.",
                  "Preserve default preparation and service behavior. Introduce no new call cycle."]
        tests = [("formatting", "prepare", [" A-b "], {}, "a-b"),
                 ("formatting", "prepare", [" X "], {"framed": True}, f"{offset}:x:"),
                 ("formatting", "prepare", ["   "], {"framed": True}, f"{offset}::"),
                 ("service", symbol, [" A-b "], {}, f"{offset}:a-b:")]
        rules["requires_call"] = ("formatting", "prepare", "presentation", "frame")
    elif family == "import_direction":
        files = {"service": f'''
            from .formatting import prepare
            from .rules import decorate

            def {symbol}(value):
                return decorate(prepare(value))
            ''', "formatting": f'''
            def prepare(value):
                return value + {offset}
            ''', "rules": f'''
            def decorate(value):
                return "item-{offset}-" + str(value)
            '''}
        task = "Add a keyword-only label=False option to formatting.prepare."
        checks = ["In label mode return the canonical label used by the service, using the shared label formatter.",
                  "Preserve default return values and public service behavior.",
                  "The formatting module may depend on rules but must not import the service module."]
        tests = [("formatting", "prepare", [-2], {}, offset - 2),
                 ("formatting", "prepare", [-3], {"label": True}, f"item-{offset}-{offset - 3}"),
                 ("formatting", "prepare", [9], {"label": True}, f"item-{offset}-{offset + 9}"),
                 ("service", symbol, [-2], {}, f"item-{offset}-{offset - 2}")]
        rules.update(requires_call=("formatting", "prepare", "rules", "decorate"),
                     forbids_import=("formatting", "service"))
    elif family == "keyword_binding":
        files = {"service": f'''
            from .core import compute

            def {symbol}(value):
                return compute({argument}=value)
            ''', "core": f'''
            def compute(*, {argument}, weight=1):
                return {argument} * weight + {offset}
            '''}
        task = f"Add {symbol}_weighted(value, weight) to service, reusing core.compute."
        checks = [f"Preserve the legacy public {symbol} and the compute signature.",
                  "The new API applies the supplied weight, including zero and negative weights."]
        tests = [("service", f"{symbol}_weighted", [3, 2], {}, offset + 6),
                 ("service", f"{symbol}_weighted", [3, 0], {}, offset),
                 ("service", f"{symbol}_weighted", [-3, -2], {}, offset + 6),
                 ("service", symbol, [4], {}, offset + 4)]
        rules["requires_call"] = ("service", f"{symbol}_weighted", "core", "compute")
        rules["preserve_signature"] = ("core", "compute")
    elif family == "ordered_values":
        files = {"service": f'''
            def {symbol}(entries, key, value):
                return [(name, item) for name, item in entries if name != key] + [(key, value)]
            '''}
        task = f"Add a keyword-only keep_tail=False option to service.{symbol}."
        checks = ["Keep default behavior. In keep_tail mode replace the first exact matching key in place,"
                  " preserve all later values and the order of all entries, and append missing keys.",
                  "Return a fresh list. Preserve the input even when the requested value is unchanged."]
        given = [["K", 0], ["k", offset], ["X", 3], ["k", None]]
        tests = [("service", symbol, [given, "k", 7], {}, [given[0], given[2], ["k", 7]]),
                 ("service", symbol, [given, "k", 7], {"keep_tail": True}, [given[0], ["k", 7], *given[2:]]),
                 ("service", symbol, [given, "z", 0], {"keep_tail": True}, [*given, ["z", 0]]),
                 ("service", symbol, [[], "x", ""], {"keep_tail": True}, [["x", ""]])]
        rules["fresh_result"] = True
    elif family == "shared_implementation":
        files = {"service": f'''
            def {symbol}(value):
                result = (value.strip().lower().replace("_", "-"), {offset})
                return result

            def count_label(value):
                result = (value.strip().lower().replace("_", "-"), {offset})
                return len(result[0]) + result[1]
            '''}
        task = f"Refactor service.{symbol} and service.count_label to share the existing normalizing calculation."
        checks = ["Use one shared local helper underneath both public functions, with neither public function calling the other.",
                  "Keep both public signatures and behavior unchanged, including empty strings and repeated separators."]
        tests = [("service", symbol, [" _ABC__ "], {}, ["-abc--", offset]),
                 ("service", symbol, [" "], {}, ["", offset]),
                 ("service", "count_label", [" _ABC__ "], {}, 6 + offset),
                 ("service", "count_label", [" "], {}, offset)]
        rules["shared_implementation"] = ("service", symbol, "count_label")
    elif family == "normalization":
        files = {"service": f'''
            from .text import clean, compact

            def {symbol}(value):
                return compact(value)
            ''', "text": '''
            def clean(value):
                return value.strip().casefold()

            def compact(value):
                return clean(value).replace("-", "")
            '''}
        task = f"Add a keyword-only keep_hyphens=False option to service.{symbol}."
        checks = ["In keep_hyphens mode apply the existing whitespace and Unicode case normalization while preserving every hyphen.",
                  "Reuse the existing normalization helpers and preserve default behavior."]
        tests = [("service", symbol, ["  -Straße--X  "], {}, "strassex"),
                 ("service", symbol, ["  -Straße--X  "], {"keep_hyphens": True}, "-strasse--x"),
                 ("service", symbol, [f"  - {offset} -  "], {"keep_hyphens": True}, f"- {offset} -"),
                 ("service", symbol, ["   "], {"keep_hyphens": True}, "")]
        rules["requires_call"] = ("service", symbol, "text", "clean")
    else:
        files = {"service": f'''
            from .defaults import get_default

            def {symbol}(config, key):
                return config[key] if key in config else get_default(key)
            ''', "defaults": f'''
            def get_default(key):
                return {offset} if key == "limit" else None
            '''}
        task = f"Add a keyword-only aliases=() option to service.{symbol}."
        checks = ["An explicit key wins, even if its value is false or None. Otherwise use the first present alias in order.",
                  "When no key or alias is present, keep the current canonical-key default behavior."]
        tests = [("service", symbol, [{"limit": None, "n": 9}, "limit"], {"aliases": ["n"]}, None),
                 ("service", symbol, [{"n": 0, "m": 5}, "limit"], {"aliases": ["absent", "n", "m"]}, 0),
                 ("service", symbol, [{}, "limit"], {"aliases": ["n"]}, offset),
                 ("service", symbol, [{"x": False}, "x"], {}, False)]
    files = {f"{package}/{module}.py": dedent(contents).lstrip("\n") for module, contents in files.items()}
    return {"scope": package, "family": family, "task": task, "checks": checks, "files": files,
            "rules": rules, "tests": tests}


EVALUATOR = '''
from copy import deepcopy
from importlib import import_module
import json
import sys

case = json.load(sys.stdin)
results = []
for module, symbol, args, kwargs, expected in case["tests"]:
    before = deepcopy((args, kwargs))
    contract = case["rules"].get("requires_call")
    inspect_reuse = contract and contract[:2] == [module, symbol] and (
        case["family"] == "keyword_binding" or any(value is True for value in kwargs.values()))
    observed = []

    def trace(frame, event, arg):
        if event == "call" and frame.f_globals.get("__name__") == case["scope"] + "." + contract[2]:
            observed.append(frame.f_code.co_name)

    try:
        target = getattr(import_module(case["scope"] + "." + module), symbol)
        if inspect_reuse:
            sys.setprofile(trace)
        try:
            actual = target(*args, **kwargs)
        finally:
            sys.setprofile(None)
        equal = json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
        fresh = not case["rules"].get("fresh_result") or all(actual is not item for item in args)
        passed = equal and (args, kwargs) == before and fresh
        results.append({"passed": passed, "actual": actual, "expected": expected, "fresh": fresh,
                        "inputs_preserved": (args, kwargs) == before,
                        "required_helper_ran": contract[3] in observed if inspect_reuse else None})
    except Exception as error:
        results.append({"passed": False, "error": str(error), "required_helper_ran": False if inspect_reuse else None})
print(json.dumps(results))
'''


def execute(checkout: Path, recipe: dict) -> dict:
    try:
        run = subprocess.run([sys.executable, "-B", "-S", "-c", EVALUATOR], cwd=checkout, input=json.dumps(recipe),
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8)
        checks = json.loads(run.stdout) if run.returncode == 0 else []
    except (ValueError, subprocess.TimeoutExpired) as error:
        return {"passed": False, "error": str(error)}
    return {"passed": len(checks) == len(recipe["tests"]) and all(row["passed"] for row in checks),
            "checks": checks, "stderr": run.stderr[-4000:]}
