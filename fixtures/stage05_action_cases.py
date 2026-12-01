"""Fresh same-base Python action pairs and shared acceptance checks."""

import argparse
import ast
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
from platform import python_version
import sys


CONFIG = "src/flask/config.py"
HELPERS = "src/flask/helpers.py"
HEADERS = "httpx/_models.py"
TERMINAL = "src/_pytest/_io/terminalwriter.py"


def endpoint(path: str, name: str) -> dict:
    return {"path": path, "kind": "function", "name": name}


def plan(identifier: str, description: str, path: str, name: str, callee: str = "") -> dict:
    node = endpoint(path, name)
    declarations = [{"change": "add", "node": node}]
    if callee:
        declarations.append({"change": "add", "source": node, "relation": "CALLS", "target": endpoint(path, callee)})
    return {"id": identifier, "description": description, "paths": [path], "declarations": declarations}


TASKS = {
    "flask-pop-namespace": {
        "family": "flask",
        "task": "Add Config.pop_namespace to return the ordinary normalized namespace mapping and remove the original matching keys.",
        "checks": ["Retain exact prefix matching, lowercased trimmed keys, insertion order, and last-value collisions.",
                   "Remove every matched original key and preserve unrelated settings."],
        "alternatives": [
            plan("snapshot-remove", "Compute the normalized result with the existing namespace lookup, then remove the original keys.",
                 CONFIG, "Config.pop_namespace"),
            plan("single-pass", "Collect the normalized result while removing matching keys from a snapshot of original names.",
                 CONFIG, "Config.pop_namespace"),
        ],
    },
    "flask-template-export-default": {
        "family": "flask",
        "task": "Add flask.helpers.get_template_attribute_or to return a fallback when a named template export is absent.",
        "checks": ["Keep strict two-argument lookup behavior, including missing exports raising AttributeError.",
                   "Return existing exports and caller-supplied fallbacks. Propagate failures while loading the template."],
        "alternatives": [
            plan("reuse-attribute-lookup", "Add an optional default to the existing lookup and delegate the new entry point to it.",
                 HELPERS, "get_template_attribute_or", "get_template_attribute"),
            plan("direct-module-lookup", "Leave the strict lookup intact and perform a direct template module attribute lookup in the new entry point.",
                 HELPERS, "get_template_attribute_or"),
        ],
    },
    "httpx-count-header-values": {
        "family": "httpx",
        "task": "Add Headers.count_values to count matching stored HTTP header entries without splitting embedded commas.",
        "checks": ["Match names case-insensitively with the same key and value decoding behavior as get_list.",
                   "Count each duplicate or empty entry once and preserve the original header collection."],
        "alternatives": [
            plan("reuse-list", "Count the existing unsplit list of values for the named header.", HEADERS, "Headers.count_values"),
            plan("count-entries", "Count the matching entries directly with the existing header-key normalization semantics.",
                 HEADERS, "Headers.count_values"),
        ],
    },
    "pytest-terminal-lines": {
        "family": "pytest",
        "task": "Add TerminalWriter.lines to write each string from an iterable as one terminal line, with optional final flush.",
        "checks": ["Support generators and empty iterables, retain body-only markup, and reset the current line width after each line.",
                   "Flush once when requested, including for an empty iterable, and preserve existing line and write behavior."],
        "alternatives": [
            plan("line-delegation", "Call the existing line method for each item and support the optional final flush.",
                 TERMINAL, "TerminalWriter.lines", "TerminalWriter.line"),
            plan("separate-writes", "Use write on the marked text and on the plain newline for each item, with the same optional final flush.",
                 TERMINAL, "TerminalWriter.lines", "TerminalWriter.write"),
        ],
    },
}


def insert_after(contents: str, anchor: str, addition: str) -> str:
    name, _, member = anchor.partition(".")
    tree = ast.parse(contents)
    node = next(item for item in tree.body if getattr(item, "name", "") == name)
    if member:
        node = next(item for item in node.body if getattr(item, "name", "") == member)
    lines = contents.splitlines(keepends=True)
    index = node.end_lineno
    return "".join(lines[:index]) + addition + "".join(lines[index:])


def apply_patch(task_id: str, choice: str, checkout: Path) -> None:
    task = TASKS[task_id]
    first, second = task["alternatives"]
    if choice not in {first["id"], second["id"]}:
        raise ValueError(f"Unknown action for {task_id}: {choice}")
    reuse = choice == first["id"]
    path = checkout / first["paths"][0]
    contents = path.read_text(encoding="utf-8")

    if task_id == "flask-pop-namespace":
        body = """        result = self.get_namespace(namespace)
        for key in tuple(self):
            if key.startswith(namespace):
                del self[key]
        return result
""" if reuse else """        result = {}
        for key in tuple(self):
            if key.startswith(namespace):
                result[key[len(namespace) :].lower()] = self.pop(key)
        return result
"""
        addition = '\n\n    def pop_namespace(self, namespace: str) -> dict[str, t.Any]:\n'
        addition += '        """Remove matching settings and return the normalized namespace."""\n' + body
        contents = insert_after(contents, "Config.get_namespace", addition.rstrip("\n") + "\n")
    elif task_id == "flask-template-export-default":
        if reuse:
            old = "def get_template_attribute(template_name: str, attribute: str) -> t.Any:"
            updated = ("_missing_template_export = object()\n\n\n"
                       "def get_template_attribute(\n"
                       "    template_name: str, attribute: str, *, default: t.Any = _missing_template_export\n"
                       ") -> t.Any:")
            old_return = "    return getattr(current_app.jinja_env.get_template(template_name).module, attribute)"
            updated_return = ("    module = current_app.jinja_env.get_template(template_name).module\n"
                              "    if default is _missing_template_export:\n"
                              "        return getattr(module, attribute)\n"
                              "    return getattr(module, attribute, default)")
            if contents.count(old) != 1 or contents.count(old_return) != 1:
                raise ValueError("The pinned Flask template lookup changed.")
            contents = contents.replace(old, updated).replace(old_return, updated_return)
            body = "    return get_template_attribute(template_name, attribute, default=default)\n"
        else:
            body = ("    module = current_app.jinja_env.get_template(template_name).module\n"
                    "    return getattr(module, attribute, default)\n")
        addition = ("\n\ndef get_template_attribute_or(template_name: str, attribute: str, default: t.Any = None) -> t.Any:\n"
                    '    """Return a named template export or the default when it is absent."""\n' + body)
        contents = insert_after(contents, "get_template_attribute", addition)
    elif task_id == "httpx-count-header-values":
        body = "        return len(self.get_list(key))\n" if reuse else """        encoding = self.encoding
        normalized = key.lower().encode(encoding)
        count = 0
        for _, stored_key, stored_value in self._list:
            if stored_key.lower() == normalized:
                # Preserve the validation behavior of get_list for matching values.
                stored_value.decode(encoding)
                count += 1
        return count
"""
        addition = ('\n\n    def count_values(self, key: str) -> int:\n'
                    '        """Count stored header values without splitting commas."""\n' + body)
        contents = insert_after(contents, "Headers.get_list", addition)
    else:
        sequence_import = "from collections.abc import Sequence\n"
        if contents.count(sequence_import) != 1:
            raise ValueError("The pinned pytest terminal typing imports changed.")
        contents = contents.replace(sequence_import, "from collections.abc import Iterable\n" + sequence_import)
        body = "            self.line(value, **markup)\n" if reuse else ("            self.write(value, **markup)\n"
                                                                         '            self.write("\\n")\n')
        addition = ('\n\n    def lines(self, values: Iterable[str], *, flush: bool = False, **markup: bool) -> None:\n'
                    '        """Write each item as a line, optionally flushing at the end."""\n'
                    '        for value in values:\n' + body + '        if flush:\n            self.flush()\n')
        contents = insert_after(contents, "TerminalWriter.line", addition)
    compile(contents, str(path), "exec")
    path.write_text(contents, encoding="utf-8", newline="\n")


def checked_module(module, source: Path) -> None:
    assert Path(module.__file__).resolve().is_relative_to(source), module.__file__


def raises(expected: type[Exception], call, *args) -> None:
    try:
        call(*args)
    except expected:
        return
    raise AssertionError(f"Expected {expected.__name__}")


def check_config(source: Path, baseline: bool) -> None:
    from flask import config

    checked_module(config, source)
    start = {"PRE_DATA": 1, "Other": None, "PRE_data": 2, "PRE_": 3, "pre_value": 4, "PREFIX": 5}
    cfg = config.Config(".", start)
    expected = {"data": 2, "": 3}
    assert list(cfg.get_namespace("PRE_").items()) == list(expected.items())
    assert cfg == start
    if not baseline:
        assert list(cfg.pop_namespace("PRE_").items()) == list(expected.items())
        assert cfg == {"Other": None, "pre_value": 4, "PREFIX": 5}
        assert cfg.pop_namespace("missing_") == {}
        assert cfg.pop_namespace("") == {"other": None, "pre_value": 4, "prefix": 5}
        assert cfg == {}


def check_template(source: Path, baseline: bool) -> None:
    from flask import Flask, helpers
    from jinja2 import DictLoader, TemplateNotFound

    checked_module(helpers, source)
    app = Flask("stage05-template")
    app.jinja_loader = DictLoader({"demo": "{% set label = 'text' %}{% set zero = 0 %}{% macro greet(name) %}Hi {{ name }}{% endmacro %}",
                                 "broken": "{{ fail() }}"})

    def fail() -> None:
        raise AttributeError("template execution failure")

    app.jinja_env.globals["fail"] = fail
    with app.app_context():
        assert helpers.get_template_attribute("demo", "greet")("Jo") == "Hi Jo"
        raises(AttributeError, helpers.get_template_attribute, "demo", "absent")
        if not baseline:
            fallback = object()
            assert helpers.get_template_attribute_or("demo", "label", fallback) == "text"
            assert helpers.get_template_attribute_or("demo", "zero", fallback) == 0
            assert helpers.get_template_attribute_or("demo", "absent", fallback) is fallback
            assert helpers.get_template_attribute_or("demo", "absent") is None
            raises(TemplateNotFound, helpers.get_template_attribute_or, "unknown-template", "greet", fallback)
            raises(AttributeError, helpers.get_template_attribute_or, "broken", "label", fallback)


def check_headers(source: Path, baseline: bool) -> None:
    import httpx

    checked_module(httpx, source)
    headers = httpx.Headers([(b"X-Tag", b"a,b"), (b"x-TAG", b""), (b"X-Other", b"one")])
    raw = list(headers.raw)
    assert headers.get_list("x-tag") == ["a,b", ""]
    assert headers.get_list("x-tag", split_commas=True) == ["a", "b", ""]
    if not baseline:
        assert headers.count_values("X-TAG") == 2
        assert headers.count_values("x-other") == 1
        assert headers.count_values("absent") == 0
        assert headers.raw == raw
        assert httpx.Headers([(b"X-Tag", b"\xff")]).count_values("X-TAG") == 1
        invalid = httpx.Headers([(b"X-Tag", b"\xff")], encoding="ascii")
        raises(UnicodeDecodeError, invalid.count_values, "X-TAG")


def check_terminal(source: Path, baseline: bool) -> None:
    from _pytest._io import terminalwriter

    checked_module(terminalwriter, source)

    class Capture(StringIO):
        flushes = 0

        def flush(self) -> None:
            self.flushes += 1
            super().flush()

    stream = Capture()
    writer = terminalwriter.TerminalWriter(stream)
    writer.hasmarkup = True
    writer.write("09")
    assert writer.width_of_current_line == 2
    writer.line("hi", bold=True)
    assert stream.getvalue() == "09\x1b[1mhi\x1b[0m\n"
    assert writer.width_of_current_line == 0
    if not baseline:
        writer.write("prefix ")
        writer.lines((value for value in ["first", "", "λ"]), bold=True)
        assert stream.getvalue().endswith("prefix \x1b[1mfirst\x1b[0m\n\n\x1b[1mλ\x1b[0m\n")
        assert writer.width_of_current_line == 0 and stream.flushes == 0
        before = stream.getvalue()
        writer.lines((), flush=True)
        assert stream.flushes == 1 and stream.getvalue() == before
        writer.lines(("last",), flush=True)
        assert stream.flushes == 2 and stream.getvalue().endswith("last\n")


CHECKS = {"flask-pop-namespace": check_config, "flask-template-export-default": check_template,
          "httpx-count-header-values": check_headers, "pytest-terminal-lines": check_terminal}
DEPENDENCIES = {"flask": ("werkzeug", "jinja2", "itsdangerous", "click", "blinker", "markupsafe"),
                "httpx": ("httpcore", "h11", "anyio", "certifi", "idna", "sniffio"),
                "pytest": ("packaging", "pluggy", "iniconfig", "pygments")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    task = TASKS[args.task]
    source = args.checkout.resolve()
    if task["family"] != "httpx":
        source /= "src"
    sys.path.insert(0, str(source))
    CHECKS[args.task](source, args.baseline)
    print(json.dumps({"passed": True, "checks": task["checks"], "python": python_version(),
                      "dependencies": {name: version(name) for name in DEPENDENCIES[task["family"]]}}))


if __name__ == "__main__":
    main()
