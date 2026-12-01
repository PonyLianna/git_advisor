"""Common functional checks for the paired residual JEPA evaluation."""

import argparse
from importlib.metadata import version
import inspect
import json
from pathlib import Path
from platform import python_version
import sys


def check_location(module, source: Path) -> None:
    assert Path(module.__file__).resolve().is_relative_to(source)


def blueprint_ancestors(source, baseline):
    from flask import helpers

    check_location(helpers, source)
    collect = helpers._split_blueprint_path
    assert collect("outer.middle.inside") == ["outer.middle.inside", "outer.middle", "outer"]
    assert collect("a..b") == ["a..b", "a.", "a"]
    assert collect("") == [""]
    count = sys.getrecursionlimit() + 50
    deep = ".".join(["x"] * count)
    if baseline:
        try:
            collect(deep)
        except RecursionError:
            pass
        else:
            raise AssertionError("The pinned base is expected to use recursive expansion.")
    else:
        actual = collect(deep)
        assert len(actual) == count and actual[0] == deep and actual[-1] == "x"
    return ["Preserve order, empty input, and empty components", "Support names deeper than the recursion limit"]


def literal_templates(source, baseline):
    import flask
    from flask.templating import Environment

    check_location(flask, source)
    compiled = []

    class TrackingEnvironment(Environment):
        def from_string(self, template_source, *args, **kwargs):
            compiled.append(template_source)
            return super().from_string(template_source, *args, **kwargs)

    class App(flask.Flask):
        jinja_environment = TrackingEnvironment

    template = "<b>{{ value }}</b>"
    app = App("paired-jepa")
    with app.test_request_context():
        assert flask.render_template_string(template, value="<x>") == "<b>&lt;x&gt;</b>"
        stream = flask.stream_template_string(template, value="stream")
        assert "".join(stream) == "<b>stream</b>"
    assert compiled == [template, template]
    return ["Use the configured Jinja environment once in both entry points", "Preserve escaping, context and streaming output"]


def query_prefix(source, baseline):
    import httpx

    check_location(httpx, source)
    params = httpx.QueryParams("app=1&app=2&Apple=upper&apply=3&other=4")
    assert list(params.keys()) == ["app", "Apple", "apply", "other"]
    assert hasattr(params, "keys_with_prefix") != baseline
    if not baseline:
        assert params.keys_with_prefix("app") == ["app", "apply"]
        assert params.keys_with_prefix("App") == ["Apple"]
        assert params.keys_with_prefix("") == list(params.keys())
        assert params.keys_with_prefix("absent") == []
    assert params.get_list("app") == ["1", "2"]
    return ["Preserve insertion order and case sensitivity", "Return unique keys and handle empty or unmatched prefixes"]


def ascii_backslashes(source, baseline):
    from _pytest import compat

    check_location(compat, source)
    escape = compat.ascii_escaped
    assert escape(b"\\x80\x80\t") == r"\x80\x80\t"
    assert escape("\\u2603\u2603") == r"\\u2603\u2603"
    assert ("escape_byte_backslashes" in inspect.signature(escape).parameters) != baseline
    if not baseline:
        assert escape(b"\\x80\x80\t", escape_byte_backslashes=True) == r"\\x80\x80\t"
        assert escape(b"\\x80", escape_byte_backslashes=False) == r"\x80"
        assert escape("\\u2603\u2603", escape_byte_backslashes=True) == escape("\\u2603\u2603")
    return ["Distinguish literal byte backslashes from generated escapes when requested", "Preserve default bytes and all str output"]


FLASK = ("werkzeug", "jinja2", "itsdangerous", "click", "blinker", "markupsafe")
TASKS = {
    "flask-blueprint-iteration": ("src", FLASK, blueprint_ancestors),
    "flask-template-compilation": ("src", FLASK, literal_templates),
    "httpx-query-key-prefix": (".", ("httpcore", "h11", "anyio", "certifi", "idna", "sniffio"), query_prefix),
    "pytest-byte-backslashes": ("src", ("packaging", "pluggy", "iniconfig", "pygments"), ascii_backslashes),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(TASKS))
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--baseline", action="store_true")
    opts = parser.parse_args()
    relative, dependencies, check = TASKS[opts.task]
    source = (opts.checkout / relative).resolve()
    sys.path.insert(0, str(source))
    print(json.dumps({"passed": True, "checks": check(source, opts.baseline), "python": python_version(),
                      "dependencies": {name: version(name) for name in dependencies}}))
