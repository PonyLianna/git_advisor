"""Shared functional acceptance checks for the JEPA disagreement cohort."""

import argparse
from decimal import Decimal
from importlib.metadata import version
import inspect
from io import StringIO
import json
from pathlib import Path
from platform import python_version
import sys


def check_location(module, source: Path) -> None:
    assert Path(module.__file__).resolve().is_relative_to(source)


def load_raw(source: Path, baseline: bool) -> list[str]:
    from flask import Flask
    from flask import json as codec
    from flask.json.provider import DefaultJSONProvider

    check_location(codec, source)
    assert codec.load(StringIO('{"n": 3}'), parse_int=str) == {"n": "3"}

    class TrackingProvider(DefaultJSONProvider):
        def load(self, fp, **kwargs):
            return ("file", fp.read(), kwargs)

        def loads(self, value, **kwargs):
            return ("text", value, kwargs)

    app = Flask("load-raw")
    app.json = TrackingProvider(app)
    with app.app_context():
        assert codec.load(StringIO("data"), mode="file") == ("file", "data", {"mode": "file"})
        if not baseline:
            assert codec.load(b'{"n": 3}', mode="raw") == ("text", b'{"n": 3}', {"mode": "raw"})
    if not baseline:
        for payload in ('{"n": 3}', b'{"n": 3}'):
            assert codec.load(payload, parse_int=str) == {"n": "3"}
    return ["Keep file-backed decoding and the provider's file method", "Decode strings and bytes with matching keyword behavior"]


def dump_without_file(source: Path, baseline: bool) -> list[str]:
    from flask import Flask
    from flask import json as codec
    from flask.json.provider import DefaultJSONProvider

    check_location(codec, source)
    obj = {"amount": Decimal("2.5"), "name": "example"}
    file = StringIO()
    assert codec.dump(obj, file, sort_keys=True) is None
    assert json.loads(file.getvalue()) == {"amount": "2.5", "name": "example"}

    class TrackingProvider(DefaultJSONProvider):
        def dump(self, value, fp, **kwargs):
            fp.write(f"file:{kwargs['tag']}")

        def dumps(self, value, **kwargs):
            return f"text:{kwargs['tag']}"

    app = Flask("dump-to-text")
    app.json = TrackingProvider(app)
    with app.app_context():
        file = StringIO()
        assert codec.dump(obj, file, tag="file") is None and file.getvalue() == "file:file"
        if not baseline:
            assert codec.dump(obj, None, tag="data") == "text:data"
    if not baseline:
        assert codec.dump(obj, None, sort_keys=True, separators=(",", ":")) == '{"amount":"2.5","name":"example"}'
    return ["Preserve writing and provider-specific file dispatch", "Match string serialization with keyword arguments and Decimal encoding"]


def stream_compiled(source: Path, baseline: bool) -> list[str]:
    import flask

    check_location(flask, source)
    app = flask.Flask("stream-compiled")
    app.context_processor(lambda: {"prefix": "context"})
    with app.test_request_context():
        compiled = app.jinja_env.from_string("{{ prefix }} {{ value }}")
        assert "".join(flask.stream_template(compiled, value="<v>")) == "context &lt;v&gt;"
        assert "".join(flask.stream_template_string("{{ prefix }} {{ value }}", value="<v>")) == "context &lt;v&gt;"
        if not baseline:
            stream = flask.stream_template_string(compiled, value="<v>")
            assert iter(stream) is stream and "".join(stream) == "context &lt;v&gt;"
    return ["Compile strings through the app's environment", "Stream a precompiled template with context processors and escaping"]


def keep_query_tail(source: Path, baseline: bool) -> list[str]:
    import httpx

    check_location(httpx, source)
    original = [("key", "old"), ("key", "second"), ("key", ""), ("Key", "upper")]
    params = httpx.QueryParams(original)
    assert params.set("key", "new").multi_items() == [("key", "new"), ("Key", "upper")]
    assert ("keep_tail" in inspect.signature(params.set).parameters) != baseline
    if not baseline:
        assert params.set("key", None, keep_tail=True).multi_items() == [("key", ""), *original[1:]]
        assert params.set("extra", 7, keep_tail=True).multi_items() == [*original, ("extra", "7")]
    assert params.multi_items() == original
    return ["Preserve the existing default, key order, case sensitivity and source params", "Retain later values and handle absent keys"]


def limit_query_values(source: Path, baseline: bool) -> list[str]:
    import httpx

    check_location(httpx, source)
    params = httpx.QueryParams("a=1&a=2&a=3&b=four")
    assert params.get_list("a") == ["1", "2", "3"]
    assert ("limit" in inspect.signature(params.get_list).parameters) != baseline
    copy = params.get_list("a")
    if not baseline:
        assert params.get_list("a", limit=0) == []
        assert params.get_list("a", limit=2) == ["1", "2"]
        assert params.get_list("a", limit=-1) == ["1", "2"]
        assert params.get_list("missing", limit=2) == []
        copy = params.get_list("a", limit=None)
    copy.append("new")
    assert params.get_list("a") == ["1", "2", "3"]
    return ["Preserve order, missing-key handling and independence of returned lists", "Use Python slice semantics for limits"]


def line_ending(source: Path, baseline: bool) -> list[str]:
    from _pytest._io import terminalwriter

    check_location(terminalwriter, source)
    target = StringIO()
    writer = terminalwriter.TerminalWriter(target)
    writer.hasmarkup = True
    assert ("end" in inspect.signature(writer.line).parameters) != baseline
    writer.line("start")
    assert target.getvalue() == "start\n" and writer.width_of_current_line == 0
    if not baseline:
        writer.line("body", end=".", bold=True)
        writer.line("last", end="")
        assert target.getvalue() == "start\n" + writer.markup("body", bold=True) + ".last"
        assert writer.width_of_current_line == len("body.last")
        writer.line(end="\n")
        assert writer.width_of_current_line == 0
    return ["Default line terminator remains a newline", "Custom and empty endings preserve cursor state and do not receive markup"]


FLASK = ("werkzeug", "jinja2", "itsdangerous", "click", "blinker", "markupsafe")
HTTPX = ("httpcore", "h11", "anyio", "certifi", "idna", "sniffio")
TASKS = {
    "flask-json-load-text": ("src", FLASK, load_raw),
    "flask-json-dump-without-file": ("src", FLASK, dump_without_file),
    "flask-stream-compiled-template": ("src", FLASK, stream_compiled),
    "httpx-preserve-query-values": (".", HTTPX, keep_query_tail),
    "httpx-limit-query-values": (".", HTTPX, limit_query_values),
    "pytest-terminal-line-ending": ("src", ("packaging", "pluggy", "iniconfig", "pygments"), line_ending),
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
