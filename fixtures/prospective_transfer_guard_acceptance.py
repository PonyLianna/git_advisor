"""Exercise each task on its pinned base and both implementations."""

import argparse
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path
from platform import python_version
import sys
from unittest.mock import patch

FLASK_DEPENDENCIES = ("werkzeug", "jinja2", "itsdangerous", "click", "blinker", "markupsafe")
HTTPX_DEPENDENCIES = ("httpcore", "h11", "anyio", "certifi", "idna", "sniffio")
PYTEST_DEPENDENCIES = ("packaging", "pluggy", "iniconfig", "pygments")


def checked_location(module, source: Path) -> None:
    assert Path(module.__file__).resolve().is_relative_to(source)


def check_templates(source: Path) -> list[str]:
    import flask
    from flask import Flask, before_render_template, render_template, stream_template, template_rendered
    from jinja2 import DictLoader

    checked_location(flask, source)
    app = Flask("paired-templates")
    app.jinja_loader = DictLoader({"greeting.html": "Hello {{ name }} from {{ place }}"})

    @app.context_processor
    def context():
        return {"name": "processor", "place": "the context"}

    events = []

    def record_before(sender, template, context):
        events.append(("before", template.name, context["name"], context["place"]))

    def record_after(sender, template, context):
        events.append(("after", template.name, context["name"], context["place"]))

    with (app.test_request_context(), before_render_template.connected_to(record_before, app),
          template_rendered.connected_to(record_after, app)):
        before = ("before", "greeting.html", "reader", "the context")
        after = ("after", *before[1:])
        assert render_template(["missing.html", "greeting.html"], name="reader") == "Hello reader from the context"
        assert events == [before, after]

        events.clear()
        stream = stream_template("greeting.html", name="reader")
        assert events == [before]
        first = next(stream)
        assert events == [before]
        assert first + "".join(stream) == "Hello reader from the context"
        assert events == [before, after]

    return ["Template fallback list and context precedence", "Before-render notification and stream completion timing"]


def check_environment_flags(source: Path) -> list[str]:
    from flask import helpers

    checked_location(helpers, source)
    with patch.dict(os.environ):
        for name in ("FLASK_DEBUG", "FLASK_SKIP_DOTENV"):
            os.environ.pop(name, None)
        assert helpers.get_debug_flag() is False
        assert helpers.get_load_dotenv() is True
        assert helpers.get_load_dotenv(default=False) is False
        for value in ("", "0", "FaLSe", "NO", "1", "YeS", " false "):
            os.environ["FLASK_DEBUG"] = os.environ["FLASK_SKIP_DOTENV"] = value
            truth = bool(value) and value.lower() not in {"0", "false", "no"}
            assert helpers.get_debug_flag() is truth
            for default in (True, False):
                expected = not truth if value else default
                assert helpers.get_load_dotenv(default=default) is expected

    return ["Absent and empty flags", "Case-insensitive values and preserved whitespace behavior", "Both dotenv defaults"]


def check_buffered_encoders(source: Path) -> list[str]:
    import httpx
    from httpx._content import ByteStream, encode_html, encode_json, encode_text

    checked_location(httpx, source)
    word = "caf\u00e9"
    for encoder, media_type in ((encode_text, "text/plain"), (encode_html, "text/html")):
        for text in ("", word):
            expected = text.encode("utf-8")
            headers, stream = encoder(text)
            assert list(headers.items()) == [("Content-Length", str(len(expected))),
                                              ("Content-Type", f"{media_type}; charset=utf-8")]
            assert isinstance(stream, ByteStream)
            assert b"".join(stream) == expected
    body = f'{{"label":"{word}"}}'.encode("utf-8")
    response = httpx.Response(200, json={"label": word})
    assert response.content == body and response.json() == {"label": word}
    assert response.headers["content-length"] == str(len(body))
    assert response.headers["content-type"] == "application/json"
    try:
        encode_json({"value": float("nan")})
    except ValueError:
        pass
    else:
        raise AssertionError("Non-finite JSON numbers must raise ValueError.")

    return ["UTF-8 text and HTML including empty bodies", "JSON response bytes, headers and serialization errors"]


def check_argument_filtering(source: Path) -> list[str]:
    from _pytest import compat
    from _pytest.outcomes import Failed

    checked_location(compat, source)

    def mixed(pos_only, /, required, defaulted=1, *args, required_kw, defaulted_kw=2, **kwargs):
        pass

    class Cases:
        def method(self, required, *, key=1):
            pass

        @staticmethod
        def static(required, *, key=1):
            pass

    def decorated(mock, fixture):
        pass

    assert compat.getfuncargnames(mixed) == ("required", "required_kw")
    assert compat.get_default_arg_names(mixed) == ("defaulted", "defaulted_kw")
    assert compat.getfuncargnames(Cases.method, cls=Cases) == ("required",)
    assert compat.getfuncargnames(Cases().method, cls=Cases) == ("required",)
    assert compat.getfuncargnames(Cases.static, cls=Cases) == ("required",)
    assert compat.getfuncargnames(patch("os.getcwd")(decorated), name="decorated") == ("fixture",)
    assert compat.getfuncargnames(partial(mixed, 0, required=1), name="mixed") == ("required_kw",)
    try:
        compat.getfuncargnames(object(), name="invalid")
    except Failed as error:
        assert "Could not determine arguments" in str(error)
    else:
        raise AssertionError("An invalid callable must fail with pytest's collection message.")

    return ["Positional-only, variadic, and keyword argument handling", "Bound and static methods, mocks, partials, and error handling"]


TASKS = {
    "flask-template-signals": ("src", FLASK_DEPENDENCIES, check_templates),
    "flask-environment-flags": ("src", FLASK_DEPENDENCIES, check_environment_flags),
    "httpx-buffered-encoders": (".", HTTPX_DEPENDENCIES, check_buffered_encoders),
    "pytest-argument-filtering": ("src", PYTEST_DEPENDENCIES, check_argument_filtering),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(TASKS))
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--baseline", action="store_true", help="Use the same checks on the base revision.")
    options = parser.parse_args()
    relative_source, dependencies, check = TASKS[options.task]
    source = (options.checkout / relative_source).resolve()
    sys.path.insert(0, str(source))
    print(json.dumps({"passed": True, "checks": check(source), "python": python_version(),
                      "dependencies": {name: version(name) for name in dependencies}}))
