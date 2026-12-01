"""Run the same functional checks on a pinned base and on each alternative."""

import argparse
from decimal import Decimal
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
from platform import python_version
import sys


DEPENDENCIES = {"flask": ("werkzeug", "jinja2", "itsdangerous", "click", "blinker", "markupsafe"),
                "httpx": ("httpcore", "h11", "anyio", "certifi", "idna", "sniffio")}


def checked_location(package, source: Path) -> None:
    if not Path(package.__file__).resolve().is_relative_to(source):
        raise ValueError("Acceptance must import the isolated source checkout.")


def check_flask(source: Path) -> dict:
    from flask import Flask, current_app, jsonify
    import flask.json as facade
    from flask.json.provider import DefaultJSONProvider

    checked_location(facade, source)
    assert not current_app
    assert json.loads(facade.dumps({"amount": Decimal("2.50")})) == {"amount": "2.50"}
    fp = StringIO()
    facade.dump(Decimal("2.50"), fp, default=lambda value: "custom")
    assert json.loads(fp.getvalue()) == "custom"
    assert facade.load(StringIO("42"), parse_int=str) == "42"
    assert facade.loads(b"42", parse_int=str) == "42"

    class Provider(DefaultJSONProvider):
        def __bool__(self):
            return False

        def dumps(self, obj, **kwargs):
            return f"custom:{kwargs['suffix']}" if "suffix" in kwargs else super().dumps(obj, **kwargs)

        def dump(self, obj, fp, **kwargs):
            fp.write(self.dumps(obj, **kwargs))

        def loads(self, data, **kwargs):
            return (data, kwargs["suffix"]) if "suffix" in kwargs else super().loads(data, **kwargs)

        def load(self, fp, **kwargs):
            return self.loads(fp.read(), **kwargs)

    app = Flask("prospective-residual")
    app.json = Provider(app)
    with app.app_context():
        assert facade.dumps(42, suffix="a") == "custom:a"
        fp = StringIO()
        facade.dump(42, fp, suffix="b")
        assert fp.getvalue() == "custom:b"
        assert facade.loads("42", suffix="c") == ("42", "c")
        assert facade.load(StringIO("42"), suffix="d") == ("42", "d")
        assert jsonify(amount=42).get_json() == {"amount": 42}
    assert facade.loads("42") == 42
    return {"feature_present": True, "checks": ["Fallback and keyword forwarding", "Falsey custom application provider",
                                                  "JSON response and context restoration"]}


def check_httpx(source: Path, baseline: bool) -> dict:
    import httpx
    from httpx._utils import to_bytes, to_bytes_or_str, to_str

    checked_location(httpx, source)
    text = "caf\u00e9"
    utf8 = text.encode()
    latin1 = text.encode("latin-1")
    assert to_bytes_or_str(text, "") == text
    assert to_bytes_or_str(text, b"") == utf8
    assert to_bytes(text, "latin-1") == latin1
    assert to_bytes(latin1, "nonexistent-codec") is latin1
    assert to_str(latin1, "latin-1") == text
    assert httpx.Headers({"example": text}, encoding="latin-1").raw == [(b"example", latin1)]

    try:
        encoded = to_bytes_or_str(text, b"", encoding="latin-1")
    except TypeError as error:
        if not baseline or "unexpected keyword argument 'encoding'" not in str(error):
            raise
        return {"feature_present": False, "checks": ["Existing conversion and header behavior passed", "Expected missing feature"]}
    assert not baseline, "The declared feature must be new at the pinned base."
    assert encoded == latin1
    assert to_bytes_or_str(text, "", encoding="nonexistent-codec") == text
    try:
        to_bytes_or_str(text, b"", encoding="nonexistent-codec")
    except LookupError:
        pass
    else:
        raise AssertionError("The byte branch must surface an unknown codec.")
    return {"feature_present": True, "checks": ["Default conversion and header behavior", "Explicit encoding and pass-through",
                                                  "Unknown codec remains an error in the byte branch"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=tuple(DEPENDENCIES))
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--baseline", action="store_true")
    options = parser.parse_args()
    source = (options.checkout / "src" if options.family == "flask" else options.checkout).resolve()
    sys.path.insert(0, str(source))
    result = check_flask(source) if options.family == "flask" else check_httpx(source, options.baseline)
    print(json.dumps(result | {"passed": True, "python": python_version(),
          "dependencies": {name: version(name) for name in DEPENDENCIES[options.family]}}))
