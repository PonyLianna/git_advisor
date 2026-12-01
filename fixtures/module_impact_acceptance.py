"""Functional checks shared by the frozen impact plans and the baseline."""

import argparse
from importlib.metadata import version
from io import StringIO
import json
import os
from pathlib import Path
from platform import python_version
import sys
from unittest.mock import patch


def check_origin(module, source: Path) -> None:
    assert Path(module.__file__).resolve().is_relative_to(source)


def httpx_encoders(source: Path) -> list[str]:
    from httpx import _content

    check_origin(_content, source)
    for encode, media in ((_content.encode_text, "text/plain"), (_content.encode_html, "text/html")):
        for text in ("", "caf\u00e9", "<p>\u2603</p>"):
            headers, stream = encode(text)
            payload = text.encode("utf-8")
            assert b"".join(stream) == payload
            assert headers == {"Content-Length": str(len(payload)), "Content-Type": f"{media}; charset=utf-8"}
    return ["Preserve UTF-8 bytes, byte length, and media type for empty and Unicode payloads"]


def pytest_terminal(source: Path) -> list[str]:
    from _pytest._io import terminalwriter

    check_origin(terminalwriter, source)
    text = "caf\u00e9\n\u2603\\"

    class AsciiStream(StringIO):
        flushes = 0

        def write(self, value):
            value.encode("ascii")
            return super().write(value)

        def flush(self):
            self.flushes += 1
            return super().flush()

    normal = StringIO()
    terminalwriter.TerminalWriter(normal).write_raw(text)
    assert normal.getvalue() == text
    target = AsciiStream()
    terminalwriter.TerminalWriter(target).write_raw(text, flush=True)
    assert target.getvalue() == text.encode("unicode-escape").decode("ascii")
    assert target.flushes == 1
    return ["Retain direct text output, exact ASCII fallback, and a single requested flush"]


def flask_prefixed_config(source: Path) -> list[str]:
    from flask import config

    check_origin(config, source)
    values = {"TEST_A": "true", "TEST_TREE__Z": "7", "TEST_TREE__A__B": "[1,2]",
              "TEST_TEXT": "unparsed", "OTHER_TREE": "false"}
    cfg = config.Config(".", {"TREE": {"existing": True}})
    with patch.dict(os.environ, values, clear=True):
        assert cfg.from_prefixed_env("TEST") is True
    assert cfg == {"A": True, "TREE": {"existing": True, "A": {"B": [1, 2]}, "Z": 7}, "TEXT": "unparsed"}
    assert list(cfg["TREE"]) == ["existing", "A", "Z"]
    return ["Preserve sorted load order, shallow assignment, nested mappings, and parse fallback"]


TASKS = {
    "httpx-text-byte-conversion": (".", ("httpcore", "h11", "anyio", "certifi", "idna", "sniffio"), httpx_encoders),
    "pytest-terminal-escape-fallback": ("src", ("packaging", "pluggy", "iniconfig", "pygments"), pytest_terminal),
    "flask-nested-config-assignment": ("src", ("werkzeug", "jinja2", "itsdangerous", "click", "blinker", "markupsafe"), flask_prefixed_config),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(TASKS))
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    relative, dependencies, check = TASKS[args.task]
    source = (args.checkout / relative).resolve()
    sys.path.insert(0, str(source))
    print(json.dumps({"passed": True, "checks": check(source), "python": python_version(),
                      "dependencies": {name: version(name) for name in dependencies}}))
