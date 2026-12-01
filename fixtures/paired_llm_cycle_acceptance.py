"""Shared functional checks for both alternatives of each call-cycle test."""

import argparse
from functools import partial
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
from platform import python_version
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


def checked_location(module, source: Path) -> None:
    assert Path(module.__file__).resolve().is_relative_to(source)


def config_mode(source: Path, baseline: bool) -> list[str]:
    from flask import config

    checked_location(config, source)
    assert ("envvar" in inspect.signature(config.Config.from_pyfile).parameters) != baseline
    with TemporaryDirectory() as directory, patch.dict(os.environ):
        root = Path(directory)
        (root / "base.py").write_text("COUNT = 7\nignored = 1\n", encoding="utf-8")
        os.environ["PLAN_TEST_CONFIG"] = "base.py"
        os.environ["PLAN_TEST_CONFIG_MISSING"] = "missing.py"
        os.environ.pop("PLAN_TEST_UNSET", None)
        cfg = config.Config(directory)
        assert cfg.from_pyfile("base.py") is True and cfg == {"COUNT": 7}
        cfg.clear()
        assert cfg.from_envvar("PLAN_TEST_CONFIG") is True and cfg == {"COUNT": 7}
        assert cfg.from_envvar("PLAN_TEST_UNSET", silent=True) is False
        if not baseline:
            cfg.clear()
            assert cfg.from_pyfile("PLAN_TEST_CONFIG", envvar=True) is True and cfg == {"COUNT": 7}
            assert cfg.from_pyfile("PLAN_TEST_UNSET", silent=True, envvar=True) is False
            assert cfg.from_pyfile("PLAN_TEST_CONFIG_MISSING", silent=True, envvar=True) is False
            try:
                cfg.from_pyfile("PLAN_TEST_UNSET", envvar=True)
            except RuntimeError as error:
                assert "PLAN_TEST_UNSET" in str(error)
            else:
                raise AssertionError("Expected the existing unset-variable error.")
    return ["Load the same uppercase config from a normal file and an environment variable",
            "Preserve missing environment variable and missing file handling"]


def copy_param(source: Path, baseline: bool) -> list[str]:
    import httpx

    checked_location(httpx, source)
    assert ("remove_param" in inspect.signature(httpx.URL.copy_with).parameters) != baseline
    url = httpx.URL("https://example.test/a?keep=1&drop=a&drop=b&keep=2")
    assert url.copy_remove_param("drop").params.multi_items() == [("keep", "1"), ("keep", "2")]
    assert url.copy_with(path="/b").params == url.params
    if not baseline:
        copy = url.copy_with(remove_param="drop", path="/b")
        assert copy.path == "/b" and copy.params.multi_items() == [("keep", "1"), ("keep", "2")]
        assert url.copy_with(remove_param="missing").params == url.params
        assert url.params.get_list("drop") == ["a", "b"]
        for extra in ({"query": b"x=1"}, {"params": {"x": "1"}}):
            try:
                url.copy_with(remove_param="drop", **extra)
            except TypeError:
                pass
            else:
                raise AssertionError("Explicit query values must conflict with removal mode.")
    return ["Remove repeated matching values and preserve remaining order and original URL",
            "Allow a simultaneous path edit and reject explicit query or params in removal mode"]


def location_basename(source: Path, baseline: bool) -> list[str]:
    from _pytest import compat

    checked_location(compat, source)
    assert ("basename_only" in inspect.signature(compat.getlocation).parameters) != baseline

    def sample():
        pass

    file, line = Path(__file__).resolve(), sample.__code__.co_firstlineno
    wrapped = partial(sample)
    assert compat.getlocation(wrapped) == f"{file}:{line}"
    assert compat.getlocation(wrapped, file.parent.parent) == f"{file.parent.name}{os.sep}{file.name}:{line}"
    if not baseline:
        assert compat.getlocation(wrapped, basename_only=True) == f"{file.name}:{line}"
        assert compat.getlocation(wrapped, file.parent.parent, basename_only=True) == f"{file.name}:{line}"
        assert compat.getlocation(wrapped, basename_only=False) == f"{file}:{line}"
    return ["Preserve the unwrapped callable and first line number", "Preserve absolute and relative paths and honor basename precedence"]


TASKS = {
    "flask-env-config-mode": ("src", ("werkzeug", "jinja2", "itsdangerous", "click", "blinker", "markupsafe"), config_mode),
    "httpx-url-copy-param": (".", ("httpcore", "h11", "anyio", "certifi", "idna", "sniffio"), copy_param),
    "pytest-location-basename": ("src", ("packaging", "pluggy", "iniconfig", "pygments"), location_basename),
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
