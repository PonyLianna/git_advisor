"""Common acceptance checks for the fresh paired LLM tasks."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from platform import python_version
import sys

FLASK_DEPENDENCIES = ("werkzeug", "jinja2", "itsdangerous", "click", "blinker", "markupsafe")
HTTPX_DEPENDENCIES = ("httpcore", "h11", "anyio", "certifi", "idna", "sniffio")
PYTEST_DEPENDENCIES = ("packaging", "pluggy", "iniconfig", "pygments")


def checked_location(module, source: Path) -> None:
    assert Path(module.__file__).resolve().is_relative_to(source)


def namespace_keys(source: Path, baseline: bool) -> list[str]:
    from flask import Config
    from flask import config

    checked_location(config, source)
    cfg = Config(".", {"APP_A": 1, "OTHER": 2, "APP_b": 3, "APP_B": 4, "APP_": 5})
    assert cfg.get_namespace("APP_") == {"a": 1, "b": 4, "": 5}
    assert list(cfg.get_namespace("APP_", False, False)) == ["APP_A", "APP_b", "APP_B", "APP_"]
    assert cfg.get_namespace("MISSING_") == {}
    assert hasattr(cfg, "namespace_keys") != baseline
    if not baseline:
        for prefix in ("APP_", "MISSING_", ""):
            for lowercase in (False, True):
                for trim in (False, True):
                    assert cfg.namespace_keys(prefix, lowercase=lowercase, trim_namespace=trim) == list(
                        cfg.get_namespace(prefix, lowercase, trim))
    return ["Preserve prefix matching, key case, trimming, insertion order and collisions",
            "Keep the existing get_namespace behavior"]


def without_keys(source: Path, baseline: bool) -> list[str]:
    import httpx

    checked_location(httpx, source)
    params = httpx.QueryParams([("a", "1"), ("a", "2"), ("b", ""), ("3", "4"), ("c", "3")])
    assert params.remove("a").multi_items() == [("b", ""), ("3", "4"), ("c", "3")]
    assert params.remove(3).get_list("3") == []
    assert hasattr(params, "without") != baseline
    if not baseline:
        assert params.without("a", "c", "missing", "a").multi_items() == [("b", ""), ("3", "4")]
        assert params.without("b", 3).multi_items() == [("a", "1"), ("a", "2"), ("c", "3")]
        assert params.without().multi_items() == params.multi_items()
        assert params.without() is not params
    assert params.multi_items() == [("a", "1"), ("a", "2"), ("b", ""), ("3", "4"), ("c", "3")]
    return ["Preserve ordering, repeated values and the original object", "Handle absent and repeated keys while preserving single-key remove"]


def own_marks(source: Path, baseline: bool) -> list[str]:
    from _pytest.mark import structures

    checked_location(structures, source)
    mark = structures.MARK_GEN

    class Parent:
        pytestmark = mark.parent

    class Other:
        pytestmark = [mark.other_a, mark.other_b]

    class Child(Parent, Other):
        pytestmark = [mark.first, mark.second]

    def names(marks):
        return [mark.name for mark in marks]

    assert [names(group) for group in structures.get_mro_mark_groups(Child)] == [
        ["first", "second"], ["parent"], ["other_a", "other_b"], [],
    ]
    assert names(structures.get_unpacked_marks(Child)) == ["other_a", "other_b", "parent", "first", "second"]
    assert names(structures.get_unpacked_marks(Child, consider_mro=False)) == ["first", "second"]
    assert names(structures.get_unpacked_marks(Child())) == ["first", "second"]
    assert structures.get_unpacked_marks(object()) == []
    return ["Preserve hierarchical and direct-only mark order", "Keep non-class mark lookup and the empty case"]


TASKS = {
    "flask-namespace-keys": ("src", FLASK_DEPENDENCIES, namespace_keys),
    "httpx-remove-parameters": (".", HTTPX_DEPENDENCIES, without_keys),
    "pytest-own-mark-lookup": ("src", PYTEST_DEPENDENCIES, own_marks),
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
