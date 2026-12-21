"""Action labels, file roles, and similarity for the change-direction model (product core)."""

from __future__ import annotations

from math import sqrt
from pathlib import PurePosixPath
import re

ACTION_TAGS = {"feat", "fix", "refactor", "docs", "test", "perf", "build", "ci", "style", "deps", "chore", "revert"}
VERBS = {"feat": "add|introduce|implement|support|enable", "fix": "fix|correct|repair|prevent",
         "refactor": "refactor|move|rename|split|simplify|reorganize", "test": "test", "docs": "document"}
HALF_LIFE = 50
MIN_SUPPORT = 3


def action_tag(commit: dict) -> tuple[str, str]:
    tag = commit.get("action")
    if tag in ACTION_TAGS:
        return tag, "commit_tag"
    subject = commit["subject"].strip()
    if subject.casefold().startswith("revert "):
        return "revert", "subject_verb"
    subject = subject.rsplit(": ", 1)[-1].casefold()
    for action, verbs in VERBS.items():
        if re.match(rf"(?:{verbs})\b", subject):
            return action, "subject_verb"
    return "unlabeled", "unknown"


def role(path: PurePosixPath) -> str:
    parts = [part.casefold() for part in path.parts]
    stem = path.stem.casefold()
    if any(part in {"test", "tests", "__tests__", "selftests"} for part in parts[:-1]) or stem.startswith("test_") or stem.endswith("_test"):
        return "test"
    if any(part in {"docs", "documentation"} for part in parts[:-1]) or stem in {"readme", "changelog"} or path.suffix in {".md", ".rst", ".adoc"}:
        return "documentation"
    if parts[-1] in {"makefile", "kconfig", "cmakelists.txt", "dockerfile"} or path.suffix in {".toml", ".yaml", ".yml", ".ini", ".cmake"}:
        return "configuration"
    return "file"


def length(vector: dict) -> float:
    return sqrt(sum(value * value for value in vector.values()))


def similarity(left: dict, right: dict) -> float | None:
    size = length(left) * length(right)
    return max(-1.0, min(1.0, sum(value * right.get(key, 0) for key, value in left.items()) / size)) if size else None
