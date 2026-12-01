"""Create pinned, local repositories for the v1 walkthrough."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from fixtures.pilot_repo import build
from git_advisor.llm_review import save


def git(path: Path, *arguments: str) -> str:
    environment = os.environ | {"GIT_AUTHOR_NAME": "JEPA Git demo", "GIT_AUTHOR_EMAIL": "demo@example.invalid",
                                "GIT_COMMITTER_NAME": "JEPA Git demo", "GIT_COMMITTER_EMAIL": "demo@example.invalid",
                                "GIT_AUTHOR_DATE": "2025-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2025-01-01T00:00:00Z"}
    return subprocess.run(["git", "-C", str(path), "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", *arguments],
                          env=environment, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def commit_fixture(repository: Path, files: dict[str, str]) -> str:
    repository.mkdir()
    git(repository, "init", "--quiet", "--initial-branch=main")
    for path, contents in files.items():
        destination = repository / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(contents, encoding="utf-8", newline="\n")
    git(repository, "add", "--all")
    git(repository, "commit", "--quiet", "-m", "Pinned release demo base")
    return git(repository, "rev-parse", "HEAD")


def create(destination: Path, example: str) -> dict:
    destination.mkdir(parents=True, exist_ok=False)
    repository = destination / "repository"
    if example == "fastapi":
        base = build(repository)["merge"]
    elif example == "native":
        base = commit_fixture(repository, {
            "include/driver.h": "static inline int sample(void) { return 3; }\n",
            "src/driver.c": "#include <driver.h>\nint activate(void) { return sample(); }\n",
            "src/panel.cpp": "class Panel { public: void refresh() { update(); } void update() {} };\n",
        })
    else:
        base = commit_fixture(repository, {"api.py": "from store import load\n\ndef read():\n    return load()\n",
                                           "store.py": "def load():\n    return 3\n"})
        task = {"id": "reload-helper", "intent": "Expose api.reload(), returning the value from store.load(). Compare "
                "an API wrapper that calls load directly with an API function that delegates to a new storage helper.",
                "acceptance_checks": ["Reload returns three"]}
        save(destination / "task.json", {"base_sha": base, "task": task, "anchor_paths": ["api.py", "store.py"]})
        save(destination / "plans.json", {"base_sha": base, "task": task, "alternatives": [
            {"id": "local", "intent": "Add a public api.reload wrapper that calls the existing store.load helper",
             "anchor": "api.py", "planned_paths": ["api.py"], "focus": "dependency",
             "declarations": [{"change": "add", "node": {"path": "api.py", "kind": "function", "name": "reload"}}]},
            {"id": "shared", "intent": "Add store.reload_value and delegate to it from api.reload",
             "anchor": "store.py", "planned_paths": ["api.py", "store.py"], "focus": "both"},
        ]})
        save(destination / "checks.json", {"checks": [{"name": "Reload returns three", "command":
                                                         ["{python}", "-B", "-c", "import api; assert api.reload() == 3"]}],
                                            "forbid_new_call_cycles": True})
    return {"repository": str(repository.resolve()), "base_sha": base, "example": example}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--example", choices=("python", "fastapi", "native"), default="python")
    args = parser.parse_args()
    print(json.dumps(create(args.output, args.example), indent=2))
