from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess


COMMIT_MARKERS = {"✨": "feat", "🐛": "fix", "♻": "refactor", "🎨": "style",
                  "📝": "docs", "✅": "test", "⚡": "perf", "⬆": "deps"}


def decode(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class Commit:
    sha: str
    tree: str
    parents: list[str]
    author_timestamp: int
    timestamp: int
    subject: str
    action: str | None
    reverts: str | None = None
    fixes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FileChange:
    status: str
    path: str
    previous_path: str | None = None


@dataclass(frozen=True)
class TreeEntry:
    oid: str
    kind: str


def supports_syntax(path: str) -> bool:
    return path.endswith((".py", ".ts", ".tsx")) and not path.endswith(".d.ts")


class Repository:
    def __init__(self, path: Path, *, allow_lazy_fetch: bool = True):
        self.path = path.resolve()
        self.env = None if allow_lazy_fetch else os.environ | {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}
        self.git_dir = decode(self.run("rev-parse", "--absolute-git-dir")).strip()
        self.shallow = self.run("rev-parse", "--is-shallow-repository").strip() == b"true"

    def run(self, *args: str, data: bytes | None = None) -> bytes:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(self.path), *args],
            input=data, capture_output=True, check=False, env=self.env,
        )
        if result.returncode:
            raise ValueError(decode(result.stderr).strip() or f"Git {args[0]} failed")
        return result.stdout

    def resolve(self, ref: str) -> str:
        return decode(self.run("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")).strip()

    def history(self, tip: str, start: str | None = None, limit: int | None = None) -> list[str]:
        args = ["rev-list", "--first-parent", "--reverse"]
        if limit is not None:
            args.append(f"--max-count={limit}")
        commits = decode(self.run(*args, tip)).splitlines()
        if start is not None:
            if start not in commits:
                raise ValueError("The starting revision must be on the tip's first-parent history.")
            commits = commits[commits.index(start):]
        return commits

    def commit(self, sha: str) -> Commit:
        header, _, body = decode(self.run("cat-file", "commit", sha)).partition("\n\n")
        fields: dict[str, list[str]] = {}
        for line in header.splitlines():
            key, _, value = line.partition(" ")
            fields.setdefault(key, []).append(value)
        subject = next((line.strip() for line in body.splitlines() if line.strip()), "")
        action = re.match(r"^([a-z][\w-]*)(?:\([^)]*\))?!?:\s", subject)
        reverted = re.search(r"^This reverts commit ([a-f0-9]{40}|[a-f0-9]{64})\.", body, re.MULTILINE)
        fixes = tuple(dict.fromkeys(re.findall(r"^Fixes:\s+([a-f0-9]{7,64})\b", body, re.MULTILINE | re.IGNORECASE)))
        return Commit(
            sha, fields["tree"][0], fields.get("parent", []),
            int(fields["author"][0].rsplit(" ", 2)[-2]),
            int(fields["committer"][0].rsplit(" ", 2)[-2]),
            subject, action.group(1) if action else COMMIT_MARKERS.get(subject[:1]),
            reverted[1] if reverted else None, fixes,
        )

    def files(self, sha: str, prefixes: tuple[str, ...]) -> dict[str, TreeEntry]:
        kinds = {b"100644": "file", b"100755": "file", b"120000": "symlink", b"160000": "submodule"}
        files = {}
        for entry in self.run("ls-tree", "-r", "-z", "--full-tree", sha).split(b"\0"):
            if not entry:
                continue
            info, name = entry.split(b"\t", 1)
            mode, _, oid = info.split()
            path = decode(name)
            in_scope = not prefixes or any(path == p or path.startswith(p + "/") for p in prefixes)
            if mode in kinds and in_scope:
                files[path] = TreeEntry(decode(oid), kinds[mode])
        return files

    def changes(self, commit: Commit, parent_available: bool) -> list[FileChange]:
        args = ["diff-tree", "-r", "-z", "--no-commit-id", "--name-status", "-M", "--no-ext-diff"]
        if parent_available:
            args.extend((commit.parents[0], commit.sha))
        elif not commit.parents:
            args.extend(("--root", commit.sha))
        else:
            return []
        fields = iter(decode(self.run(*args)).rstrip("\0").split("\0"))
        changes = []
        for status in fields:
            if not status:
                break
            path = next(fields)
            if status.startswith(("R", "C")):
                changes.append(FileChange(status, next(fields), path))
            else:
                changes.append(FileChange(status, path))
        return changes

    def blobs(self, oids: list[str]) -> dict[str, bytes]:
        if not oids:
            return {}
        data = self.run("cat-file", "--batch", data=("\n".join(oids) + "\n").encode("ascii"))
        blobs = {}
        start = 0
        for oid in oids:
            end = data.index(b"\n", start)
            header = decode(data[start:end]).split()
            if len(header) != 3 or header[:2] != [oid, "blob"]:
                raise ValueError(f"Could not read Git blob {oid}.")
            start = end + 1
            end = start + int(header[2])
            blobs[oid] = data[start:end]
            start = end + 1
        return blobs

    def blob_sizes(self, oids: list[str]) -> dict[str, int]:
        if not oids:
            return {}
        data = ("\n".join(oids) + "\n").encode("ascii")
        rows = decode(self.run("cat-file", "--batch-check", data=data)).splitlines()
        result = {}
        for row in rows:
            fields = row.split()
            if len(fields) == 3 and fields[1] == "blob":
                result[fields[0]] = int(fields[2])
        return result
