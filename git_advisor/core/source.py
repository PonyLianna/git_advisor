from contextlib import closing, contextmanager
from hashlib import sha256
import os
from pathlib import Path
import re
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.request import url2pathname

from git_advisor.core.documents import SCHEMA as DOCUMENT_SCHEMA, capture, read as read_documents
from git_advisor.core.git import Repository, decode
from git_advisor.core.index import Index, write_index
from git_advisor.core.reuse_catalog import read_catalog, scan_catalog


PROTOCOLS = {"file", "git", "http", "https", "ssh"}
SCP_ADDRESS = re.compile(r"(?:[\w.-]+@)?(?:[\w.-]+|\[[\da-fA-F:]+\]):\S.*")


def file_uri_path(source: str) -> str | None:
    """Native filesystem path for a file:// URI, or None if the source is not one.

    A Windows file URI carries its drive letter inside the path, so `urlsplit("file:///C:/x").path` is "/C:/x" and
    handing that shape to git fails with "does not appear to be a git repository". `url2pathname` drops the leading
    slash on Windows and leaves POSIX paths untouched.
    """
    if not source.strip().lower().startswith("file://"):
        return None
    return url2pathname(urlsplit(source).path)


def is_remote(source: str) -> bool:
    if file_uri_path(source) is not None:
        return False
    if re.match(r"^[a-zA-Z]:", source) or Path(source).expanduser().exists():
        return False
    if "://" in source:
        if urlsplit(source).scheme not in PROTOCOLS:
            raise ValueError("Use a local repository path or a Git URL with HTTPS, SSH, HTTP, Git, or file transport.")
        return True
    if re.match(r"^[\w.+-]+::", source):
        raise ValueError("Custom Git transports are unsupported.")
    return bool(SCP_ADDRESS.fullmatch(source))


def display_source(source: str) -> str:
    if "://" not in source:
        return source
    parts = urlsplit(source)
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


def source_path_filters(paths: list[str]) -> tuple[str, ...]:
    normalized = {path.replace("\\", "/").strip("/") for path in paths}
    return () if normalized & {"", "."} else tuple(sorted(normalized))


@contextmanager
def open_source(source: str, ref: str, depth: int | None):
    source = source.strip()
    if not source:
        raise ValueError("Enter a repository path or Git URL.")
    local_uri = file_uri_path(source)
    if local_uri is not None:
        # name is what the caller typed, not the converted path: the viewer echoes it back as the index source
        yield Repository(Path(local_uri).expanduser()), ref, None, source
        return
    if not is_remote(source):
        yield Repository(Path(source).expanduser()), ref, None, None
        return

    if ref.startswith(("-", "+")) or ":" in ref:
        raise ValueError("Use a branch, tag, full commit SHA, or HEAD as the remote ref.")

    name = display_source(source)
    env = os.environ | {"GIT_TERMINAL_PROMPT": "0", "GIT_ALLOW_PROTOCOL": ":".join(sorted(PROTOCOLS))}

    def run(*args: str) -> None:
        result = subprocess.run(
            ["git", *args], capture_output=True, check=False, env=env,
        )
        if result.returncode:
            error = decode(result.stderr).strip().replace(source, name)
            if "://" in source:
                parts = urlsplit(source)
                if parts.username is not None and "@" in parts.netloc:
                    credentials = parts.netloc.rsplit("@", 1)[0]
                    error = error.replace(credentials + "@", "")
                    if parts.password:
                        error = error.replace(unquote(parts.password), "[redacted]")
            raise ValueError(error or "Git could not access the requested repository or ref.")

    run("check-ref-format", "--allow-onelevel", ref)
    with TemporaryDirectory(prefix="git-advisor-repository-") as directory:
        run("init", "--bare", "--quiet", directory)
        options = [f"--depth={depth}"] if depth is not None else []
        run("-C", directory, "-c", "credential.interactive=never", "fetch", "--no-tags",
            "--no-auto-maintenance", *options, "--", source, ref)
        key = sha256(name.encode("utf-8")).hexdigest()
        yield Repository(Path(directory)), "FETCH_HEAD", f"remote:{key}", name


def index_source(database: Path, source: str, ref: str, start: str | None,
                 limit: int | None, prefixes: tuple[str, ...], *,
                 excludes: tuple[str, ...] = (), scip: Path | None = None,
                 allow_scip_downgrade: bool = False) -> dict:
    with open_source(source, ref, limit + 1 if limit is not None else None) as (repo, target, key, name):
        return write_index(database, repo, target, start, limit, prefixes, source_key=key, source_name=name,
                           excludes=excludes, scip=scip, allow_scip_downgrade=allow_scip_downgrade)


def reuse_catalog(index: Index, sha: str, settings: dict) -> dict:
    catalog = read_catalog(index.connection, sha)
    if catalog is not None:
        return catalog
    source = settings.get("source_name", settings.get("git_dir"))
    if not source or is_remote(source):
        raise ValueError("No callable catalog for this revision. Connect a local clone or index this commit as the tip.")
    local = file_uri_path(source) or source
    return scan_catalog(Repository(Path(local), allow_lazy_fetch=False), sha, tuple(settings.get("paths", [])))


def cache_documents(database: Path, revision: str | None) -> dict:
    uri = database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("BEGIN")
        index = Index(connection)
        sha = index.find(revision)["sha"]
        existing = read_documents(connection, sha)
        if existing is not None:
            return {"revision": sha, "documents": len(existing)}
        source = index.description()["source"]
    if not source:
        raise ValueError("Reconnect the repository to read the files from this revision.")
    with open_source(source, sha, 1) as (repo, target, _, _):
        if repo.resolve(target) != sha:
            raise ValueError("The repository returned a different revision.")
        with closing(sqlite3.connect(database)) as connection:
            connection.executescript(DOCUMENT_SCHEMA)
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                index = Index(connection)
                index.find(sha)
                if index.description()["source"] != source:
                    raise ValueError("The indexed repository changed while loading documents.")
                count = capture(connection, repo, sha)
    return {"revision": sha, "documents": count}
