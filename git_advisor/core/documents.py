from pathlib import PurePosixPath
import sqlite3

from git_advisor.core.git import Repository, TreeEntry, decode
from git_advisor.domain.notebook import MAX_NOTEBOOK_BYTES, is_notebook_path, notebook_markdown


DOCUMENT_SUFFIXES = {".md", ".markdown", ".mdx", ".rst", ".adoc", ".txt", ".ipynb"}
DOCUMENT_NAMES = {"readme", "changelog", "contributing", "architecture", "design"}
MAX_BLOB_BYTES = 512 * 1024
MAX_TEXT_CHARS = 32_000
SCHEMA = """
CREATE TABLE IF NOT EXISTS git_advisor_document_blobs (
    oid TEXT PRIMARY KEY, body TEXT
);
CREATE TABLE IF NOT EXISTS git_advisor_document_paths (
    sha TEXT NOT NULL, path TEXT NOT NULL, oid TEXT NOT NULL,
    PRIMARY KEY (sha, path)
);
CREATE TABLE IF NOT EXISTS git_advisor_document_scans (
    sha TEXT PRIMARY KEY
);
"""


def is_document(path: str) -> bool:
    parts = PurePosixPath(path)
    return parts.suffix.lower() in DOCUMENT_SUFFIXES or parts.name.lower() in DOCUMENT_NAMES


def capture(connection: sqlite3.Connection, repo: Repository, sha: str,
            files: dict[str, TreeEntry] | None = None) -> int:
    if connection.execute("SELECT 1 FROM git_advisor_document_scans WHERE sha = ?", (sha,)).fetchone():
        return connection.execute("SELECT COUNT(*) FROM git_advisor_document_paths WHERE sha = ?", (sha,)).fetchone()[0]
    tree = repo.files(sha, ()) if files is None else files
    paths = {path: entry.oid for path, entry in tree.items() if entry.kind == "file" and is_document(path)}
    stored = {row[0] for row in connection.execute("SELECT oid FROM git_advisor_document_blobs")}
    missing = sorted(set(paths.values()) - stored)
    notebook_oids = {oid for path, oid in paths.items() if is_notebook_path(path)}
    sizes = repo.blob_sizes(missing)
    readable = [
        oid for oid in missing
        if sizes.get(oid, MAX_BLOB_BYTES + 1)
        <= (MAX_NOTEBOOK_BYTES if oid in notebook_oids else MAX_BLOB_BYTES)
    ]
    for offset in range(0, len(readable), 16):
        blobs = repo.blobs(readable[offset:offset + 16])
        rows = []
        for oid, data in blobs.items():
            if oid in notebook_oids:
                body = notebook_markdown(data)[:MAX_TEXT_CHARS]
            else:
                body = None if b"\0" in data else decode(data)[:MAX_TEXT_CHARS]
            rows.append((oid, body))
        connection.executemany("INSERT INTO git_advisor_document_blobs VALUES (?, ?)", rows)
    connection.executemany("INSERT OR IGNORE INTO git_advisor_document_blobs VALUES (?, NULL)", [(oid,) for oid in missing])
    connection.executemany("INSERT INTO git_advisor_document_paths VALUES (?, ?, ?)", [(sha, path, oid) for path, oid in paths.items()])
    connection.execute("INSERT INTO git_advisor_document_scans VALUES (?)", (sha,))
    return len(paths)


def read(connection: sqlite3.Connection, sha: str) -> dict[str, str | None] | None:
    present = connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'git_advisor_document_scans'").fetchone()
    if not present or not connection.execute("SELECT 1 FROM git_advisor_document_scans WHERE sha = ?", (sha,)).fetchone():
        return None
    return dict(connection.execute(
        "SELECT p.path, b.body FROM git_advisor_document_paths p JOIN git_advisor_document_blobs b ON b.oid = p.oid "
        "WHERE p.sha = ? ORDER BY p.path", (sha,),
    ))
