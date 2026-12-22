"""GitHub Issues/PR ingestion, normalization, causal linking, and search."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Iterable
import urllib.error
import urllib.parse
import urllib.request

SCHEMA_VERSION = "issues-v1"
MAX_TITLE_CHARS = 500
MAX_BODY_CHARS = 8000
MAX_FIELD_CHARS = 500
_PATH_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\."
    r"(?:py|pyi|ts|tsx|js|jsx|mjs|cjs|java|kt|kts|cs|cpp|cc|cxx|hpp|hh|c|h|rs|go|rb|php|swift|scala|dart|ex|exs|lua|zig|sh|bash|sql))\b",
    re.IGNORECASE,
)
_SIMPLE_FILE_RE = re.compile(
    r"`([A-Za-z0-9_.-]+\.(?:py|ts|tsx|js|jsx|java|cs|go|rs|c|cpp|h|rb|php|swift|kt))`")
_SYMBOL_REF_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]{1,80})(?:\(\))?`")
_SECRET_PATTERNS = (
    re.compile(r"\b(gh[pousr]_[A-Za-z0-9_]{10,}|github_pat_[A-Za-z0-9_]{10,})\b"),
    re.compile(r"\b(sk-[A-Za-z0-9_-]{12,})\b"),
    re.compile(r"(?i)\b(Authorization\s*:\s*(?:Bearer|token)\s+)([^\s`'\"]+)"),
    re.compile(r"(?i)\b((?:api[_-]?key|token|secret|password)\s*[:=]\s*)([^\s`'\"]+)"),
)
_ISSUE_COLUMNS = (
    "id", "source", "repo", "number", "kind", "title", "body", "state", "author", "labels",
    "created_at", "updated_at", "closed_at", "merged_at", "url", "files", "symbols",
    "payload", "imported_at",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_ts(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        try:
            return datetime.fromtimestamp(int(text), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso_or_none(value: Any) -> str | None:
    parsed = _parse_ts(value)
    if parsed is None:
        return str(value).strip() if value not in (None, "") else None
    return parsed.isoformat().replace("+00:00", "Z")


def redact_secrets(text: str) -> str:
    """Redact common tokens/keys while leaving enough context for retrieval."""
    cleaned = str(text or "")
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 2:
            cleaned = pattern.sub(lambda m: m.group(1) + "[REDACTED]", cleaned)
        else:
            cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def sanitize_issue_text(text: Any, *, limit: int) -> str:
    cleaned = redact_secrets(str(text or ""))
    cleaned = cleaned.replace("\x00", "").strip()
    return cleaned[:limit]


def _normalize_labels(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [sanitize_issue_text(value, limit=80)] if value.strip() else []
    labels: list[str] = []
    if isinstance(value, Iterable):
        for item in value:
            if isinstance(item, dict):
                text = item.get("name") or item.get("title") or ""
            else:
                text = str(item)
            cleaned = sanitize_issue_text(text, limit=80)
            if cleaned and cleaned not in labels:
                labels.append(cleaned)
    return labels


def _normalize_path(path: str) -> str:
    cleaned = str(path).strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip("/")


def extract_references(title: str, body: str, explicit_files: Iterable[str] = (),
                       explicit_symbols: Iterable[str] = ()) -> tuple[list[str], list[str]]:
    text = f"{title or ''}\n{body or ''}"
    files: list[str] = []
    for item in explicit_files or ():
        cleaned = _normalize_path(item)
        if cleaned and cleaned not in files:
            files.append(cleaned)
    for pattern in (_PATH_REF_RE, _SIMPLE_FILE_RE):
        for match in pattern.finditer(text):
            cleaned = _normalize_path(match.group(1))
            if cleaned and cleaned not in files:
                files.append(cleaned)

    symbols: list[str] = []
    for item in explicit_symbols or ():
        cleaned = str(item).strip()
        if cleaned and cleaned not in symbols:
            symbols.append(cleaned)
    for match in _SYMBOL_REF_RE.finditer(text):
        candidate = match.group(1).strip()
        if any(ch.isalpha() for ch in candidate) and not candidate.startswith(("http", "www")):
            if candidate not in symbols:
                symbols.append(candidate)
    return files, symbols


def normalize_issue(record: dict[str, Any], *, source: str = "jsonl", repo: str = "",
                    imported_at: str | None = None) -> dict[str, Any]:
    """Validate and normalize a GitHub API issue/PR or JSONL record."""
    if not isinstance(record, dict):
        raise ValueError("Issue record must be a JSON object.")
    repo_name = str(record.get("repo") or record.get("repository") or repo or "").strip()
    number = record.get("number")
    if number is not None:
        try:
            number = int(number)
        except (TypeError, ValueError):
            number = None
    title = sanitize_issue_text(record.get("title"), limit=MAX_TITLE_CHARS)
    body = sanitize_issue_text(record.get("body"), limit=MAX_BODY_CHARS)
    if not title and not body:
        raise ValueError("Issue record needs a title or body.")

    raw_kind = str(record.get("kind") or "").strip().casefold()
    is_pr = bool(record.get("pull_request") or record.get("is_pr") or record.get("is_pull_request")
                 or raw_kind in {"pr", "pull", "pull_request", "pull-request"})
    kind = "pull_request" if is_pr else "issue"
    pull = record.get("pull_request") if isinstance(record.get("pull_request"), dict) else {}
    merged_at = record.get("merged_at") or pull.get("merged_at")

    raw_id = record.get("id")
    if raw_id not in (None, ""):
        issue_id = str(raw_id)
    elif repo_name and number is not None:
        issue_id = f"{source}:{repo_name}#{number}"
    else:
        digest = sha256(f"{title}\n{body}\n{repo_name}".encode("utf-8")).hexdigest()[:16]
        issue_id = f"{source}:{digest}"

    user = record.get("user") or record.get("author") or ""
    if isinstance(user, dict):
        author = str(user.get("login") or user.get("name") or "")
    else:
        author = str(user or "")
    author = sanitize_issue_text(author, limit=120)
    url = sanitize_issue_text(record.get("url") or record.get("html_url") or record.get("htmlUrl") or "",
                              limit=MAX_FIELD_CHARS)
    explicit_files = record.get("files") or record.get("paths") or ()
    if isinstance(explicit_files, str):
        explicit_files = [explicit_files]
    explicit_symbols = record.get("symbols") or ()
    if isinstance(explicit_symbols, str):
        explicit_symbols = [explicit_symbols]
    files, symbols = extract_references(title, body, explicit_files, explicit_symbols)
    labels = _normalize_labels(record.get("labels"))
    normalized = {
        "id": issue_id,
        "source": str(record.get("source") or source or "jsonl"),
        "repo": repo_name,
        "number": number,
        "kind": kind,
        "title": title,
        "body": body,
        "state": sanitize_issue_text(record.get("state") or "", limit=32).casefold(),
        "author": author,
        "labels": labels,
        "created_at": _iso_or_none(record.get("created_at") or record.get("createdAt")),
        "updated_at": _iso_or_none(record.get("updated_at") or record.get("updatedAt")),
        "closed_at": _iso_or_none(record.get("closed_at") or record.get("closedAt")),
        "merged_at": _iso_or_none(merged_at),
        "url": url,
        "files": files,
        "symbols": symbols,
        "payload": record,
        "imported_at": imported_at or _now_iso(),
    }
    return normalized


def ensure_issues_schema(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS git_advisor_issues (
            id TEXT PRIMARY KEY, source TEXT NOT NULL DEFAULT '', repo TEXT NOT NULL DEFAULT '',
            number INTEGER, kind TEXT NOT NULL DEFAULT 'issue', title TEXT NOT NULL DEFAULT '',
            body TEXT NOT NULL DEFAULT '', state TEXT NOT NULL DEFAULT '', author TEXT NOT NULL DEFAULT '',
            labels TEXT NOT NULL DEFAULT '[]', created_at TEXT, updated_at TEXT, closed_at TEXT,
            merged_at TEXT, url TEXT NOT NULL DEFAULT '', files TEXT NOT NULL DEFAULT '[]',
            symbols TEXT NOT NULL DEFAULT '[]', payload TEXT NOT NULL DEFAULT '{}', imported_at TEXT NOT NULL
        )
    """)
    connection.execute("CREATE INDEX IF NOT EXISTS idx_git_advisor_issues_created ON git_advisor_issues(created_at)")


def _stored_row(record: dict[str, Any]) -> tuple:
    return (
        record["id"], record["source"], record["repo"], record["number"], record["kind"], record["title"],
        record["body"], record["state"], record["author"], json.dumps(record["labels"], separators=(",", ":")),
        record["created_at"], record["updated_at"], record["closed_at"], record["merged_at"], record["url"],
        json.dumps(record["files"], separators=(",", ":")),
        json.dumps(record["symbols"], separators=(",", ":")),
        json.dumps(record["payload"], separators=(",", ":"), sort_keys=True), record["imported_at"],
    )


def _write_records(connection: sqlite3.Connection, records: Iterable[dict[str, Any]]) -> int:
    ensure_issues_schema(connection)
    placeholders = ",".join("?" for _ in _ISSUE_COLUMNS)
    sql = f"INSERT OR REPLACE INTO git_advisor_issues ({','.join(_ISSUE_COLUMNS)}) VALUES ({placeholders})"
    count = 0
    for record in records:
        connection.execute(sql, _stored_row(record))
        count += 1
    connection.commit()
    return count


def import_issues_jsonl(database: Path | str, path: Path | str, *, source: str | None = None) -> dict[str, Any]:
    """Import normalized or GitHub-shaped issue/PR records from a JSONL file."""
    source_path = Path(path)
    if not source_path.is_file():
        raise ValueError(f"Issue JSONL file not found: {source_path}")
    records: list[dict[str, Any]] = []
    skipped = 0
    errors: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(source_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            record = normalize_issue(
                raw,
                source=source or (str(raw.get("source") or "jsonl") if isinstance(raw, dict) else "jsonl"),
            )
        except (json.JSONDecodeError, ValueError) as error:
            skipped += 1
            errors.append({"line": line_number, "error": str(error)})
            continue
        if record["id"] in seen:
            skipped += 1
            errors.append({"line": line_number, "error": "duplicate id in JSONL"})
            continue
        seen.add(record["id"])
        records.append(record)
    target = Path(database)
    target.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(target)) as connection:
        count = _write_records(connection, records)
        total = issue_count(connection)
    return {"schema": SCHEMA_VERSION, "database": str(target.resolve()), "imported": count,
            "skipped": skipped, "errors": errors[:20], "issues_count": total}


def _connection(target: Any) -> tuple[sqlite3.Connection, bool]:
    if isinstance(target, sqlite3.Connection):
        return target, False
    connection = getattr(target, "connection", None)
    if isinstance(connection, sqlite3.Connection):
        return connection, False
    return sqlite3.connect(Path(target)), True


def issue_count(target: Any) -> int:
    connection, close = _connection(target)
    try:
        try:
            return int(connection.execute("SELECT COUNT(*) FROM git_advisor_issues").fetchone()[0])
        except sqlite3.Error:
            return 0
    finally:
        if close:
            connection.close()


def _decode_row(row: sqlite3.Row | tuple) -> dict[str, Any]:
    if hasattr(row, "keys"):
        data = {key: row[key] for key in row.keys()}
    else:
        data = dict(zip(_ISSUE_COLUMNS, row))
    for field, default in (("labels", []), ("files", []), ("symbols", []), ("payload", {})):
        raw = data.get(field)
        try:
            data[field] = json.loads(raw) if isinstance(raw, str) else (raw if raw is not None else default)
        except json.JSONDecodeError:
            data[field] = default
    return data


def all_issues(target: Any, *, limit: int | None = None) -> list[dict[str, Any]]:
    connection, close = _connection(target)
    try:
        try:
            sql = f"SELECT {','.join(_ISSUE_COLUMNS)} FROM git_advisor_issues ORDER BY COALESCE(created_at, '') DESC, id"
            params: tuple = ()
            if limit is not None:
                sql += " LIMIT ?"
                params = (int(limit),)
            return [_decode_row(row) for row in connection.execute(sql, params)]
        except sqlite3.Error:
            return []
    finally:
        if close:
            connection.close()


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9_]{2,}", str(text).casefold())}


def _file_matches(issue_files: Iterable[str], queried_files: Iterable[str]) -> list[str]:
    query = [_normalize_path(item) for item in queried_files if str(item).strip()]
    matched: list[str] = []
    for issue_file in issue_files:
        candidate = _normalize_path(issue_file)
        for wanted in query:
            if candidate == wanted or candidate.endswith("/" + wanted) or wanted.endswith("/" + candidate):
                if wanted not in matched:
                    matched.append(wanted)
                break
    return matched


def _causal_ok(issue: dict[str, Any], before: Any) -> bool:
    if before is None:
        return True
    cutoff = _parse_ts(before)
    created = _parse_ts(issue.get("created_at"))
    if cutoff is None:
        return True
    if created is None:
        return False
    return created <= cutoff


def revision_timestamp(index: Any, revision: str | None = None) -> int | float | None:
    """Return the Unix timestamp of an indexed revision for strict causal filtering."""
    try:
        row = index.find(revision)
        record = json.loads(row["commit_record"])
        value = record.get("timestamp", record.get("author_timestamp"))
        return value if isinstance(value, (int, float)) else None
    except Exception:
        return None


def search_issues(target: Any, query: str = "", *, files: Iterable[str] = (),
                  symbols: Iterable[str] = (), before: Any = None, limit: int = 10,
                  include_closed: bool = True) -> list[dict[str, Any]]:
    """Search indexed issues/PRs, optionally filtered causally and linked to files/symbols."""
    connection, close = _connection(target)
    try:
        try:
            rows = list(connection.execute(
                f"SELECT {','.join(_ISSUE_COLUMNS)} FROM git_advisor_issues ORDER BY COALESCE(created_at, '') DESC, id"))
        except sqlite3.Error:
            return []
    finally:
        if close:
            connection.close()

    query_tokens = _tokens(query)
    wanted_files = tuple(files or ())
    wanted_symbols = {str(item).casefold() for item in (symbols or ()) if str(item).strip()}
    has_criteria = bool(query_tokens or wanted_files or wanted_symbols)
    matches: list[dict[str, Any]] = []
    for row in rows:
        issue = _decode_row(row)
        if issue.get("state") == "closed" and not include_closed:
            pass
        if not _causal_ok(issue, before):
            continue
        linked_files = _file_matches(issue.get("files", []), wanted_files)
        issue_symbols = {str(item).casefold() for item in issue.get("symbols", [])}
        linked_symbols = sorted(wanted_symbols & issue_symbols)
        text_tokens = _tokens(" ".join(str(issue.get(field) or "") for field in ("title", "body"))
                              + " " + " ".join(str(label) for label in issue.get("labels", [])))
        lexical = len(query_tokens & text_tokens)
        score = float(lexical * 2 + len(linked_files) * 6 + len(linked_symbols) * 5)
        if has_criteria and score <= 0:
            continue
        if not has_criteria:
            score = 1.0
        issue["score"] = round(score, 4)
        issue["linked_files"] = linked_files
        issue["linked_symbols"] = linked_symbols
        issue["matched_terms"] = sorted(query_tokens & text_tokens)
        matches.append(issue)
    matches.sort(key=lambda item: (-item["score"], str(item.get("created_at") or ""), item["id"]))
    return matches[: max(0, int(limit))]


def link_issues(target: Any, *, query: str = "", files: Iterable[str] = (),
                symbols: Iterable[str] = (), before: Any = None, revision: str | None = None,
                limit: int = 10) -> list[dict[str, Any]]:
    """Alias for search_issues with optional revision-derived causal cutoff."""
    if revision is not None and before is None and hasattr(target, "find"):
        before = revision_timestamp(target, revision)
    return search_issues(target, query, files=files, symbols=symbols, before=before, limit=limit)


def fetch_github_issues(repo: str, *, state: str = "all", max_pages: int = 10,
                        include_prs: bool = True, token: str | None = None,
                        base_url: str = "https://api.github.com", timeout: float = 30.0,
                        per_page: int = 100, max_retries: int = 3,
                        sleep=time.sleep) -> list[dict[str, Any]]:
    """Fetch issues and pull requests from the GitHub REST API with bounded retries/backoff."""
    slug = str(repo or "").strip().strip("/")
    if slug.count("/") != 1 or any(not part for part in slug.split("/")):
        raise ValueError("GitHub repository must be in OWNER/REPO form.")
    if state not in {"open", "closed", "all"}:
        raise ValueError("GitHub issue state must be open, closed, or all.")
    if max_pages < 1:
        raise ValueError("max_pages must be positive.")
    auth_token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "git-advisor/1.0"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    endpoint = f"{base_url.rstrip('/')}/repos/{slug}/issues"
    results: list[dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        params = urllib.parse.urlencode({"state": state, "per_page": int(per_page), "page": page})
        url = f"{endpoint}?{params}"
        payload = None
        for attempt in range(max_retries + 1):
            try:
                request = urllib.request.Request(url, headers=headers, method="GET")
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as error:
                retryable = error.code == 429 or error.code >= 500 or error.code == 403
                if not retryable or attempt >= max_retries:
                    if error.code == 404:
                        raise ValueError(f"GitHub repository not found: {slug}") from error
                    if error.code in {401, 403}:
                        raise ValueError(f"GitHub API rejected the request ({error.code}); check GITHUB_TOKEN.") from error
                    raise ValueError(f"GitHub API error {error.code}: {error.reason}") from error
                retry_after = error.headers.get("Retry-After") if error.headers else None
                try:
                    delay = float(retry_after) if retry_after is not None else min(30.0, float(2 ** attempt))
                except ValueError:
                    delay = min(30.0, float(2 ** attempt))
                sleep(max(0.0, delay))
            except urllib.error.URLError as error:
                if attempt >= max_retries:
                    raise ValueError(f"GitHub API request failed: {error.reason}") from error
                sleep(min(30.0, float(2 ** attempt)))
        if not isinstance(payload, list):
            raise ValueError("GitHub issues response must be a JSON list.")
        for raw in payload:
            if not isinstance(raw, dict):
                continue
            if not include_prs and raw.get("pull_request"):
                continue
            try:
                results.append(normalize_issue(raw, source="github", repo=slug))
            except ValueError:
                continue
        if len(payload) < per_page:
            break
    return results


def import_github_issues(database: Path | str, repo: str, **fetch_options: Any) -> dict[str, Any]:
    records = fetch_github_issues(repo, **fetch_options)
    target = Path(database)
    target.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(target)) as connection:
        count = _write_records(connection, records)
        total = issue_count(connection)
    return {"schema": SCHEMA_VERSION, "database": str(target.resolve()), "repo": repo,
            "fetched": len(records), "imported": count, "issues_count": total}


__all__ = [
    "SCHEMA_VERSION", "redact_secrets", "normalize_issue", "import_issues_jsonl",
    "fetch_github_issues", "import_github_issues", "issue_count", "all_issues",
    "search_issues", "link_issues", "revision_timestamp", "ensure_issues_schema",
]
