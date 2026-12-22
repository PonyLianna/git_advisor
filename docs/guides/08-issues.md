# Indexing GitHub Issues and Pull Requests

`git_advisor` can store GitHub issues and pull requests in the same SQLite index as
the repository graph. Relevant issue/PR context is then included in `advise` packets
and compact LLM context, with strict causal filtering: only issues created before the
indexed revision timestamp are used for historical advice.

## Import from JSONL

```bash
python -m git_advisor --db repo.sqlite issues-import issues.jsonl
```

Each JSONL line is a GitHub-shaped issue or pull request object (`title`, `body`,
`number`, `labels`, `created_at`, optional `pull_request` marker, `files`, `symbols`).
The importer normalizes fields, extracts repository path and backticked symbol
references, redacts secret-like tokens, truncates oversized fields, and skips invalid
or duplicate records. `import-issues` is an alias of `issues-import`.

## Fetch from GitHub

```bash
export GITHUB_TOKEN=ghp_...            # or GH_TOKEN
python -m git_advisor --db repo.sqlite issues-fetch owner/repo --state all --max-pages 10
```

`fetch-issues` is an alias. The fetcher uses paginated GitHub REST API calls, handles
rate limits (`429`/`403`) and transient server errors with bounded exponential backoff,
supports `--no-prs` to skip pull requests, and stores both issue and PR kinds (the
GitHub `pull_request` field determines the kind).

## Linking and search

The Python API lives in `git_advisor/core/issues.py`:

- `import_issues_jsonl(database, path)` — ingest a JSONL file.
- `fetch_github_issues(repo, ...)` and `import_github_issues(database, repo, ...)` — fetch/normalize/persist.
- `search_issues(target, query, files=..., symbols=..., before=..., limit=...)` — lexical + file/symbol linking with causal cutoff.
- `link_issues(target, ..., revision=...)` — revision-aware alias used by `advise`.

Issues count is exposed in the viewer/API `/api/index` payload as `issues_count` and in
the MCP `git_advisor_list_indexes` response. The SQL table is `git_advisor_issues`
(created automatically by `write_index` and the ORM schema).
