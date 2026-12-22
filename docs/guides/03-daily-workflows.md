# Daily Workflows

In all examples, `DB` is the path to the SQLite index (`--db repo.sqlite`).

## 1. Before a new feature: what will the change affect?

```bash
python -m git_advisor --db $DB advise "add token expiry validation on login" --llm-context
```

Start with `files[].path`, `blast_radius`, and `confidence_gate`. If `confidence_tier`
is `low` or `speculative`, the agent explicitly reports that there is not enough data:
do not draw safety conclusions from that response.

Need real source lines around matched symbols?

```bash
python -m git_advisor --db $DB advise "..." --llm-context --include-snippets
```

Snippets are trimmed to the token budget (`max_tokens`, default 18000; the viewer slider
covers 500–4000), and secrets such as `sk-...`, `ghp_...`, `Bearer ...`, `AKIA...`, and
private keys are redacted to `[REDACTED]`.

## 2. Before a refactor: structure and sandbox verification

```bash
python -m git_advisor --db $DB optimize-structure --llm-context
python -m git_advisor --db $DB verify-refactor --candidate dead-1 --record
```

`verify-refactor` exports the base commit with `git archive` into a temporary directory,
applies edits, runs selected tests, and rebuilds the graph. The source repository is not
modified. The result is `CERTIFIED_SAFE` or an explicit rejection (`REJECTED_TESTS_FAILED`,
`REJECTED_NEW_CYCLE`, `REJECTED_SYNTAX_ERROR`, `REJECTED_EDIT_ERROR`,
`REJECTED_BREAKING_API` with `--strict-api`).

Structural function-body edits and insertion after a symbol:

```json
[
  {"op": "replace_symbol_body", "path": "pkg/api.py", "name": "public_api", "body": "return x + y  # edited"},
  {"op": "insert_after_symbol", "path": "pkg/api.py", "name": "public_api", "content": "def extra():\n    return 42"}
]
```

Save this to `edits.json` and pass `--edits edits.json`.

## 3. Before committing: the fast gate

```bash
python -m git_advisor --db $DB gate --staged
python -m git_advisor --db $DB gate --staged --strict-api
```

- `PASS` — everything is clean.
- `WARN` — public API breakage, a blast radius above `--threshold`, or high risk.
- `BLOCK` — a new hard import cycle (or API breakage with `--strict-api`).

The gate does not run tests and finishes in fractions of a second. It is also available
via the `git_advisor_gate` MCP tool.

## 4. Which tests to run

```bash
python -m git_advisor --db $DB select-tests --file src/auth/session.py
git-advisor --db $DB select-tests --file src/auth/session.py --output selection.json
```

The response contains a minimal set of test files and a ready-to-run command.
