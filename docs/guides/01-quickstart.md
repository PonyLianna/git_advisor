# Quick Start in 3 Minutes

You need Python 3.10+ and Git. `advise` and `optimize-structure` also require `numpy`
(available in the `embeddings` extra).

## 1. Installation

If `pip` is available in your environment:

```bash
pip install -e ".[embeddings,web]"
```

If `pip` is unavailable (common on Windows), use `uv`:

```bash
uv pip install -e ".[embeddings,web]"
```

Verify the installation:

```bash
python -m git_advisor --help
```

## 2. Repository inventory (optional)

`census` takes about a second and shows which files are code, tests, fixtures, or
generated artifacts, and what is worth excluding from the index:

```bash
python -m git_advisor census /path/to/your-repo
```

To write recommended exclusions to `.git-advisor.json` (the file is optional and is
created only with an explicit flag):

```bash
python -m git_advisor census /path/to/your-repo --write-config
```

## 3. Build the index

```bash
python -m git_advisor --db repo.sqlite index /path/to/your-repo --limit 100
```

Without `--db` and without a local `.git-advisor.sqlite`, the index is stored at
`~/.git-advisor/indexes/<slug>-<sha256(realpath)[:12]>.sqlite` (useful if you do not want
to add files to the repository).

## 4. Ask the advisor

```bash
python -m git_advisor --db repo.sqlite advise "fix token refresh expiry on login" --llm-context
```

The response is compact LLM context: ranked files, an estimate of the number of affected
files (`blast radius`), the risk level, and `confidence_tier`. It usually fits within
200–330 tokens.

## 5. Check changes before committing

```bash
python -m git_advisor --db repo.sqlite gate --staged
```

A fast (`< 500 ms`) `PASS | WARN | BLOCK` verdict without running tests: new import
cycles produce `BLOCK`, public API changes produce `WARN` (or `BLOCK` with `--strict-api`),
and a large blast radius produces `WARN`.

Next: [MCP setup](02-mcp-setup.md) or [daily workflows](03-daily-workflows.md).

## 6. Web viewer (`view`)

```bash
python -m git_advisor --db repo.sqlite view
```

The viewer opens on `127.0.0.1` and works without a build step or CDN. The header
contains an index switcher, **Freshness** badges (with a **Re-index** button when the
index is behind), **SCIP / AST only** status, a dark/light theme toggle, and tabs for
product workflows.

Five tabs:

1. **Advise & Impact** — a natural-language request, `path:`, `name:`, and `kind:`
   filters, and budgeted `Include code snippets`; results show `confidence_tier`,
   `confidence_factors`, the `Blast Radius 90% CI` scale, `problem_risk`, ranked files
   (clicking centers the graph and draws `witness_path`), snippets, and a **Copy LLM
   context** button; `dynamic_boundaries` warnings expand at the bottom.
2. **Graph & Topology** — a graph with **God nodes**, **Bridges**, **Cycles**, and
   **Blast radius** overlays, dashed lines for `HEURISTIC` edges, and colors for
   `INHERITS` / `REFERENCES` / `symbol`; above 160 nodes, directories collapse into
   clusters (click or double-click to expand). **Export report** downloads
   `GRAPH_REPORT.md`, and inspector quick actions include **Select tests**, **Show Blast
   Radius**, **Run Gate on file**, and **Copy path:line**.
3. **Audit & Refactor** — `optimize-structure` candidates with Dead code / AST clones /
   Cycles / Misplaced filters, graph highlighting, **Verify in Sandbox** (verdict, graph
   delta, selected tests), and a **Strict API** toggle.
4. **Pre-Commit Gate & Tests** — a `PASS | WARN | BLOCK` traffic light with reason cards
   (`new_cycle`, `breaking_api`, `high_risk`, `blast_radius_exceeded`, `incomplete_walk`),
   a two-axis Upstream/Downstream risk view, and Smart Test Selector with selection
   reasons and **Copy test command**.
5. **Corpus & Setup** — `census` (code/test/fixture/generated shares and a language
   table), recommended exclusions with **Apply .git-advisor.json**, SCIP hints, and an
   MCP setup wizard for Antigravity, Codex, Cursor, and Hermes (ready-to-use
   JSON/TOML/YAML snippets and a CLI command with a Copy button).

Keyboard shortcuts: `/` — node search, `1–5` — tabs, `F` — fit, `Esc` — reset focus.
In `--read-only` mode, mutating buttons and routes (`connect`, `verify-refactor`, `gate`,
`exclude`, `reindex`, index switching) are hidden and return 404/403 on the server.
