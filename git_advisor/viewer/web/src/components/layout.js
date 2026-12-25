/** Static app shell: header, tabs, sidebar, workspace panels, inspector. */
export function mountShell(root) {
  root.innerHTML = `
  <div class="shell">
    <header class="app-bar">
      <button class="button small drawer-toggle" id="sidebar-toggle" type="button" aria-label="Toggle history sidebar">☰</button>
      <a class="brand" href="/">◈ git-advisor</a>
      <div class="source-label"><span id="source-dot" class="dot"></span><span id="source-name" class="source-name">No repository connected</span></div>
      <select id="index-select" aria-label="Switch index" title="Switch indexed repository" style="max-width:220px"></select>
      <button id="freshness-badge" class="badge" type="button" title="Index freshness">Freshness: —</button>
      <button id="reindex-button" class="button small" type="button" hidden>Re-index</button>
      <span id="scip-badge" class="badge" title="Graph edge source coverage">AST only</span>
      <button id="theme-toggle" class="button small" type="button" title="Toggle theme">☀</button>
      <button id="export-report" class="button small" type="button" title="Download GRAPH_REPORT.md">Export report</button>
      <button id="connect-toggle" class="button small primary" type="button">Connect</button>
      <button class="button small drawer-toggle" id="inspector-toggle" type="button" aria-label="Toggle inspector">Inspector</button>
    </header>
    <nav class="tabs" id="tabs" role="tablist" aria-label="Workspace views">
      <button class="tab active" role="tab" data-tab="overview" aria-selected="true">1 Overview</button>
      <button class="tab" role="tab" data-tab="advise" aria-selected="false">2 Advise</button>
      <button class="tab" role="tab" data-tab="graph" aria-selected="false">3 Graph</button>
      <button class="tab" role="tab" data-tab="audit" aria-selected="false">4 Audit &amp; Refactor</button>
      <button class="tab" role="tab" data-tab="gate" aria-selected="false">5 Gate &amp; Tests</button>
      <button class="tab" role="tab" data-tab="corpus" aria-selected="false">6 Corpus &amp; MCP</button>
      <span class="muted" style="margin-left:auto;white-space:nowrap">/ search · 1–6 tabs · F fit · Esc reset</span>
    </nav>
    <main class="workspace">
      <aside class="sidebar" id="sidebar" aria-label="Commit history">
        <section id="connection" hidden>
          <h2>Connect repository</h2>
          <form id="connect-form">
            <label for="repository">Repository path or URL</label>
            <input id="repository" required placeholder="C:\\Projects\\app or https://…" autocomplete="off">
            <div class="form-row">
              <div><label for="ref">Git ref</label><input id="ref" value="HEAD" autocomplete="off"></div>
              <div><label for="limit">Revisions</label><input id="limit" type="number" min="1" value="30"></div>
            </div>
            <label for="paths">Include paths (optional)</label>
            <input id="paths" placeholder="backend, frontend/src" autocomplete="off">
            <label for="connect-scip">SCIP index file (optional)</label>
            <input id="connect-scip" placeholder="index.scip" autocomplete="off">
            <button class="button primary" style="margin-top:8px;width:100%" id="connect-submit" type="submit">Index repository</button>
          </form>
          <p id="connection-status" class="status"></p>
        </section>
        <div class="panel-heading row"><h2>Commit history</h2><span id="revision-count" class="badge">0</span></div>
        <ol class="timeline" id="timeline"></ol>
        <div class="empty" id="history-empty">Connect a repository to browse its revisions.</div>
      </aside>
      <section class="content">
        <section id="panel-overview" class="panel">
          <div><h1>Architecture Health Overview</h1><p class="muted">Repository health at a glance: graph coverage, cycles, freshness, OOD geometry, and quick actions.</p></div>
          <div id="overview-kpis" class="metric-grid"></div>
          <div class="toolbar">
            <button class="button primary" id="overview-gate" type="button">Run Gate</button>
            <button class="button" id="overview-explore" type="button">Explore Symbol</button>
            <button class="button" id="overview-audit" type="button">Run Audit</button>
          </div>
          <div class="card" id="overview-ood"></div>
          <div class="map-grid">
            <div class="chart-wrap"><canvas id="overview-drift-chart" aria-label="Embedding drift overview"></canvas></div>
            <div class="chart-wrap"><canvas id="overview-edge-chart" aria-label="Edge source shares"></canvas></div>
          </div>
        </section>

        <section id="panel-advise" class="panel" hidden>
          <div><h1>Advise &amp; Impact</h1><p class="muted">Forecast affected files, risk, and blast radius; witness paths highlight on the graph.</p></div>
          <form id="advise-form">
            <label for="advise-intent">Planned change or issue</label>
            <textarea id="advise-intent" rows="3" placeholder="fix token refresh expiry on login" required></textarea>
            <div class="form-row" style="margin-top:8px">
              <div><label for="advise-scope">Scope</label><input id="advise-scope" value="."></div>
              <div><label for="advise-top">Top K</label><input id="advise-top" type="number" min="1" max="20" value="5"></div>
              <div><label class="row"><input id="advise-snippets" type="checkbox" style="width:auto"> Include snippets</label></div>
              <div id="advise-budget-wrap"><label for="advise-max-tokens">Budget tokens: <output id="advise-max-tokens-out">2000</output></label><input id="advise-max-tokens" type="range" min="500" max="4000" step="100" value="2000"></div>
            </div>
            <div class="toolbar" style="margin-top:8px">
              <button class="button primary" id="advise-run" type="submit">Run advise</button>
              <button class="button" id="copy-llm-context" type="button" disabled>Copy LLM context</button>
            </div>
          </form>
          <p id="advise-status" class="status"></p>
          <div id="advise-ood" class="card"></div>
          <div id="advise-cross-repo" class="card"></div>
          <div id="advise-result" class="result-stack"></div>
        </section>

        <section id="panel-graph" class="panel" hidden>
          <div class="row">
            <div class="grow"><h1>Repository graph</h1><p id="cmd-subject" class="muted">Select a repository and commit to explore.</p></div>
            <div class="row">
              <button class="button small" id="history-prev" type="button" title="Older commit">◀ Prev</button>
              <button class="button small" id="history-next" type="button" title="Newer commit">Next ▶</button>
              <code id="cmd-sha" hidden></code>
            </div>
          </div>
          <div class="toolbar">
            <div class="search-wrap">
              <input id="node-search" type="search" placeholder="Search files, classes, functions…" autocomplete="off">
              <div id="node-search-results" class="search-dropdown" hidden></div>
            </div>
            <select id="graph-mode" style="max-width:140px">
              <option value="files" selected>Files</option>
              <option value="symbols">Symbols</option>
              <option value="modules">Modules</option>
            </select>
            <select id="graph-layout" style="max-width:210px" title="2D layout mode">
              <option value="hierarchy" selected>Hierarchy (Dagre)</option>
              <option value="subsystems">Subsystems (Compound Boxes)</option>
              <option value="radial">Radial Focus</option>
            </select>
            <select id="edge-filter" style="max-width:160px"><option value="">All edges</option></select>
            <select id="compare-select" style="max-width:210px" title="Compare graph against an earlier commit"><option value="">Diff vs parent</option></select>
            <label class="row"><input id="show-changes" type="checkbox" style="width:auto" checked> Diff</label>
            <label class="row"><input id="diff-only" type="checkbox" style="width:auto"> Diff only</label>
            <label class="row"><input id="overlay-gods" type="checkbox" style="width:auto"> God nodes</label>
            <label class="row"><input id="overlay-bridges" type="checkbox" style="width:auto"> Bridges</label>
            <label class="row"><input id="overlay-cycles" type="checkbox" style="width:auto"> Cycles</label>
            <label class="row"><input id="overlay-blast" type="checkbox" style="width:auto"> Blast</label>
          </div>
          <div class="diff-bar" id="graph-diff-bar" hidden></div>
          <div class="graph-nav" id="graph-nav">
            <button class="button small" id="graph-back" type="button" disabled title="Previous view (Alt+Left / Backspace)">← Back</button>
            <button class="button small" id="graph-up" type="button" disabled title="Go up one layer">↑ Up a layer</button>
            <nav class="breadcrumbs" id="graph-breadcrumbs" aria-label="Graph layer path"></nav>
          </div>
          <div class="graph-stage" id="graph-stage"><div class="cy" id="graph-cy"></div>
            <div class="graph-controls">
              <div class="dim-toggle" role="group" aria-label="Graph dimension">
                <button class="button small" id="graph-dim-2d" type="button">2D</button>
                <button class="button small primary" id="graph-dim-3d" type="button">3D</button>
              </div>
              <button class="button small" id="graph-spin" type="button" title="Toggle 3D auto-orbit">Spin</button>
              <button class="button small" id="graph-expand" type="button" title="Expand clusters">Expand</button>
              <button class="button small" id="graph-collapse" type="button" title="Collapse clusters">Collapse</button>
              <button class="button small" id="graph-reset-camera" type="button" title="Reset 3D camera">Reset Camera</button>
              <button class="button small" id="graph-fit" type="button">Fit</button>
              <button class="button small" id="graph-center" type="button">Center</button>
              <button class="button small" id="graph-relayout" type="button">Relayout</button>
              <button class="button small" id="graph-zoom-out" type="button">−</button>
              <button class="button small" id="graph-zoom-in" type="button">+</button>
            </div>
          </div>
          <div class="row"><span id="graph-count" class="muted"></span><button id="clear-focus" class="button small" type="button" hidden>Clear focus</button><span class="grow"></span></div>
          <div class="legend">
            <span><i class="swatch" style="background:#45c98a"></i>Added</span>
            <span><i class="swatch" style="background:#e8b54a"></i>Changed</span>
            <span><i class="swatch dashed" style="border-color:#ff6b78"></i>Removed</span>
            <span>SCIP: solid thick</span><span>AST: solid thin</span><span>HEURISTIC: dashed</span>
            <span id="graph-notebook-legend"><i class="swatch" style="background:#e0a458"></i>Notebook (◈)</span>
            <span id="graph-layer-legend">3D layers: module → router → file → class → orm/table → function/symbol</span>
          </div>
          <details id="graph-diff-details" class="card" hidden>
            <summary>Commit graph changes</summary>
            <div id="graph-diff-list"></div>
          </details>
          <div class="map-grid">
            <div class="chart-wrap"><canvas id="embedding-map-chart" aria-label="Embedding map 2D PCA trajectory"></canvas></div>
            <div class="chart-wrap"><canvas id="drift-chart" aria-label="Structural drift per commit"></canvas></div>
            <div class="chart-wrap short"><canvas id="edge-coverage-chart" aria-label="Edge source coverage"></canvas></div>
          </div>
        </section>

        <section id="panel-audit" class="panel" hidden>
          <div><h1>Audit &amp; Refactor</h1><p class="muted">AST clones, dead code, misplaced files, cycles, and sandboxed verification.</p></div>
          <div class="toolbar">
            <button class="button small filter-chip" type="button" data-kind="all">All</button>
            <button class="button small filter-chip" type="button" data-kind="dead_symbol">Dead code</button>
            <button class="button small filter-chip" type="button" data-kind="duplicate_symbol">AST clones</button>
            <button class="button small filter-chip" type="button" data-kind="cycle">Cycles</button>
            <button class="button small filter-chip" type="button" data-kind="misplaced_file">Misplaced</button>
          </div>
          <div class="form-row">
            <div><label for="audit-scope">Scope</label><input id="audit-scope" value="."></div>
            <div><label for="audit-limit">Limit</label><input id="audit-limit" type="number" min="1" max="30" value="10"></div>
          </div>
          <div class="toolbar"><button class="button primary" id="audit-run" type="button">Run optimization</button><button class="button" id="audit-export" type="button" disabled>Export report</button></div>
          <p id="audit-status" class="status"></p>
          <div id="audit-summary" class="metric-grid"></div>
          <div id="audit-candidates"></div>
          <h2>Verification history</h2>
          <div id="audit-history"></div>
        </section>

        <section id="panel-gate" class="panel" hidden>
          <div><h1>Pre-Commit Gate &amp; Tests</h1><p class="muted">Fast deterministic gate (PASS | WARN | BLOCK) and minimal targeted test selection.</p></div>
          <div class="form-row">
            <div><label for="gate-mode">Gate mode</label><select id="gate-mode"><option value="staged">Staged changes</option><option value="worktree">Working tree</option><option value="custom">Custom files</option></select></div>
            <div><label for="gate-files">Changed files (custom)</label><input id="gate-files" placeholder="path/a.py, path/b.py"></div>
            <div><label for="gate-threshold">Blast-radius threshold</label><input id="gate-threshold" type="number" min="0" value="10"></div>
            <div><label for="gate-risk">Risk override</label><select id="gate-risk"><option value="">auto</option><option value="low">low</option><option value="medium">medium</option><option value="high">high</option></select></div>
          </div>
          <div class="toolbar"><label class="row"><input id="gate-strict-api" type="checkbox" style="width:auto"> Strict API</label><button class="button primary" id="gate-run" type="button">Run gate</button></div>
          <p id="gate-status" class="status"></p>
          <div id="gate-result"></div>
          <hr>
          <h2>Smart Test Selector</h2>
          <div class="form-row">
            <div><label for="tests-files">Touched files</label><input id="tests-files" placeholder="src/auth/session.py"></div>
            <div><label for="tests-symbols">Touched symbols</label><input id="tests-symbols" placeholder="optional, comma-separated"></div>
            <div><label for="tests-candidate">Or candidate ID</label><input id="tests-candidate" placeholder="dead-1"></div>
            <div><label for="tests-limit">Limit</label><input id="tests-limit" type="number" min="1" max="50" value="5"></div>
          </div>
          <div class="toolbar"><button class="button primary" id="tests-run" type="button">Select tests</button></div>
          <p id="tests-status" class="status"></p>
          <div id="tests-result"></div>
        </section>

        <section id="panel-corpus" class="panel" hidden>
          <div><h1>Corpus &amp; Setup</h1><p class="muted">Census roles, language hints, excludes, and MCP client setup.</p></div>
          <div class="toolbar"><button class="button primary" id="corpus-run" type="button">Load census</button></div>
          <p id="corpus-status" class="status"></p>
          <div id="corpus-result" class="metric-grid"></div>
          <div class="chart-wrap"><canvas id="corpus-chart" aria-label="Corpus languages chart"></canvas></div>
          <hr>
          <h2 id="mcp-setup-title">MCP setup</h2>
          <div class="form-row">
            <div><label for="mcp-client">Client</label><select id="mcp-client"><option value="antigravity">Antigravity</option><option value="codex">Codex</option><option value="cursor">Cursor</option><option value="hermes">Hermes</option></select></div>
            <div><label for="mcp-preset">Preset</label><select id="mcp-preset"><option value="minimal">minimal</option><option value="review" selected>review</option><option value="refactor">refactor</option><option value="full">full</option></select></div>
          </div>
          <div class="toolbar"><button class="button" id="mcp-generate" type="button">Show setup</button><button class="button" id="mcp-copy" type="button">Copy setup</button></div>
          <pre id="mcp-output" class="code"></pre>
        </section>
      </section>
      <aside class="inspector" id="inspector" aria-label="Graph inspector">
        <div class="row"><h2 class="grow">Inspector</h2><button class="button small drawer-toggle" id="inspector-close" type="button">Close</button></div>
        <div id="inspector-body" class="inspector-body"><p class="muted">Select a node to see its connections and source locations.</p></div>
      </aside>
    </main>
  </div>`;
  return {
    tabs: root.querySelectorAll(".tab"),
    sidebar: root.querySelector("#sidebar"),
    inspector: root.querySelector("#inspector"),
  };
}
