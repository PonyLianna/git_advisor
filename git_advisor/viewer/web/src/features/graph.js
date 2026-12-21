import { api } from "../api/client.js";
import { badge } from "../components/feedback.js";
import { doughnutChart, driftChart, embeddingMapChart } from "../components/data.js";
import { GraphView } from "../components/graph.js";
import { clear, el, middleTruncate, setStatus } from "../components/dom.js";

let pollTimer = null;

export function initGraphFeature(store, { onSelectTests, onRunGate } = {}) {
  const $ = (id) => document.getElementById(id);
  const graphView = new GraphView($("graph-cy"), {
    onSelect: (node) => {
      store.update({ selectedNode: node });
      showInspector(node);
      $("inspector")?.classList.add("open");
    },
    onExpand: () => updateCountLine(),
    onNavChange: () => syncNavigationBar(),
  });
  graphView.mount();

  function syncNavigationBar() {
    const backBtn = $("graph-back");
    const upBtn = $("graph-up");
    if (backBtn) backBtn.disabled = !graphView.canGoBack();
    if (upBtn) upBtn.disabled = !graphView.canGoUp();
    const modeSelect = $("graph-mode");
    if (modeSelect && modeSelect.value !== graphView.mode) modeSelect.value = graphView.mode;
    const diffOnlyBox = $("diff-only");
    if (diffOnlyBox) diffOnlyBox.checked = Boolean(graphView.diffOnly);
    const bar = $("graph-breadcrumbs");
    if (!bar) return;
    clear(bar);
    const crumbs = graphView.getBreadcrumbs();
    crumbs.forEach((crumb, idx) => {
      if (idx > 0) bar.append(el("span", { class: "crumb-sep", text: "›" }));
      const isLast = idx === crumbs.length - 1;
      bar.append(el("button", {
        type: "button",
        class: `crumb${isLast ? " active" : ""}`,
        disabled: isLast,
        text: crumb.label,
        onClick: () => crumb.action(),
      }));
    });
  }

  let embeddingPoints = [];

  function nodeById(id) {
    return (store.state.graph?.nodes || []).find((n) => n.id === id) || null;
  }

  function updateCountLine() {
    const data = store.state.graph || { nodes: [], edges: [] };
    const cyNodes = graphView.cy?.nodes().length ?? 0;
    const cyEdges = graphView.cy?.edges().length ?? 0;
    const focusNote = graphView.focusId ? ` · focus: ${middleTruncate(graphView.focusId, 24)} (${graphView.focusHops}-hop)` : "";
    $("graph-count").textContent = `${cyNodes} shown · ${cyEdges} edges · total ${(data.nodes || []).length} nodes / ${(data.edges || []).length} edges${focusNote}`;
    $("clear-focus").hidden = !graphView.focusId;
  }

  function showInspector(node) {
    const body = $("inspector-body");
    if (!body) return;
    clear(body);
    const graph = store.state.graph || { edges: [], nodes: [] };
    const incoming = (graph.edges || []).filter((edge) => edge.target === node.id && edge.relation !== "CONTAINS");
    const outgoing = (graph.edges || []).filter((edge) => edge.source === node.id && edge.relation !== "CONTAINS");
    const path = node.path || "";

    const actions = el("div", { class: "row", style: "margin-top:8px" });
    if (!String(node.id).startsWith("cluster:")) {
      actions.append(
        el("button", { class: "button small", type: "button", text: "Focus 1-hop", onClick: () => { graphView.setFocus(node.id, 1); updateCountLine(); } }),
        el("button", { class: "button small", type: "button", text: "Focus 2-hop", onClick: () => { graphView.setFocus(node.id, 2); updateCountLine(); } }),
      );
    }
    if (path && onSelectTests) {
      actions.append(el("button", { class: "button small", type: "button", text: "Select tests", onClick: () => onSelectTests(path) }));
    }
    if (path && onRunGate) {
      actions.append(el("button", { class: "button small", type: "button", text: "Run Gate", onClick: () => onRunGate(path) }));
    }
    if (path) {
      actions.append(el("button", { class: "button small", type: "button", text: "Copy path", onClick: () => navigator.clipboard.writeText(`${path}:${node.line || 1}`) }));
    }

    const edgeButton = (edge, targetId) => {
      const target = nodeById(targetId);
      const label = target ? (target.name || target.path) : targetId;
      return el("button", {
        class: "inspector-edge",
        type: "button",
        title: `${edge.relation} via ${edge.method || "ast"} (${edge.path}:${edge.line})`,
        onClick: () => {
          if (target) {
            graphView.select(target.id);
            store.update({ selectedNode: target });
            showInspector(target);
            updateCountLine();
          }
        },
      },
        el("span", { class: "mono muted", text: edge.relation }),
        el("span", { class: "path", text: middleTruncate(label, 28) }),
      );
    };

    body.append(
      el("div", { class: "card" },
        el("strong", { text: node.fullName || node.label || node.name || node.id }),
        el("div", { class: "muted", text: `${node.kind || "node"}${node.degree != null ? ` · degree ${node.degree}` : ""}` }),
        el("span", { class: "path", title: `${path}:${node.line || 1}`, text: middleTruncate(`${path}:${node.line || 1}`, 42) }),
        actions,
      ),
      el("div", { class: "card" },
        el("h3", { text: `Outgoing (${outgoing.length})` }),
        ...(outgoing.length ? outgoing.slice(0, 20).map((edge) => edgeButton(edge, edge.target)) : [el("p", { class: "muted", text: "None" })]),
      ),
      el("div", { class: "card" },
        el("h3", { text: `Incoming (${incoming.length})` }),
        ...(incoming.length ? incoming.slice(0, 20).map((edge) => edgeButton(edge, edge.source)) : [el("p", { class: "muted", text: "None" })]),
      ),
    );
  }

  function renderTimeline() {
    const list = $("timeline");
    if (!list) return;
    clear(list);
    const { revisions, revision } = store.state;
    $("revision-count").textContent = String(revisions.length);
    $("history-empty").hidden = revisions.length > 0;
    for (const item of revisions) {
      const row = el("li");
      row.append(el("button", {
        type: "button", class: item.sha === revision ? "active" : "",
        title: item.subject || "Untitled commit",
        onClick: () => loadGraph(item.sha),
      },
        el("div", { style: "overflow:hidden;text-overflow:ellipsis;white-space:nowrap", text: item.subject || "Untitled commit" }),
        el("small", { text: `${item.sha.slice(0, 7)} · ${new Date((item.timestamp || 0) * 1000).toLocaleDateString()}` }),
      ));
      list.append(row);
    }

    // Populate "Compare from" select
    const compare = $("compare-select");
    if (compare) {
      const currentVal = compare.value;
      clear(compare);
      compare.append(el("option", { value: "", text: "Diff vs parent" }));
      for (const item of revisions) {
        compare.append(el("option", {
          value: item.sha,
          selected: item.sha === currentVal,
          text: `${item.sha.slice(0, 7)} — ${(item.subject || "commit").slice(0, 32)}`,
        }));
      }
    }
  }

  function renderDiffSummary(data) {
    const bar = $("graph-diff-bar");
    const details = $("graph-diff-details");
    const list = $("graph-diff-list");
    if (!bar || !details || !list) return;
    const delta = data.delta;
    if (!delta) {
      bar.hidden = true;
      details.hidden = true;
      return;
    }
    const addedN = delta.added_nodes || [];
    const removedN = delta.removed_nodes || [];
    const changedN = delta.changed_nodes || [];
    const addedE = delta.added_edges || [];
    const removedE = delta.removed_edges || [];
    clear(bar);
    bar.append(
      el("span", { class: "muted", text: data.compare_from ? `vs ${data.compare_from.slice(0, 7)}:` : "vs parent:" }),
      badge(`+${addedN.length} nodes`, addedN.length ? "ok" : "muted"),
      badge(`~${changedN.length} changed`, changedN.length ? "warn" : "muted"),
      badge(`−${removedN.length} removed`, removedN.length ? "danger" : "muted"),
      badge(`+${addedE.length} edges`, addedE.length ? "ok" : "muted"),
      badge(`−${removedE.length} edges`, removedE.length ? "danger" : "muted"),
    );
    bar.hidden = false;

    clear(list);
    const total = addedN.length + changedN.length + removedN.length;
    if (!total) {
      details.hidden = true;
      return;
    }
    const addRow = (tag, tone, node) => el("button", {
      class: "diff-row",
      type: "button",
      onClick: () => {
        if (node?.id) {
          graphView.select(node.id);
          showInspector(node);
          updateCountLine();
        }
      },
    }, badge(tag, tone), el("span", { class: "mono", text: node.kind || "" }), el("span", { class: "path grow", title: node.path, text: middleTruncate(node.name || node.path, 40) }));

    const container = el("div", { class: "diff-list" });
    for (const node of addedN.slice(0, 20)) container.append(addRow("+", "ok", node));
    for (const item of changedN.slice(0, 20)) container.append(addRow("~", "warn", item.after || item.before));
    for (const node of removedN.slice(0, 20)) container.append(addRow("−", "danger", node));
    list.append(container);
    details.hidden = false;
  }

  function renderEmbeddingCharts() {
    if (!embeddingPoints.length) return;
    embeddingMapChart($("embedding-map-chart"), embeddingPoints, store.state.revision, {
      onSelect: (sha) => loadGraph(sha),
    });
    driftChart($("drift-chart"), embeddingPoints, store.state.revision, {
      onSelect: (sha) => loadGraph(sha),
    });
  }

  async function loadEmbeddingMap() {
    try {
      const data = await api.get("/api/embedding-map", { max_points: 120 });
      embeddingPoints = data.points || [];
      renderEmbeddingCharts();
    } catch { /* ignore if index empty */ }
  }

  function edgeBuckets(edges) {
    const counts = { SCIP: 0, AST: 0, HEURISTIC: 0 };
    for (const edge of edges || []) {
      const method = String(edge.method || "").toLowerCase();
      if (method.includes("scip")) counts.SCIP += 1;
      else if (method.includes("heuristic") || method.includes("git-tree")) counts.HEURISTIC += 1;
      else counts.AST += 1;
    }
    return counts;
  }

  async function loadGraph(sha) {
    try {
      const compareFrom = $("compare-select")?.value || "";
      const params = {};
      if (sha) params.revision = sha;
      if (compareFrom && compareFrom !== sha) params.compare_from = compareFrom;
      const data = await api.get("/api/graph", params);
      store.update({ revision: data.revision, graph: data });
      const revMeta = store.state.revisions.find((item) => item.sha === data.revision) || {};
      $("cmd-subject").textContent = revMeta.subject || "";
      $("cmd-sha").textContent = data.revision.slice(0, 12);
      $("cmd-sha").hidden = false;
      graphView.render(data, graphOverlays());
      updateCountLine();
      renderDiffSummary(data);
      const filters = new Set(["", ...(data.edges || []).map((edge) => edge.relation)]);
      const select = $("edge-filter");
      clear(select);
      for (const value of filters) select.append(el("option", { value, text: value || "All edges" }));
      const buckets = edgeBuckets(data.edges);
      doughnutChart($("edge-coverage-chart"), Object.keys(buckets), Object.values(buckets), "Edge source coverage");
      renderEmbeddingCharts();
      renderTimeline();
      updateHistoryButtons();
    } catch (error) {
      $("graph-count").textContent = `Graph unavailable: ${error.message}`;
    }
  }

  function updateHistoryButtons() {
    const { revisions, revision } = store.state;
    const idx = revisions.findIndex((item) => item.sha === revision);
    const prev = $("history-prev");
    const next = $("history-next");
    if (prev) prev.disabled = idx < 0 || idx >= revisions.length - 1;
    if (next) next.disabled = idx <= 0;
  }

  function graphOverlays() {
    const report = store.state.report || {};
    const ids = (items) => (items || []).map((item) => (typeof item === "string" ? item : item.id || item.node || item.target || item.source)).filter(Boolean);
    return {
      godNodes: $("overlay-gods")?.checked ? ids(report.god_nodes) : [],
      bridges: $("overlay-bridges")?.checked ? ids(report.surprising_connections) : [],
      cycles: $("overlay-cycles")?.checked ? ids(report.cycles) : [],
      blast: $("overlay-blast")?.checked ? ids(store.state.blast) : [],
      witness: ids(store.state.witness),
    };
  }

  async function loadFreshness() {
    try {
      const freshness = await api.get("/api/freshness");
      store.update({ freshness, scip: freshness.settings || store.state.scip });
      const badgeNode = $("freshness-badge");
      const tone = freshness.status === "current" || freshness.status === "fresh" ? "ok" : "warn";
      badgeNode.className = `badge badge-${tone}`;
      badgeNode.textContent = `Freshness: ${freshness.status || "current"}${freshness.commits_behind ? ` (+${freshness.commits_behind})` : ""}`;
      $("reindex-button").hidden = !(freshness.status && freshness.status !== "detached");
      const scip = freshness.settings?.scip_covered_files || 0;
      $("scip-badge").textContent = scip > 0 ? `SCIP ${scip}` : "AST only";
      $("scip-badge").className = `badge badge-${scip > 0 ? "info" : "muted"}`;
    } catch {
      $("freshness-badge").textContent = "Freshness: detached";
    }
  }

  async function loadIndexes() {
    try {
      const data = await api.get("/api/indexes");
      const select = $("index-select");
      clear(select);
      for (const item of data.indexes || []) {
        select.append(el("option", { value: item.database, selected: item.is_current, text: `${item.name} (${item.snapshots})` }));
      }
      select.onchange = async () => {
        await api.post("/api/indexes/select", { database: select.value });
        await refresh();
      };
    } catch { /* ignore */ }
  }

  async function refresh() {
    const index = await api.get("/api/index");
    store.update({
      database: index.database || "",
      source: index.source,
      revisions: index.revisions || [],
      readOnly: Boolean(index.read_only),
      scip: index.scip || { covered_files: 0 },
    });
    $("source-name").textContent = index.source || "No repository connected";
    $("source-name").title = index.source || "";
    $("source-dot").classList.toggle("connected", (index.revisions || []).length > 0);
    await Promise.all([loadFreshness(), loadIndexes()]);
    if ((index.revisions || []).length) {
      await Promise.all([loadGraph(index.revisions[0].sha), loadEmbeddingMap()]);
    } else {
      store.update({ revision: null, graph: null, revisions: [] });
      embeddingPoints = [];
      renderTimeline();
      $("graph-count").textContent = "Connect a repository to inspect its graph.";
    }
  }

  async function pollJob() {
    if (pollTimer) clearTimeout(pollTimer);
    try {
      const job = await api.get("/api/status");
      store.update({ job });
      if (job.status === "running") {
        pollTimer = setTimeout(pollJob, 600);
      } else if (job.status === "ready") {
        setStatus($("connection-status"), "Index ready.");
        await refresh();
      } else if (job.status === "failed") {
        setStatus($("connection-status"), job.error || "Index failed.", true);
      }
    } catch { /* ignore transient */ }
  }

  // Live search dropdown
  const searchInput = $("node-search");
  const searchBox = $("node-search-results");
  function renderSearch(query) {
    if (!searchBox) return;
    const q = query.trim().toLowerCase();
    if (!q || !store.state.graph) { searchBox.hidden = true; return; }
    const matches = (store.state.graph.nodes || []).filter((n) =>
      `${n.name || ""} ${n.path || ""} ${n.kind || ""}`.toLowerCase().includes(q)
    ).slice(0, 12);
    clear(searchBox);
    if (!matches.length) {
      searchBox.append(el("div", { class: "muted", style: "padding:6px", text: "No matches" }));
    } else {
      for (const node of matches) {
        searchBox.append(el("button", {
          type: "button",
          onClick: () => {
            searchBox.hidden = true;
            graphView.select(node.id);
            store.update({ selectedNode: node });
            showInspector(node);
            updateCountLine();
          },
        },
          el("strong", { text: `${node.name || node.path} ` }),
          el("span", { class: "muted", text: node.kind }),
          el("small", { text: node.path || "" }),
        ));
      }
    }
    searchBox.hidden = false;
  }
  searchInput?.addEventListener("input", (event) => renderSearch(event.target.value));
  searchInput?.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { if (searchBox) searchBox.hidden = true; return; }
    if (event.key !== "Enter") return;
    const firstBtn = searchBox?.querySelector("button");
    if (firstBtn) firstBtn.click();
  });
  document.addEventListener("click", (event) => {
    if (searchBox && !searchBox.contains(event.target) && event.target !== searchInput) searchBox.hidden = true;
  });

  // Wiring controls
  $("history-prev")?.addEventListener("click", () => {
    const { revisions, revision } = store.state;
    const idx = revisions.findIndex((i) => i.sha === revision);
    if (idx >= 0 && idx < revisions.length - 1) loadGraph(revisions[idx + 1].sha);
  });
  $("history-next")?.addEventListener("click", () => {
    const { revisions, revision } = store.state;
    const idx = revisions.findIndex((i) => i.sha === revision);
    if (idx > 0) loadGraph(revisions[idx - 1].sha);
  });
  $("compare-select")?.addEventListener("change", () => loadGraph(store.state.revision));
  $("show-changes")?.addEventListener("change", (e) => {
    graphView.setDiffOptions({ showChanges: e.target.checked });
    updateCountLine();
  });
  $("diff-only")?.addEventListener("change", (e) => {
    graphView.setDiffOptions({ diffOnly: e.target.checked });
    updateCountLine();
  });
  $("graph-expand")?.addEventListener("click", () => { graphView.expandAll(); updateCountLine(); });
  $("graph-collapse")?.addEventListener("click", () => { graphView.collapseAll(); updateCountLine(); });
  $("clear-focus")?.addEventListener("click", () => { graphView.setFocus(null); updateCountLine(); });
  $("connect-toggle")?.addEventListener("click", () => {
    const section = $("connection");
    section.hidden = !section.hidden;
    if (!section.hidden) $("repository")?.focus();
  });
  $("connect-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    setStatus($("connection-status"), "Starting index…");
    const body = {
      source: $("repository").value.trim(),
      ref: $("ref").value.trim() || "HEAD",
      paths: $("paths").value.split(",").map((item) => item.trim()).filter(Boolean),
      limit: Number($("limit").value) || null,
    };
    try {
      const result = await api.post("/api/connect", body);
      setStatus($("connection-status"), result.status === "running" ? "Indexing in background…" : "Index finished.");
      pollJob();
    } catch (error) {
      setStatus($("connection-status"), error.message, true);
    }
  });
  $("reindex-button")?.addEventListener("click", async () => {
    try { await api.post("/api/reindex", {}); pollJob(); }
    catch (error) { setStatus($("freshness-badge"), error.message, true); }
  });
  $("export-report")?.addEventListener("click", async () => {
    try {
      const report = await api.get("/api/report");
      store.update({ report });
      const blob = new Blob([report.markdown || ""], { type: "text/markdown" });
      const link = el("a", { href: URL.createObjectURL(blob), download: "GRAPH_REPORT.md" });
      link.click();
      URL.revokeObjectURL(link.href);
    } catch (error) {
      $("graph-count").textContent = `Report unavailable: ${error.message}`;
    }
  });
  for (const [id, kind] of [["overlay-gods", "gods"], ["overlay-bridges", "bridges"], ["overlay-cycles", "cycles"], ["overlay-blast", "blast"]]) {
    $(id)?.addEventListener("change", async (event) => {
      if (kind === "gods" || kind === "bridges" || kind === "cycles") {
        try { const report = await api.get("/api/report"); store.update({ report }); } catch { /* ignore */ }
      }
      store.update({ overlay: { ...store.state.overlay, [kind]: event.target.checked } });
      if (store.state.graph) graphView.render(store.state.graph, graphOverlays());
    });
  }
  $("edge-filter")?.addEventListener("change", (event) => {
    graphView.setEdgeFilter(event.target.value);
  });
  function syncDimButtons(dim) {
    $("graph-dim-2d")?.classList.toggle("primary", dim === "2d");
    $("graph-dim-3d")?.classList.toggle("primary", dim === "3d");
    const spinBtn = $("graph-spin");
    if (spinBtn) spinBtn.hidden = dim !== "3d";
  }
  const savedDim = localStorage.getItem("git-advisor-graph-dim");
  const initialDim = savedDim === "2d" ? "2d" : "3d";
  graphView.setDimension(initialDim);
  syncDimButtons(initialDim);
  $("graph-dim-2d")?.addEventListener("click", () => {
    localStorage.setItem("git-advisor-graph-dim", "2d");
    graphView.setDimension("2d");
    syncDimButtons("2d");
  });
  $("graph-dim-3d")?.addEventListener("click", () => {
    localStorage.setItem("git-advisor-graph-dim", "3d");
    graphView.setDimension("3d");
    syncDimButtons("3d");
  });
  $("graph-spin")?.addEventListener("click", () => {
    const active = graphView.toggleAutoRotate();
    $("graph-spin")?.classList.toggle("primary", active);
  });
  $("graph-back")?.addEventListener("click", () => graphView.goBack());
  $("graph-up")?.addEventListener("click", () => graphView.goUp());
  document.addEventListener("keydown", (event) => {
    const panel = $("panel-graph");
    if (!panel || panel.hidden) return;
    const tag = event.target?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (event.key === "Backspace" || (event.altKey && event.key === "ArrowLeft")) {
      if (graphView.canGoBack()) { event.preventDefault(); graphView.goBack(); }
      else if (graphView.canGoUp()) { event.preventDefault(); graphView.goUp(); }
    }
  });
  syncNavigationBar();
  $("graph-mode")?.addEventListener("change", (event) => { graphView.setMode(event.target.value); updateCountLine(); });
  $("graph-fit")?.addEventListener("click", () => graphView.fit());
  $("graph-center")?.addEventListener("click", () => graphView.center());
  $("graph-relayout")?.addEventListener("click", () => graphView.relayout());
  $("graph-zoom-in")?.addEventListener("click", () => graphView.zoomBy(1.2));
  $("graph-zoom-out")?.addEventListener("click", () => graphView.zoomBy(0.8));
  $("sidebar-toggle")?.addEventListener("click", () => $("sidebar")?.classList.toggle("open"));
  $("inspector-toggle")?.addEventListener("click", () => $("inspector")?.classList.toggle("open"));
  $("inspector-close")?.addEventListener("click", () => $("inspector")?.classList.remove("open"));

  return { graphView, refresh, loadGraph, showInspector, renderEmbeddingCharts };
}
