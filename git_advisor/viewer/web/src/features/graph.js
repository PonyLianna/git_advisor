import { api } from "../api/client.js";
import { badge, emptyState, statusLine } from "../components/feedback.js";
import { doughnutChart } from "../components/data.js";
import { GraphView } from "../components/graph.js";
import { clear, el, middleTruncate, setStatus } from "../components/dom.js";

let pollTimer = null;

export function initGraphFeature(store) {
  const $ = (id) => document.getElementById(id);
  const graphView = new GraphView($("graph-cy"), {
    onSelect: (node) => {
      store.update({ selectedNode: node });
      showInspector(node);
      $("inspector")?.classList.add("open");
    },
  });
  graphView.mount();

  function showInspector(node) {
    const body = $("inspector-body");
    if (!body) return;
    clear(body);
    const graph = store.state.graph || { edges: [], nodes: [] };
    const incoming = (graph.edges || []).filter((edge) => edge.target === node.id);
    const outgoing = (graph.edges || []).filter((edge) => edge.source === node.id);
    body.append(
      el("div", { class: "card" },
        el("strong", { text: node.label || node.name || node.id }),
        el("div", { class: "muted", text: node.kind || "" }),
        el("span", { class: "path", title: node.path || "", text: middleTruncate(node.path || "", 40) }),
        el("button", { class: "button small", type: "button", text: "Copy path", onClick: () => navigator.clipboard.writeText(`${node.path}:${node.line || 1}`) }),
      ),
      el("div", { class: "card" },
        el("h3", { text: `Outgoing (${outgoing.length})` }),
        ...outgoing.slice(0, 12).map((edge) => el("div", { class: "row" }, el("span", { class: "mono", text: edge.relation }), el("span", { class: "path", title: edge.target, text: middleTruncate(edge.target, 30) }))),
      ),
      el("div", { class: "card" },
        el("h3", { text: `Incoming (${incoming.length})` }),
        ...incoming.slice(0, 12).map((edge) => el("div", { class: "row" }, el("span", { class: "mono", text: edge.relation }), el("span", { class: "path", title: edge.source, text: middleTruncate(edge.source, 30) }))),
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
      const data = await api.get("/api/graph", sha ? { revision: sha } : {});
      store.update({ revision: data.revision, graph: data });
      $("cmd-subject").textContent = (store.state.revisions.find((item) => item.sha === data.revision) || {}).subject || "";
      $("cmd-sha").textContent = data.revision.slice(0, 12);
      $("cmd-sha").hidden = false;
      const overlays = graphOverlays();
      graphView.render(data, overlays);
      const cyNodes = graphView.cy?.nodes().length ?? 0;
      const cyEdges = graphView.cy?.edges().length ?? 0;
      $("graph-count").textContent = `${cyNodes} visible node(s) · ${cyEdges} visible edge(s) · raw ${(data.nodes || []).length}/${(data.edges || []).length}`;
      const filters = new Set(["", ...(data.edges || []).map((edge) => edge.relation)]);
      const select = $("edge-filter");
      clear(select);
      for (const value of filters) select.append(el("option", { value, text: value || "All edges" }));
      const buckets = edgeBuckets(data.edges);
      doughnutChart($("edge-coverage-chart"), Object.keys(buckets), Object.values(buckets), "Edge source coverage");
      renderTimeline();
    } catch (error) {
      $("graph-count").textContent = `Graph unavailable: ${error.message}`;
    }
  }

  function graphOverlays() {
    const report = store.state.report || {};
    const ids = (items) => (items || []).map((item) => (typeof item === "string" ? item : item.id || item.node || item.target)).filter(Boolean);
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
      badgeNode.title = JSON.stringify(freshness);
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
    } catch { /* ignore empty index list */ }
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
      await loadGraph(index.revisions[0].sha);
    } else {
      store.update({ revision: null, graph: null, revisions: [] });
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
    try {
      await api.post("/api/reindex", {});
      pollJob();
    } catch (error) {
      setStatus($("freshness-badge"), error.message, true);
    }
  });
  $("export-report")?.addEventListener("click", async () => {
    try {
      const report = await api.get("/api/report");
      store.update({ report });
      const markdown = report.markdown || "";
      const blob = new Blob([markdown], { type: "text/markdown" });
      const link = el("a", { href: URL.createObjectURL(blob), download: "GRAPH_REPORT.md" });
      link.click();
      URL.revokeObjectURL(link.href);
    } catch (error) {
      $("graph-count").textContent = `Report unavailable: ${error.message}`;
    }
  });

  for (const [id, kind] of [["overlay-gods", "gods"], ["overlay-bridges", "bridges"], ["overlay-cycles", "cycles"], ["overlay-blast", "blast"]]) {
    $(id)?.addEventListener("change", async (event) => {
      if (kind === "gods" || kind === "bridges") {
        try { const report = await api.get("/api/report"); store.update({ report }); } catch { /* ignore */ }
      }
      store.update({ overlay: { ...store.state.overlay, [kind]: event.target.checked } });
      graphView.applyOverlays(graphOverlays());
    });
  }
  $("node-search")?.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    const query = event.target.value.trim().toLowerCase();
    if (!query || !store.state.graph) return;
    const match = (store.state.graph.nodes || []).find((node) =>
      `${node.id} ${node.name} ${node.path}`.toLowerCase().includes(query));
    if (match) { graphView.select(match.id); store.update({ selectedNode: match }); showInspector(match); }
  });
  $("edge-filter")?.addEventListener("change", (event) => {
    const relation = event.target.value;
    if (!graphView.cy) return;
    graphView.cy.edges().forEach((edge) => {
      edge.style("display", !relation || edge.data("relation") === relation ? "element" : "none");
    });
  });
  $("graph-mode")?.addEventListener("change", (event) => graphView.setMode(event.target.value));
  $("graph-fit")?.addEventListener("click", () => graphView.fit());
  $("graph-center")?.addEventListener("click", () => graphView.center());
  $("graph-reset")?.addEventListener("click", () => { $("node-search").value = ""; graphView.fit(); });
  $("graph-relayout")?.addEventListener("click", () => graphView.relayout());
  $("graph-zoom-in")?.addEventListener("click", () => graphView.zoomBy(1.2));
  $("graph-zoom-out")?.addEventListener("click", () => graphView.zoomBy(0.83));
  $("clear-focus")?.addEventListener("click", () => graphView.fit());
  $("sidebar-toggle")?.addEventListener("click", () => $("sidebar")?.classList.toggle("open"));
  $("inspector-toggle")?.addEventListener("click", () => $("inspector")?.classList.toggle("open"));
  $("inspector-close")?.addEventListener("click", () => $("inspector")?.classList.remove("open"));

  return { refresh, loadGraph, loadFreshness, graphView, showInspector };
}
