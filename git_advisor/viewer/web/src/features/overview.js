/** Home Architecture Health Overview: KPIs, OOD geometry, mini embedding drift, and quick actions. */
import { api } from "../api/client.js";
import { badge, metricCard } from "../components/feedback.js";
import { barChart, driftChart } from "../components/data.js";
import { clear, el, pct } from "../components/dom.js";

export function initOverviewFeature(store, { switchTab, graphFeature } = {}) {
  const $ = (id) => document.getElementById(id);
  let points = [];
  let loaded = false;

  function edgeMix(edges) {
    const counts = { SCIP: 0, AST: 0, HEURISTIC: 0 };
    for (const edge of edges || []) {
      const method = String(edge.method || "").toLowerCase();
      if (method.includes("scip")) counts.SCIP += 1;
      else if (method.includes("heuristic") || method.includes("git-tree")) counts.HEURISTIC += 1;
      else counts.AST += 1;
    }
    const total = Math.max(1, counts.SCIP + counts.AST + counts.HEURISTIC);
    return { counts, total };
  }

  function clickable(card, tab) {
    card.style.cursor = "pointer";
    card.title = `Open ${tab}`;
    card.addEventListener("click", () => switchTab?.(tab));
    return card;
  }

  function render() {
    const target = $("overview-kpis");
    if (!target) return;
    const state = store.state || {};
    const graph = state.graph || { nodes: [], edges: [] };
    const nodes = graph.nodes || [];
    const edges = graph.edges || [];
    const files = nodes.filter((node) => ["file", "module", "symlink", "submodule"].includes(node.kind)).length;
    const symbols = nodes.filter((node) => ["function", "class", "symbol", "endpoint", "request", "orm_model", "table"].includes(node.kind)).length;
    const report = state.report || {};
    const cycles = (report.cycles || report.structure?.cycles || report.summary?.cycles || []).length;
    const godNodes = (report.god_nodes || report.structure?.god_nodes || report.summary?.god_nodes || []).length;
    const mix = edgeMix(edges);
    const freshness = state.freshness || {};
    const ood = state.ood || null;
    const oodLabel = !ood ? "—" : (ood.is_ood ? "OOD" : (ood.calibrated === false ? "warmup" : "In-distribution"));
    const oodHint = ood ? `distance ${ood.distance ?? "—"} / threshold ${ood.threshold ?? "—"}` : "run an advise";
    clear(target);
    target.append(
      clickable(metricCard("Files", String(files), `${nodes.length} graph nodes`), "graph"),
      clickable(metricCard("Symbols", String(symbols), `${edges.length} edges`), "graph"),
      clickable(metricCard("SCIP share", `${Math.round(mix.counts.SCIP / mix.total * 100)}%`, `${mix.counts.SCIP} edges`), "graph"),
      clickable(metricCard("AST share", `${Math.round(mix.counts.AST / mix.total * 100)}%`, `${mix.counts.AST} edges`), "graph"),
      clickable(metricCard("Heuristic share", `${Math.round(mix.counts.HEURISTIC / mix.total * 100)}%`, `${mix.counts.HEURISTIC} edges`), "graph"),
      clickable(metricCard("Cycles", String(cycles), "dependency cycles"), "audit"),
      clickable(metricCard("God nodes", String(godNodes), "high fan-in/out"), "graph"),
      clickable(metricCard("Freshness", String(freshness.status || "—"), freshness.commits_behind ? `+${freshness.commits_behind} behind` : "indexed tip"), "graph"),
      clickable(metricCard("OOD geometry", oodLabel, oodHint), "advise"),
    );
    const oodBox = $("overview-ood");
    if (oodBox) {
      clear(oodBox);
      if (!ood) {
        oodBox.append(el("div", { class: "row" }, el("strong", { text: "OOD geometry" }),
          el("span", { class: "muted", text: "Run Advise to compute conformal geometry metrics." })));
      } else {
        const isOod = Boolean(ood.is_ood);
        oodBox.append(el("div", { class: "row" },
          el("strong", { class: "grow", text: "OOD geometry" }),
          badge(isOod ? "OOD" : "In-Distribution", isOod ? "warn" : "ok"),
        ));
        oodBox.append(el("p", { class: "mono", text: `distance=${ood.distance ?? "—"} · threshold=${ood.threshold ?? "—"} · eig=${ood.eig ?? "—"} · eig_threshold=${ood.eig_threshold ?? "—"} · alpha=${ood.alpha ?? "—"}` }));
        const reasons = state.confidenceGate?.reasons || [];
        if (reasons.length) oodBox.append(el("p", { class: "muted", text: `abstention reasons: ${reasons.join(", ")}` }));
      }
    }
    const edgeCanvas = $("overview-edge-chart");
    if (edgeCanvas) barChart(edgeCanvas, Object.keys(mix.counts), Object.values(mix.counts), { horizontal: false, title: "Edge source shares" });
    const driftCanvas = $("overview-drift-chart");
    if (driftCanvas && points.length) {
      driftChart(driftCanvas, points, state.revision, { onSelect: (sha) => { switchTab?.("graph"); graphFeature?.loadGraph?.(sha); } });
    }
  }

  async function loadData(force = false) {
    if (loaded && !force) return;
    loaded = true;
    try {
      const report = store.state.report || await api.get("/api/report");
      store.update({ report });
    } catch { /* no report on empty index */ }
    try {
      const data = await api.get("/api/embedding-map", { max_points: 120 });
      points = data.points || [];
    } catch { points = []; }
    render();
  }

  $("overview-gate")?.addEventListener("click", () => { switchTab?.("gate"); document.getElementById("gate-run")?.click(); });
  $("overview-explore")?.addEventListener("click", () => { switchTab?.("graph"); document.getElementById("node-search")?.focus(); });
  $("overview-audit")?.addEventListener("click", () => { switchTab?.("audit"); document.getElementById("audit-run")?.click(); });
  store.on(() => { render(); });
  render();
  loadData();
  return { render, loadData };
}
