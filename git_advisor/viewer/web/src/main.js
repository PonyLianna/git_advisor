import { store } from "./store.js";
import { mountShell } from "./components/layout.js";
import { initGraphFeature } from "./features/graphPanel.js";
import { initOverviewFeature } from "./features/overview.js";
import { initAdviseFeature } from "./features/advise.js";
import { initAuditFeature } from "./features/audit.js";
import { initGateFeature } from "./features/gate.js";
import { initCorpusFeature } from "./features/corpus.js";
import { setStatus } from "./components/dom.js";

const root = document.getElementById("app");
const shell = mountShell(root);
let graphFeature = null;

function switchTab(name) {
  for (const tab of shell.tabs) {
    const active = tab.dataset.tab === name;
    tab.setAttribute("aria-selected", String(active));
    tab.classList.toggle("active", active);
  }
  for (const panel of document.querySelectorAll(".panel")) {
    panel.hidden = panel.id !== `panel-${name}`;
  }
  if (name === "graph" && graphFeature) {
    graphFeature.graphView.resize();
    requestAnimationFrame(() => graphFeature.graphView.fit());
  }
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("git-advisor-theme", theme);
  const button = document.getElementById("theme-toggle");
  if (button) button.textContent = theme === "light" ? "☾" : "☀";
  store.update({ theme });
  graphFeature?.graphView.applyTheme(theme);
  graphFeature?.renderEmbeddingCharts?.();
}

for (const tab of shell.tabs) {
  tab.addEventListener("click", () => switchTab(tab.dataset.tab));
}

document.getElementById("theme-toggle")?.addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "light" ? "dark" : "light");
});

graphFeature = initGraphFeature(store, {
  onSelectTests: (path) => {
    const field = document.getElementById("tests-files");
    if (field) field.value = path;
    switchTab("gate");
  },
  onRunGate: (path) => {
    const mode = document.getElementById("gate-mode");
    const field = document.getElementById("gate-files");
    if (mode) mode.value = "custom";
    if (field) field.value = path;
    switchTab("gate");
    document.getElementById("gate-run")?.click();
  },
});
initAdviseFeature(store, {
  onSelectNode: (path) => {
    switchTab("graph");
    const graph = store.state.graph;
    const node = (graph?.nodes || []).find((item) => item.path === path && (item.kind === "file" || item.kind === "module"))
      || (graph?.nodes || []).find((item) => item.path === path);
    if (node) {
      graphFeature.graphView.select(node.id);
      graphFeature.showInspector(node);
    }
  },
});
const auditFeature = initAuditFeature(store, {
  onUseCandidate: (id) => {
    const field = document.getElementById("tests-candidate");
    if (field) field.value = id;
    switchTab("gate");
  },
  onShowGraph: (_id, files) => {
    switchTab("graph");
    const graph = store.state.graph;
    const node = (graph?.nodes || []).find((item) => files.includes(item.path));
    if (node) graphFeature.graphView.select(node.id);
  },
});
const gateFeature = initGateFeature(store);
initCorpusFeature(store);
const overviewFeature = initOverviewFeature(store, { switchTab, graphFeature });

document.addEventListener("keydown", (event) => {
  const tag = event.target?.tagName;
  const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
  if (event.key === "Escape") {
    document.getElementById("sidebar")?.classList.remove("open");
    document.getElementById("inspector")?.classList.remove("open");
    return;
  }
  if (typing) return;
  const tabs = ["overview", "advise", "graph", "audit", "gate", "corpus"];
  if (["1", "2", "3", "4", "5", "6"].includes(event.key)) switchTab(tabs[Number(event.key) - 1]);
  else if (event.key === "/") { event.preventDefault(); switchTab("graph"); document.getElementById("node-search")?.focus(); }
  else if (event.key.toLowerCase() === "f") graphFeature.graphView.fit();
});

const savedTheme = localStorage.getItem("git-advisor-theme");
applyTheme(savedTheme === "light" ? "light" : "dark");
switchTab("overview");
graphFeature.refresh().catch((error) => {
  setStatus(document.getElementById("advise-status"), `Viewer loading failed: ${error.message}`, true);
});

// Expose minimal inspection surface for smoke tests/debugging without globals on window.
globalThis.gitAdvisorUi = { switchTab, graphFeature, auditFeature, gateFeature, overviewFeature };
