"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("graph");
const context = canvas.getContext("2d");
const structureKinds = new Set(["module", "file", "symlink", "submodule"]);
const colors = {
  function: "#9abaef", class: "#bb9eeb", request: "#72c7fc", endpoint: "#52dbc8",
  application: "#82b4ea", router: "#89aaff", orm_model: "#ffc982", table: "#e7a876",
  module: "#a5a3ed", file: "#96afce", symlink: "#a1c095", submodule: "#e2a7cf",
  symbol: "#6fdde4", cluster: "#7b8fa8",
};
const edgeColors = { REQUESTS: "#63b7df", HANDLED_BY: "#60cfc0", USES_MODEL: "#d9ac70",
  MAPS_TO: "#d9ac70", SENDS: "#789cdd", CALLS: "#8b9dcc", IMPORTS: "#899cb6", CONTAINS: "#667f9e",
  INHERITS: "#c79cff", REFERENCES: "#63d8d0" };
const relations = { HANDLED_BY: "Handled by", USES_MODEL: "Uses model", MAPS_TO: "Maps to",
  INHERITS: "Inherits", REFERENCES: "References" };
const nodeLimit = 160;
const dateFormat = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric" });
const state = {
  revisions: [], revision: null, graph: null, nodes: new Map(), selected: null, focus: null,
  mode: "architecture", edge: "", visible: [], edges: [], positions: new Map(),
  camera: { x: 0, y: 0, scale: 1 }, width: 1, height: 1, ratio: 1, request: 0,
  overlays: { gods: new Set(), bridges: new Set(), cycles: new Set(), blastUp: new Set(), blastDown: new Set(),
              witness: new Set(), witnessEdges: [], audit: new Set() },
  report: null, readOnly: false, expandedClusters: null,
};

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request failed.");
  return data;
}

function showConnection(show) {
  $("connection").hidden = !show;
  $("connect-toggle").setAttribute("aria-expanded", String(show));
  if (show) $("repository").focus();
}

function setConnectionStatus(message, error = false) {
  $("connection-status").textContent = message;
  $("connection-status").classList.toggle("error", error);
}

function showEmpty(title, description, connect = false) {
  $("empty-title").textContent = title;
  $("empty-description").textContent = description;
  $("empty-connect").hidden = !connect;
  $("empty-state").hidden = false;
  $("view-controls").hidden = true;
}

function timeline() {
  const list = $("timeline");
  list.replaceChildren();
  for (const revision of state.revisions) {
    const current = revision.sha === state.revision;
    const button = element("button", undefined, `timeline-row${current ? " active" : ""}`);
    button.type = "button";
    if (current) button.setAttribute("aria-current", "true");
    button.title = revision.subject;
    const meta = element("span", undefined, "timeline-meta");
    meta.append(element("span", revision.sha.slice(0, 7)),
      element("span", dateFormat.format(new Date(revision.timestamp * 1000))));
    button.append(element("span", revision.subject || "Untitled commit", "timeline-subject"), meta);
    button.addEventListener("click", () => loadGraph(revision.sha));
    const row = element("li");
    row.append(button);
    list.append(row);
  }
}

async function loadIndex() {
  const index = await api("/api/index");
  state.revisions = index.revisions;
  $("revision-count").textContent = state.revisions.length;
  $("source-name").textContent = index.source || "No repository connected";
  $("source-name").title = index.source || "";
  $("source-dot").classList.toggle("connected", state.revisions.length > 0);
  $("history-empty").hidden = state.revisions.length > 0;
  if (state.revisions.length) {
    state.focus = state.selected = null;
    state.edge = "";
    await loadGraph(state.revisions[0].sha, true);
  } else {
    showEmpty("Connect a Git repository", "Browse its file tree, dependencies, and changes across commits.", true);
  }
}

async function loadGraph(sha, first = false) {
  const request = ++state.request;
  state.revision = sha;
  timeline();
  const revision = state.revisions.find((item) => item.sha === sha);
  $("commit-subject").textContent = revision.subject || "Untitled commit";
  $("commit-sha").textContent = sha.slice(0, 7);
  $("commit-sha").title = sha;
  $("commit-sha").hidden = false;
  try {
    const graph = await api(`/api/graph?revision=${encodeURIComponent(sha)}`);
    if (request !== state.request) return;
    state.graph = graph;
    state.nodes = new Map(graph.nodes.map((node) => [node.id, node]));
    state.expandedClusters = null;
    state.report = null;
    if (activeTab === "graph") loadReportIfNeeded();
    state.addedNodes = new Set(graph.delta?.added_nodes.map((node) => node.id));
    state.changedNodes = new Set(graph.delta?.changed_nodes.map(({ after }) => after.id));
    state.addedEdges = new Set(graph.delta?.added_edges.map(edgeKey));
    if (!state.nodes.has(state.focus)) state.focus = null;
    if (!state.nodes.has(state.selected)) state.selected = null;
    if (first) {
      const semantics = graph.nodes.filter((node) => !structureKinds.has(node.kind));
      state.mode = semantics.length > 0 ? "architecture" : "tree";
      if (semantics.length > 35) {
        const added = graph.delta?.added_nodes.find((node) => !structureKinds.has(node.kind));
        const nearby = added ? neighborhood(added.id, qualifying(graph), 4) : [];
        state.focus = nearby.find((id) => state.nodes.get(id).kind === "endpoint")
          || graph.edges.find((edge) => edge.relation === "REQUESTS")?.target || semantics[0].id;
      }
      $("graph-mode").value = state.mode;
    }
    $("graph-toolbar").hidden = false;
    $("graph-footer").hidden = false;
    $("embedding-toggle").hidden = false;
    $("forecast-toggle").hidden = false;
    $("placement-toggle").hidden = false;
    $("node-search").value = "";
    closeSearch();
    updateRelations();
    layout();
  } catch (error) {
    if (request === state.request) showEmpty("Graph unavailable", error.message);
  }
}

function edgeKey(edge) {
  return JSON.stringify([edge.source, edge.relation, edge.target]);
}

function relationLabel(relation) {
  return relations[relation] || relation.charAt(0) + relation.slice(1).toLowerCase().replaceAll("_", " ");
}

function byMode(node) {
  if (state.mode === "tree") return structureKinds.has(node.kind);
  if (state.mode === "architecture") return !structureKinds.has(node.kind);
  return true;
}

function qualifying(graph) {
  const nodeIds = new Set(graph.nodes.filter(byMode).map((node) => node.id));
  return graph.edges.filter((edge) => nodeIds.has(edge.source) && nodeIds.has(edge.target));
}

function updateRelations() {
  const select = $("edge-filter");
  const names = [...new Set(qualifying(state.graph).map((edge) => edge.relation))].sort();
  if (!names.includes(state.edge)) state.edge = "";
  select.replaceChildren(new Option("All edges", ""), ...names.map((name) => new Option(relationLabel(name), name)));
  select.value = state.edge;
}

function neighborhood(root, edges, depth) {
  const outgoing = new Map();
  const incoming = new Map();
  for (const edge of edges) {
    for (const [adjacency, from, to] of [[outgoing, edge.source, edge.target], [incoming, edge.target, edge.source]]) {
      if (!adjacency.has(from)) adjacency.set(from, []);
      adjacency.get(from).push(to);
    }
  }
  const neighborhood = new Set([root]);
  for (const adjacency of [outgoing, incoming]) {
    const queue = [[root, 0]];
    const visited = new Set([root]);
    for (const [id, distance] of queue) {
      if (distance === depth) continue;
      for (const next of adjacency.get(id) || []) {
        if (!visited.has(next)) {
          queue.push([next, distance + 1]);
          visited.add(next);
          neighborhood.add(next);
        }
      }
    }
  }
  return [...neighborhood];
}

function layout() {
  if (!state.graph) return;
  const graph = state.graph;
  let candidates = graph.nodes.filter(byMode);
  let edges = qualifying(graph);
  if (state.edge) {
    edges = edges.filter((edge) => edge.relation === state.edge);
    const endpoints = new Set(edges.flatMap((edge) => [edge.source, edge.target]));
    candidates = candidates.filter((node) => endpoints.has(node.id));
  }
  const inView = new Set(candidates.map((node) => node.id));
  const focusedHere = state.focus && inView.has(state.focus);
  if (focusedHere) {
    candidates = neighborhood(state.focus, edges, 4).map((id) => state.nodes.get(id));
  } else if (state.mode === "tree") {
    candidates.sort((a, b) => treeRank(a) - treeRank(b) || a.path.localeCompare(b.path));
  } else if (!state.expandedClusters) {
    // Directory-cluster collapse for large architecture views: top directories as synthetic cluster cards.
    const directoryClusters = new Map();
    const consumerClusters = new Map();
    for (const node of candidates) {
      const parts = node.path.replaceAll("\\", "/").split("/").filter(Boolean);
      const directory = parts.length > 1 ? parts.slice(0, Math.min(parts.length - 1, 2)).join("/") : (parts[0] || ".");
      const key = `cluster:${directory}`;
      if (!directoryClusters.has(key)) directoryClusters.set(key, []);
      directoryClusters.get(key).push(node);
    }
    if (directoryClusters.size < candidates.length && candidates.length > nodeLimit) {
      const clusterNodes = [];
      for (const [key, members] of directoryClusters) {
        if (!state.expandedClusters) state.expandedClusters = new Set();
        if (state.expandedClusters.has(key) || members.length <= 1) { clusterNodes.push(...members); continue; }
        const dir = key.slice("cluster:".length);
        const id = key;
        const cluster = { id, kind: "cluster", name: `${dir} (${members.length})`, path: dir, line: 1, clusterOf: members.map((m) => m.id) };
        state.nodes.set(id, cluster);
        clusterNodes.push(cluster);
      }
      candidates = clusterNodes;
    }
  }
  state.visible = candidates.slice(0, nodeLimit);
  const shown = new Set(state.visible.map((node) => node.id));
  const clusterMembers = new Map(state.visible.filter((node) => node.kind === "cluster").map((node) => [node.id, new Set(node.clusterOf || [])]));
  const nodeOwner = new Map();
  for (const [clusterId, members] of clusterMembers) for (const member of members) nodeOwner.set(member, clusterId);
  const toVisible = (id) => shown.has(id) ? id : nodeOwner.get(id) || null;
  const collapsedEdges = [];
  const seenEdges = new Set();
  for (const edge of edges) {
    const sourceId = toVisible(edge.source), targetId = toVisible(edge.target);
    if (!sourceId || !targetId || sourceId === targetId) continue;
    if (!shown.has(sourceId) && !clusterMembers.has(sourceId)) continue;
    if (!shown.has(targetId) && !clusterMembers.has(targetId)) continue;
    const key = `${sourceId}|${edge.relation}|${targetId}`;
    if (seenEdges.has(key)) continue;
    seenEdges.add(key);
    collapsedEdges.push(shown.has(edge.source) && shown.has(edge.target) ? edge : { ...edge, source: sourceId, target: targetId });
  }
  state.edges = collapsedEdges;
  const outboundClients = new Set(state.edges.filter((edge) => edge.relation === "SENDS").map((edge) => edge.source));
  const handlers = new Set(state.edges.filter((edge) => edge.relation === "HANDLED_BY").map((edge) => edge.target));
  const columns = new Map();
  for (const node of state.visible) {
    const rank = state.mode === "tree" ? treeRank(node) : architecturalRank(node, outboundClients, handlers);
    if (!columns.has(rank)) columns.set(rank, []);
    columns.get(rank).push(node);
  }
  state.positions = new Map();
  [...columns.keys()].sort((a, b) => a - b).forEach((rank, column) => {
    const items = columns.get(rank);
    items.forEach((node, row) => {
      state.positions.set(node.id, { x: column * 165, y: (row - (items.length - 1) / 2) * 64 });
    });
  });
  $("clear-focus").hidden = !state.focus;
  const count = state.visible.length < candidates.length ? `${state.visible.length} of ${candidates.length}` : state.visible.length;
  const focus = focusedHere && state.nodes.get(state.focus);
  $("graph-count").textContent = `${count} nodes · ${state.edges.length} edges${focus ? ` · ${focus.name} neighborhood` : ""}`;
  $("empty-state").hidden = !!state.visible.length;
  $("view-controls").hidden = !state.visible.length;
  if (!state.visible.length) showEmpty("No nodes in this view", "Change the view or relationship filter to explore this revision.");
  inspector();
  fit();
}

function treeRank(node) {
  return node.path === "." ? 0 : node.path.split("/").length;
}

function architecturalRank(node, clients, handlers) {
  if (structureKinds.has(node.kind)) return node.kind === "module" ? -2 : -1;
  if (clients.has(node.id)) return 1;
  if (node.kind === "request") return 2;
  if (node.kind === "endpoint" || node.kind === "router" || node.kind === "application") return 3;
  if (handlers.has(node.id)) return 4;
  if (node.kind === "orm_model") return 6;
  if (node.kind === "table") return 7;
  return /\.tsx?$/.test(node.path) ? 0 : 5;
}

function inspector() {
  const body = $("inspector-body");
  body.replaceChildren();
  const node = state.nodes.get(state.selected);
  if (!node) {
    body.append(element("p", "Select a node to see its connections and source locations.", "muted"));
    const stats = element("div", undefined, "stats-grid");
    for (const [label, count] of [["Nodes", state.graph.nodes.length], ["Relationships", state.graph.edges.length]]) {
      const statistic = element("div", label, "stat");
      statistic.prepend(element("strong", count));
      stats.append(statistic);
    }
    body.append(stats);
  } else {
    body.append(element("strong", node.name, "inspector-node"), element("p", node.kind.replaceAll("_", " ")),
      element("code", sourceLocation(node)));
    const focus = element("button", "Focus neighborhood", "button small");
    focus.type = "button";
    focus.addEventListener("click", () => selectNode(node.id, true));
    const candidate = element("button", "Use as candidate", "button small");
    candidate.type = "button";
    candidate.addEventListener("click", () => openPlacement(node));
    body.append(focus, candidate);
    const actions = element("div", undefined, "inspector-actions");
    const selectTests = element("button", "Select tests", "button small"); selectTests.type = "button";
    selectTests.addEventListener("click", () => { selectTab("gate"); $("tests-files").value = node.path; $("tests-candidate").value = ""; testsRun(); });
    const blast = element("button", "Show Blast Radius", "button small"); blast.type = "button";
    blast.addEventListener("click", () => runNodeBlast(node.id));
    const gateButton = element("button", "Run Gate on file", "button small"); gateButton.type = "button";
    gateButton.addEventListener("click", () => { selectTab("gate"); $("gate-mode").value = "custom"; $("gate-files").value = node.path; gateRun(); });
    const copyPath = element("button", "Copy path:line", "button small"); copyPath.type = "button";
    copyPath.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(sourceLocation(node)); copyPath.textContent = "Copied"; }
      catch (error) { copyPath.textContent = "Copy failed"; }
    });
    actions.append(selectTests, blast, gateButton, copyPath);
    body.append(actions, element("h3", "Relationships"));
    const list = element("ul", undefined, "edge-list");
    const connected = state.graph.edges.filter((edge) => edge.source === node.id || edge.target === node.id);
    for (const edge of connected) {
      const other = state.nodes.get(edge.source === node.id ? edge.target : edge.source);
      const button = element("button", `${edge.source === node.id ? "→" : "←"} ${other.name}`, "edge-item");
      button.type = "button";
      button.append(element("small", `${relationLabel(edge.relation)} · ${sourceLocation(edge)}`));
      button.title = sourceLocation(edge);
      button.addEventListener("click", () => selectNode(other.id, true));
      const item = element("li");
      item.append(button);
      list.append(item);
    }
    body.append(list);
    if (!connected.length) body.append(element("p", "No indexed relationships.", "muted"));
  }
  if ($("show-changes").checked && state.graph.delta) {
    const delta = state.graph.delta;
    body.append(element("h3", "Changes from previous commit"),
      element("p", `${delta.added_nodes.length} added · ${delta.removed_nodes.length} removed · ${delta.changed_nodes.length} changed nodes`),
      element("p", `${delta.added_edges.length} added · ${delta.removed_edges.length} removed edges`));
  }
}

function sourceLocation(item) {
  return `${item.path}:${item.line}`;
}

function selectNode(id, focus = false) {
  if (id.startsWith("cluster:")) {
    if (!state.expandedClusters) state.expandedClusters = new Set();
    state.expandedClusters.add(id);
    layout();
    return;
  }
  const node = state.nodes.get(id);
  if (!node) return;
  state.selected = id;
  if (focus) {
    state.focus = id;
    const visibleInMode = byMode(node);
    if (!visibleInMode) {
      state.mode = structureKinds.has(node.kind) ? "tree" : "architecture";
      $("graph-mode").value = state.mode;
    }
    state.edge = "";
    updateRelations();
    layout();
  } else {
    inspector();
    draw();
  }
}

async function runNodeBlast(id) {
  const node = state.nodes.get(id);
  if (!node) return;
  try {
    const result = await postAdvisor("/api/gate", { files: [node.path], staged: false });
    viewerOverlay("blast", { axes: result.risk_axes });
    selectTab("graph");
    const body = $("inspector-body");
    const extra = element("p", `Blast: upstream ${result.risk_axes?.upstream?.file_count ?? 0} · downstream ${result.risk_axes?.downstream?.file_count ?? 0} · overall ${result.risk_axes?.overall_risk ?? "—"}`, "field-help");
    body.append(extra);
  } catch (error) {
    const body = $("inspector-body"); body.append(element("p", error.message, "field-help error"));
  }
}

function closeSearch() {
  $("search-results").hidden = true;
}

function search() {
  const results = $("search-results");
  const term = $("node-search").value.trim().toLowerCase();
  results.replaceChildren();
  results.hidden = !term;
  if (!term) return;
  const matches = [...state.nodes.values()].filter((node) => `${node.name} ${node.path}`.toLowerCase().includes(term));
  matches.sort((a, b) => Number(!a.name.toLowerCase().includes(term)) - Number(!b.name.toLowerCase().includes(term)));
  for (const node of matches.slice(0, 16)) {
    const button = element("button", node.name, "search-item");
    button.type = "button";
    button.append(element("small", `${node.kind} · ${node.path}`));
    button.addEventListener("click", () => {
      closeSearch();
      $("node-search").value = "";
      selectNode(node.id, true);
    });
    results.append(button);
  }
  if (!matches.length) results.append(element("p", "No matching nodes.", "history-empty"));
}

function fit() {
  const points = [...state.positions.values()];
  if (points.length) {
    const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
    const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys), bottom = Math.max(...ys);
    const scale = Math.max(.15, Math.min(1.2, (state.width - 30) / (right - left + 171),
      (state.height - 30) / (bottom - top + 73)));
    state.camera = { x: state.width / 2 - (left + right) * scale / 2,
      y: state.height / 2 - (top + bottom) * scale / 2, scale };
  }
  draw();
}

function zoom(factor, x = state.width / 2, y = state.height / 2) {
  const camera = state.camera;
  const scale = Math.max(.08, Math.min(3.5, camera.scale * factor));
  camera.x = x - (x - camera.x) * scale / camera.scale;
  camera.y = y - (y - camera.y) * scale / camera.scale;
  camera.scale = scale;
  draw();
}

function draw() {
  const { ratio, width, height, camera } = state;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  context.translate(camera.x, camera.y);
  context.scale(camera.scale, camera.scale);
  const changes = $("show-changes").checked;
  for (const edge of state.edges) {
    const source = state.positions.get(edge.source), target = state.positions.get(edge.target);
    if (source === target) continue;
    const direction = target.x >= source.x ? 1 : -1;
    const x1 = source.x + 73 * direction;
    const x2 = target.x - 73 * direction;
    const bend = Math.max(24, Math.abs(x2 - x1) * .46) * direction;
    const added = changes && state.addedEdges.has(edgeKey(edge));
    const active = edge.source === state.selected || edge.target === state.selected;
    const witness = (state.overlays.witnessEdges || []).some((hop) => hop.source === edge.source && hop.target === edge.target);
    const cycleEdge = state.overlays.cycles.has(edge.source) && state.overlays.cycles.has(edge.target) && $("overlay-cycles")?.checked;
    const color = added ? "#72e2ac" : witness ? "#ffcc66" : cycleEdge ? "#ff6f7f" : edgeColors[edge.relation] || "#7698ba";
    const method = String(edge.method || "").toLowerCase();
    const bucket = method === "scip" ? "SCIP" : method.includes("heuristic") || method.includes("regex") || method.includes("infer") ? "HEURISTIC" : "AST";
    context.strokeStyle = color;
    context.fillStyle = color;
    context.globalAlpha = added || active || witness || cycleEdge ? 1 : .52;
    context.lineWidth = (added || active || witness ? 2 : 1.15) + (bucket === "SCIP" ? 0.9 : 0);
    context.setLineDash(bucket === "HEURISTIC" ? [4, 4] : []);
    context.beginPath();
    context.moveTo(x1, source.y);
    context.bezierCurveTo(x1 + bend, source.y, x2 - bend, target.y, x2, target.y);
    context.stroke();
    context.beginPath();
    context.moveTo(x2, target.y);
    context.lineTo(x2 - 6 * direction, target.y - 3);
    context.lineTo(x2 - 6 * direction, target.y + 3);
    context.fill();
    context.setLineDash([]);
  }
  for (const hop of (state.overlays.witnessEdges || [])) {
    const source = state.positions.get(hop.source), target = state.positions.get(hop.target);
    if (!source || !target) continue;
    context.strokeStyle = "#ffcc66"; context.lineWidth = 2.2; context.globalAlpha = 1;
    context.beginPath(); context.moveTo(source.x, source.y); context.lineTo(target.x, target.y); context.stroke();
  }
  context.globalAlpha = 1;
  for (const node of state.visible) {
    if (node.kind === "cluster" && !node.id.startsWith("cluster:")) node.kind = "cluster";
    const { x, y } = state.positions.get(node.id);
    const color = colors[node.kind] || "#b4c4db";
    const active = state.selected === node.id || state.focus === node.id;
    const added = changes && state.addedNodes.has(node.id);
    const changed = changes && state.changedNodes.has(node.id);
    const flags = overlayFlag(node.id);
    const auditHit = state.overlays.audit?.has(node.id);
    const witnessHit = state.overlays.witness?.has(node.id);
    const god = flags.god;
    const bridge = flags.bridge;
    const cycle = flags.cycle;
    const blastUp = flags.blastUp;
    const blastDown = flags.blastDown;
    const radiusX = god ? 82 : 73, radiusY = god ? 26 : 20;
    if (god) {
      context.beginPath(); context.arc(x, y, 39, 0, Math.PI * 2);
      context.strokeStyle = "rgba(255, 208, 110, 0.65)"; context.lineWidth = 3; context.stroke();
    }
    if (bridge) {
      context.beginPath(); context.arc(x, y, 33, 0, Math.PI * 2);
      context.strokeStyle = "rgba(111, 221, 228, 0.6)"; context.lineWidth = 2; context.setLineDash([3, 3]); context.stroke(); context.setLineDash([]);
    }
    if (cycle) {
      context.beginPath(); context.roundRect(x - radiusX - 5, y - radiusY - 5, radiusX * 2 + 10, radiusY * 2 + 10, 11);
      context.fillStyle = "rgba(255, 111, 127, 0.16)"; context.fill();
      context.strokeStyle = "#ff6f7f"; context.lineWidth = 2; context.stroke();
    }
    if (auditHit) {
      context.beginPath(); context.roundRect(x - radiusX - 8, y - radiusY - 8, radiusX * 2 + 16, radiusY * 2 + 16, 12);
      context.fillStyle = "rgba(165, 163, 237, 0.22)"; context.fill();
    }
    if (witnessHit) {
      context.beginPath(); context.roundRect(x - radiusX - 6, y - radiusY - 6, radiusX * 2 + 12, radiusY * 2 + 12, 10);
      context.strokeStyle = "#ffcc66"; context.lineWidth = 2.4; context.stroke();
    }
    context.beginPath();
    context.roundRect(x - radiusX, y - radiusY, radiusX * 2, radiusY * 2, 7);
    context.fillStyle = blastDown ? "#3d2a1f" : blastUp ? "#1e3553" : active ? "#243d5f" : "#172637";
    context.fill();
    context.strokeStyle = added ? "#72e2ac" : changed ? "#f3ce85" : active ? "#98bdff"
      : witnessHit ? "#ffcc66" : blastDown ? "#ffac66" : blastUp ? "#7fb7ff" : cycle ? "#ff6f7f" : "#38516d";
    context.lineWidth = active || added || changed || witnessHit ? 1.9 : (god ? 2.2 : 1);
    context.stroke();
    context.fillStyle = color;
    context.beginPath();
    context.arc(x - radiusX + 12, y, 3, 0, Math.PI * 2);
    context.fill();
    context.fillStyle = "#e7effb";
    context.font = '600 14px "Segoe UI", sans-serif';
    context.textBaseline = "middle";
    const contract = node.kind === "request" || node.kind === "endpoint";
    const [verb, path] = contract ? node.name.split(" ", 2) : [];
    const shortPath = path?.split("/").filter(Boolean).slice(-1)[0];
    const labelText = node.kind === "cluster" ? `▸ ${node.name}` : contract && path ? `${verb} /${shortPath || ""}` : node.name;
    let label = labelText;
    let length = label.length;
    while (length > 0 && context.measureText(label).width > (god ? 128 : 112)) {
      label = labelText.slice(0, --length) + "…";
    }
    context.fillText(label, x - radiusX + 23, contract ? y - 6 : y);
    if (contract) {
      context.fillStyle = color;
      context.font = '11px "Segoe UI", sans-serif';
      context.fillText(node.kind === "request" ? "Client request" : "API endpoint", x - radiusX + 23, y + 9);
    }
  }
  drawLegend();
}

function drawLegend() {
  const legend = $("graph-legend");
  if (!legend) return;
  legend.hidden = !state.graph;
  legend.replaceChildren();
  const rows = [["function", "function"], ["class", "class"], ["endpoint", "endpoint"], ["symbol", "symbol"], ["cluster", "directory cluster"]];
  for (const [kind, label] of rows) {
    const item = element("span", undefined, "legend-item");
    const swatch = element("i", undefined, "legend-swatch");
    swatch.dataset.color = colors[kind] || "#b4c4db";
    item.append(swatch, document.createTextNode(label));
    legend.append(item);
  }
  const line = element("span", "SCIP solid · AST solid · HEURISTIC dashed · → witness", "legend-lines");
  legend.append(line);
}

function resize() {
  const rect = canvas.getBoundingClientRect();
  if (!(rect.width && rect.height)) return;
  state.width = rect.width;
  state.height = rect.height;
  state.ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(state.width * state.ratio);
  canvas.height = Math.round(state.height * state.ratio);
  fit();
}

async function watchIndex() {
  try {
    const job = await api("/api/status");
    if (job.status === "running") {
      $("connect-submit").disabled = true;
      setConnectionStatus("Indexing repository…");
      setTimeout(watchIndex, 500);
      return;
    }
    if (job.status === "ready") {
      await loadIndex();
      setConnectionStatus(`${job.commits} revisions indexed.`);
      showConnection(false);
    } else if (job.status === "failed") {
      showConnection(true);
      setConnectionStatus(job.error, true);
    }
  } catch (error) {
    setConnectionStatus(error.message, true);
  }
  $("connect-submit").disabled = false;
}

$("connect-toggle").addEventListener("click", () => showConnection($("connection").hidden));
$("empty-connect").addEventListener("click", () => showConnection(true));
$("connect-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("connect-submit").disabled = true;
  setConnectionStatus("Indexing repository…");
  try {
    await api("/api/connect", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: $("repository").value, ref: $("ref").value,
        limit: $("limit").value ? Number($("limit").value) : null,
        paths: $("paths").value.split(",").map((part) => part.trim()).filter(Boolean) }),
    });
    watchIndex();
  } catch (error) {
    setConnectionStatus(error.message, true);
    $("connect-submit").disabled = false;
  }
});
$("graph-mode").addEventListener("change", (event) => {
  state.mode = event.target.value;
  state.focus = null;
  state.edge = "";
  updateRelations();
  layout();
});
$("edge-filter").addEventListener("change", (event) => { state.edge = event.target.value; layout(); });
$("show-changes").addEventListener("change", () => { inspector(); draw(); });
$("clear-focus").addEventListener("click", () => { state.focus = null; layout(); });
$("node-search").addEventListener("input", search);
$("node-search").addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeSearch();
  if (event.key === "ArrowDown") {
    const first = $("search-results").querySelector("button");
    if (first) { event.preventDefault(); first.focus(); }
  }
});
document.addEventListener("pointerdown", (event) => {
  if (!event.target.closest(".search-area")) closeSearch();
});
$("fit").addEventListener("click", fit);
$("zoom-in").addEventListener("click", () => zoom(1.2));
$("zoom-out").addEventListener("click", () => zoom(1 / 1.2));
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  zoom(Math.exp(-event.deltaY * .0015), event.offsetX, event.offsetY);
}, { passive: false });

let pointer = null;
canvas.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  pointer = { x: event.clientX, y: event.clientY, cameraX: state.camera.x, cameraY: state.camera.y };
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", (event) => {
  if (!pointer) return;
  const dx = event.clientX - pointer.x, dy = event.clientY - pointer.y;
  if (!pointer.moved && Math.hypot(dx, dy) < 4) return;
  pointer.moved = true;
  canvas.classList.add("dragging");
  state.camera.x = pointer.cameraX + dx;
  state.camera.y = pointer.cameraY + dy;
  draw();
});
canvas.addEventListener("dblclick", (event) => {
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left - state.camera.x) / state.camera.scale;
  const y = (event.clientY - rect.top - state.camera.y) / state.camera.scale;
  const hit = [...state.positions].find(([id, position]) => id.startsWith("cluster:")
    && Math.abs(x - position.x) <= 75 && Math.abs(y - position.y) <= 22);
  if (hit) {
    if (!state.expandedClusters) state.expandedClusters = new Set();
    state.expandedClusters.add(hit[0]);
    layout();
  }
});
canvas.addEventListener("pointerup", (event) => {
  if (pointer && !pointer.moved) {
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left - state.camera.x) / state.camera.scale;
    const y = (event.clientY - rect.top - state.camera.y) / state.camera.scale;
    const hit = [...state.positions].find(([, position]) => Math.abs(x - position.x) <= 73 && Math.abs(y - position.y) <= 20);
    if (hit) selectNode(hit[0]);
  }
  pointer = null;
  canvas.classList.remove("dragging");
});
canvas.addEventListener("pointercancel", () => { pointer = null; canvas.classList.remove("dragging"); });

new ResizeObserver(resize).observe($("viewport"));
loadIndex().catch((error) => showEmpty("Index unavailable", error.message, true));


// ---- UI v2: tabs, theme, overlays, freshness/auth badges, index switcher, hotkeys ----
let activeTab = "advise";

function selectTab(name) {
  activeTab = name;
  for (const tab of document.querySelectorAll(".tab")) {
    const active = tab.dataset.tab === name;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  }
  for (const panel of document.querySelectorAll(".tab-panel")) {
    panel.hidden = panel.id !== `tab-panel-${name}`;
  }
  if (name === "graph") requestAnimationFrame(() => { resize(); draw(); });
  if (name === "audit" && !auditState.report) auditRun();
  if (name === "corpus" && !corpusState.report) { /* explicit Load census keeps initial UI calm */ }
}

function initTabs() {
  for (const tab of document.querySelectorAll(".tab")) {
    tab.addEventListener("click", () => selectTab(tab.dataset.tab));
  }
  selectTab(activeTab);
}

function initTheme() {
  const stored = localStorage.getItem("git-advisor-theme");
  const prefersLight = window.matchMedia?.("(prefers-color-scheme: light)").matches;
  const theme = stored || (prefersLight ? "light" : "dark");
  document.documentElement.dataset.theme = theme;
  const button = $("theme-toggle");
  if (button) button.textContent = theme === "light" ? "☾" : "☀";
  button?.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("git-advisor-theme", next);
    button.textContent = next === "light" ? "☾" : "☀";
    draw();
  });
}

function overlayActive(kind) {
  return {
    witness: { kind: "witness", ...(kind || {}) },
  }[0] ? null : null;
}

async function ensureReport() {
  if (state.report) return state.report;
  try { state.report = await api("/api/report"); } catch (error) { state.report = null; throw error; }
  return state.report;
}

function setOverlayFromReport() {
  const report = state.report;
  if (!report) return;
  const ov = state.overlays;
  ov.gods = new Set((report.god_nodes || []).map((row) => row.id));
  ov.bridges = new Set((report.surprising_connections || []).filter((row) => row.reason === "sole_bridge").flatMap((row) => [row.source, row.target]));
  ov.cycles = new Set((report.cycles || []).flatMap((cycle) => cycle.nodes || []));
  layout();
}

async function loadReportIfNeeded() {
  if (!state.graph) return;
  try { await ensureReport(); setOverlayFromReport(); } catch (error) { console.warn("report overlay unavailable", error); }
}

function overlayFlag(id) {
  return {
    god: state.overlays.gods.has(id) && $("overlay-gods")?.checked,
    bridge: state.overlays.bridges.has(id) && $("overlay-bridges")?.checked,
    cycle: state.overlays.cycles.has(id) && $("overlay-cycles")?.checked,
    blastUp: state.overlays.blastUp.has(id) && $("overlay-blast")?.checked,
    blastDown: state.overlays.blastDown.has(id) && $("overlay-blast")?.checked,
  };
}

// Called by advise/audit scripts to highlight paths on canvas.
function viewerOverlay(kind, payload = {}) {
  if (!state.graph) { selectTab("graph"); return; }
  selectTab("graph");
  const nodeByPath = (path) => [...state.nodes.values()].find((node) => node.path === path);
  if (kind === "witness") {
    const target = nodeByPath(payload.path);
    if (target) { selectNode(target.id, true); }
    const nodes = new Set();
    const edges = [];
    for (const hop of payload.witness_path || []) {
      const from = nodeByPath(hop.from) || [...state.nodes.values()].find((node) => node.id === hop.from);
      const to = nodeByPath(hop.target) || [...state.nodes.values()].find((node) => node.id === hop.target);
      if (from) nodes.add(from.id);
      if (to) nodes.add(to.id);
      if (from && to) edges.push({ source: from.id, target: to.id });
    }
    if (target) nodes.add(target.id);
    state.overlays.witness = nodes;
    state.overlays.witnessEdges = edges;
    state.focus = target?.id || state.focus;
    layout();
    draw();
  } else if (kind === "audit") {
    const paths = new Set(payload.paths || payload.candidate?.details?.touched_files || []);
    const ids = new Set([...state.nodes.values()].filter((node) => paths.has(node.path)).map((node) => node.id));
    state.overlays.audit = ids;
    if (ids.size) {
      const first = [...ids].map((id) => state.nodes.get(id)).find((node) => byMode(node));
      if (first) { state.selected = first.id; state.focus = first.id; state.mode = "all"; $("graph-mode").value = "all"; }
    }
    layout(); draw(); inspector();
  } else if (kind === "blast" && payload.axes) {
    const ids = new Set();
    const up = new Set();
    for (const path of payload.axes.upstream?.affected_files || []) {
      const node = nodeByPath(path); if (node) { up.add(node.id); ids.add(node.id); }
    }
    const down = new Set();
    for (const path of payload.axes.downstream?.affected_files || []) {
      const node = nodeByPath(path); if (node) { down.add(node.id); ids.add(node.id); }
    }
    state.overlays.blastUp = up; state.overlays.blastDown = down;
    if ($("overlay-blast")) $("overlay-blast").checked = true;
    layout(); draw();
  }
}
window.viewerOverlay = viewerOverlay;

const originalRenderAdvise = typeof renderAdvise === "function" ? renderAdvise : null;

function ensureGraphLegend() {
  if ($("graph-legend") || !$("viewport")) return;
  const legend = document.createElement("div");
  legend.id = "graph-legend";
  legend.className = "graph-legend";
  legend.hidden = true;
  $("viewport").append(legend);
}

function initFreshness() {
  ensureGraphLegend();
  const badge = $("freshness-badge");
  const reindex = $("reindex-button");
  if (!badge) return;
  badge.addEventListener("click", loadFreshness);
  reindex?.addEventListener("click", async () => {
    reindex.disabled = true;
    try {
      await api("/api/reindex", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      loadFreshness();
    } catch (error) { badge.textContent = error.message; badge.className = "badge badge-warn"; }
    finally { reindex.disabled = false; }
  });
}

async function loadFreshness() {
  const badge = $("freshness-badge");
  const reindex = $("reindex-button");
  if (!badge) return;
  try {
    const info = await api("/api/freshness");
    const status = info.status || "detached";
    badge.className = "badge " + (status === "current" ? "badge-ok" : status === "stale" ? "badge-warn" : "badge-muted");
    if (status === "current") badge.textContent = "Fresh: Current";
    else if (status === "stale") {
      const parts = [];
      if (info.commits_behind) parts.push(`+${info.commits_behind} commits`);
      if (info.stale_focus_files?.length) parts.push(`${info.stale_focus_files.length} dirty`);
      if (info.diverged) parts.push("diverged");
      if (info.worktree_mismatch) parts.push("worktree mismatch");
      badge.textContent = `Stale: ${parts.join(" / ") || "stale"}`;
    } else badge.textContent = "Freshness: Detached";
    badge.title = JSON.stringify(info);
    if (reindex) reindex.hidden = status !== "stale";
    const scip = $("scip-badge");
    const covered = Number(info.settings?.scip_covered_files || 0);
    if (scip) {
      scip.textContent = covered > 0 ? `SCIP (${covered} files)` : "AST only";
      scip.className = "badge " + (covered > 0 ? "badge-scip" : "badge-ast");
      scip.title = covered > 0 ? "Compiler-verified SCIP REFERENCE edges are overlaid on the tip snapshot" : "Graph edges come from AST extraction (no SCIP overlay)";
    }
  } catch (error) {
    badge.className = "badge badge-muted";
    badge.textContent = "Freshness: n/a";
    badge.title = error.message;
  }
}

async function loadIndexes() {
  const select = $("index-select");
  if (!select) return;
  try {
    const data = await api("/api/indexes");
    const current = data.current_database;
    select.replaceChildren(...(data.indexes || []).map((row) => new Option(
      `${row.name}${row.snapshots ? ` · ${row.snapshots} commits` : ""}${row.is_current ? " (current)" : ""}`, row.database)));
    select.value = current;
    select.onchange = async () => {
      try {
        await api("/api/indexes/select", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ database: select.value }) });
        state.report = null;
        await loadIndex();
        await loadFreshness();
        await loadIndexes();
      } catch (error) { setConnectionStatus(error.message, true); }
    };
  } catch (error) {
    select.replaceChildren(new Option("Current index", ""));
  }
}

async function initViewerV2() {
  state.readOnly = (await api("/api/index").catch(() => ({}))).read_only || false;
  initTheme(); initTabs(); initFreshness();
  await loadIndexes().catch(() => {});
  await loadFreshness().catch(() => {});
  $("export-report")?.addEventListener("click", async () => {
    try {
      const response = await fetch("/api/report?format=markdown");
      if (!response.ok) throw new Error("Could not build GRAPH_REPORT.md.");
      const text = await response.text();
      const url = URL.createObjectURL(new Blob([text], { type: "text/markdown" }));
      const link = document.createElement("a"); link.href = url; link.download = "GRAPH_REPORT.md"; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) { setConnectionStatus(error.message, true); }
  });
  for (const [id, overlay] of [["overlay-gods", "gods"], ["overlay-bridges", "bridges"], ["overlay-cycles", "cycles"]]) {
    $(id)?.addEventListener("change", async () => {
      if ($(id).checked && !state.report) await loadReportIfNeeded();
      else layout();
    });
  }
  $("overlay-blast")?.addEventListener("change", () => {
    if ($("overlay-blast").checked && state.selected) runNodeBlast(state.selected);
    else { state.overlays.blastUp = new Set(); state.overlays.blastDown = new Set(); layout(); }
  });
  document.addEventListener("keydown", (event) => {
    const tag = document.activeElement?.tagName;
    const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
    if (event.key === "/" && !typing) { event.preventDefault(); selectTab("graph"); $("node-search")?.focus(); return; }
    if (!typing && ["1", "2", "3", "4", "5"].includes(event.key)) {
      selectTab(["advise", "graph", "audit", "gate", "corpus"][Number(event.key) - 1]); return;
    }
    if (!typing && (event.key === "f" || event.key === "F")) { event.preventDefault(); fit(); return; }
    if (event.key === "Escape" && state.focus) { state.focus = null; layout(); }
  });
  // Legacy research buttons hidden in Research Lab if not available: keep them but ensure hidden toggles don't show until graph loads.

}

window.viewerSelectNode = selectNode;
window.viewerSetOverlay = (kind, payload) => viewerOverlay(kind, payload);

// wrap loadGraph so opening the graph tab/overlay refreshes report; defensive after all scripts loaded.
document.addEventListener("DOMContentLoaded", () => { initViewerV2().catch((error) => console.warn("viewer init", error)); });
