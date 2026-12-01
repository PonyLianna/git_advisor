"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("graph");
const context = canvas.getContext("2d");
const structureKinds = new Set(["module", "file", "symlink", "submodule"]);
const colors = {
  function: "#9abaef", class: "#bb9eeb", request: "#72c7fc", endpoint: "#52dbc8",
  application: "#82b4ea", router: "#89aaff", orm_model: "#ffc982", table: "#e7a876",
  module: "#a5a3ed", file: "#96afce", symlink: "#a1c095", submodule: "#e2a7cf",
};
const edgeColors = { REQUESTS: "#63b7df", HANDLED_BY: "#60cfc0", USES_MODEL: "#d9ac70",
  MAPS_TO: "#d9ac70", SENDS: "#789cdd", CALLS: "#8b9dcc", IMPORTS: "#899cb6", CONTAINS: "#667f9e" };
const relations = { HANDLED_BY: "Handled by", USES_MODEL: "Uses model", MAPS_TO: "Maps to" };
const nodeLimit = 120;
const dateFormat = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric" });
const state = {
  revisions: [], revision: null, graph: null, nodes: new Map(), selected: null, focus: null,
  mode: "architecture", edge: "", visible: [], edges: [], positions: new Map(),
  camera: { x: 0, y: 0, scale: 1 }, width: 1, height: 1, ratio: 1, request: 0,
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
  }
  state.visible = candidates.slice(0, nodeLimit);
  const shown = new Set(state.visible.map((node) => node.id));
  state.edges = edges.filter((edge) => shown.has(edge.source) && shown.has(edge.target));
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
    body.append(focus, candidate, element("h3", "Relationships"));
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
    const color = added ? "#72e2ac" : edgeColors[edge.relation] || "#7698ba";
    context.strokeStyle = color;
    context.fillStyle = color;
    context.globalAlpha = added || active ? 1 : .52;
    context.lineWidth = added || active ? 2 : 1.15;
    context.beginPath();
    context.moveTo(x1, source.y);
    context.bezierCurveTo(x1 + bend, source.y, x2 - bend, target.y, x2, target.y);
    context.stroke();
    context.beginPath();
    context.moveTo(x2, target.y);
    context.lineTo(x2 - 6 * direction, target.y - 3);
    context.lineTo(x2 - 6 * direction, target.y + 3);
    context.fill();
  }
  context.globalAlpha = 1;
  for (const node of state.visible) {
    const { x, y } = state.positions.get(node.id);
    const color = colors[node.kind] || "#b4c4db";
    const active = state.selected === node.id || state.focus === node.id;
    const added = changes && state.addedNodes.has(node.id);
    const changed = changes && state.changedNodes.has(node.id);
    context.beginPath();
    context.roundRect(x - 73, y - 20, 146, 40, 7);
    context.fillStyle = active ? "#243d5f" : "#172637";
    context.fill();
    context.strokeStyle = added ? "#72e2ac" : changed ? "#f3ce85" : active ? "#98bdff" : "#38516d";
    context.lineWidth = active || added || changed ? 1.8 : 1;
    context.stroke();
    context.fillStyle = color;
    context.beginPath();
    context.arc(x - 61, y, 3, 0, Math.PI * 2);
    context.fill();
    context.fillStyle = "#e7effb";
    context.font = '600 14px "Segoe UI", sans-serif';
    context.textBaseline = "middle";
    const contract = node.kind === "request" || node.kind === "endpoint";
    const [verb, path] = contract ? node.name.split(" ", 2) : [];
    const shortPath = path?.split("/").filter(Boolean).slice(-1)[0];
    const labelText = contract && path ? `${verb} /${shortPath || ""}` : node.name;
    let label = labelText;
    let length = label.length;
    while (length > 0 && context.measureText(label).width > 117) {
      label = labelText.slice(0, --length) + "…";
    }
    context.fillText(label, x - 52, contract ? y - 6 : y);
    if (contract) {
      context.fillStyle = color;
      context.font = '11px "Segoe UI", sans-serif';
      context.fillText(node.kind === "request" ? "Client request" : "API endpoint", x - 52, y + 9);
    }
  }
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
