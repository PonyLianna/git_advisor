/** Pure graph element model builder shared by 2D and 3D renderers. */
export const EDGE_COLORS = {
  REQUESTS: "#63b7df", HANDLED_BY: "#52dbc8", USES_MODEL: "#e0b46f", MAPS_TO: "#e0b46f",
  SENDS: "#8aa8ee", CALLS: "#8ea4dd", IMPORTS: "#9fb4ce", CONTAINS: "#71869f",
  INHERITS: "#c79cff", REFERENCES: "#63d8d0",
};

export const NODE_COLORS = {
  function: "#6fa8ff", class: "#bb9eeb", request: "#72c7fc", endpoint: "#52dbc8",
  application: "#82b4ea", router: "#89aaff", orm_model: "#ffc982", table: "#e7a876",
  module: "#8e8dd8", file: "#8fa8c5", symlink: "#8fb785", submodule: "#d99cc0", symbol: "#6fdde4",
  notebook: "#e0a458",
};

export const DIFF_COLORS = { added: "#45c98a", changed: "#e8b54a", removed: "#ff6b78" };

function truncate(text, max = 22) {
  const raw = String(text ?? "");
  if (raw.length <= max) return raw;
  const keep = Math.max(6, Math.floor((max - 3) / 2));
  return `${raw.slice(0, keep)}…${raw.slice(-keep)}`;
}

export function edgeBucket(edge) {
  const method = String(edge.method || "").toLowerCase();
  if (method.includes("scip")) return "scip";
  if (method.includes("heuristic") || method.includes("git-tree")) return "heuristic";
  return "ast";
}

export function edgeKey(edge) {
  return `${edge.source}|${edge.relation}|${edge.target}`;
}

function collectDiffSets(delta) {
  const addedNodes = new Set((delta?.added_nodes || []).map((n) => n.id));
  const removedNodes = new Map((delta?.removed_nodes || []).map((n) => [n.id, n]));
  const changedNodes = new Set((delta?.changed_nodes || []).map((item) => item.after?.id || item.before?.id).filter(Boolean));
  const addedEdges = new Set((delta?.added_edges || []).map(edgeKey));
  const removedEdges = (delta?.removed_edges || []);
  return { addedNodes, removedNodes, changedNodes, addedEdges, removedEdges };
}

function neighborhoodIds(focusId, edges, hops) {
  const adj = new Map();
  for (const edge of edges) {
    if (edge.relation === "CONTAINS") continue;
    if (!adj.has(edge.source)) adj.set(edge.source, []);
    if (!adj.has(edge.target)) adj.set(edge.target, []);
    adj.get(edge.source).push(edge.target);
    adj.get(edge.target).push(edge.source);
  }
  const visited = new Set([focusId]);
  let frontier = [focusId];
  for (let step = 0; step < hops; step += 1) {
    const next = [];
    for (const id of frontier) {
      for (const neighbor of adj.get(id) || []) {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          next.push(neighbor);
        }
      }
    }
    frontier = next;
  }
  return visited;
}

export function buildGraphModel(record, overlays = {}, options = {}) {
  const {
    mode = "files", expanded = new Set(), expandAllFlag = false, focusId = null,
    focusHops = 1, diffOnly = false, showChanges = true,
  } = options;
  const delta = record?.delta || null;
  const diff = collectDiffSets(delta);
  const allNodes = [...(record?.nodes || [])];
  const allNodeIds = new Set(allNodes.map((n) => n.id));
  const allEdges = [...(record?.edges || [])];

  if (showChanges && delta) {
    for (const [id, node] of diff.removedNodes.entries()) {
      if (!allNodeIds.has(id)) {
        allNodes.push(node);
        allNodeIds.add(id);
      }
    }
    for (const edge of diff.removedEdges) {
      if (allNodeIds.has(edge.source) && allNodeIds.has(edge.target)) {
        allEdges.push({ ...edge, __removed: true });
      }
    }
  }

  const overlayIds = new Set([
    ...(overlays.godNodes || []), ...(overlays.bridges || []),
    ...(overlays.cycles || []), ...(overlays.blast || []), ...(overlays.witness || []),
  ]);

  let base;
  if (mode === "symbols") {
    base = allNodes.filter((n) => n.kind !== "module");
  } else if (mode === "modules") {
    base = allNodes.filter((n) => n.kind === "module");
  } else {
    base = allNodes.filter((n) => n.kind === "file" || n.kind === "symlink" || n.kind === "submodule" || diff.removedNodes.has(n.id));
  }

  if (focusId && allNodeIds.has(focusId)) {
    const keep = neighborhoodIds(focusId, allEdges, focusHops);
    base = allNodes.filter((n) => keep.has(n.id));
  } else if (diffOnly && delta) {
    const touched = new Set([...diff.addedNodes, ...diff.changedNodes, ...diff.removedNodes.keys()]);
    for (const edge of allEdges) {
      if (edge.__removed || diff.addedEdges.has(edgeKey(edge))) {
        touched.add(edge.source);
        touched.add(edge.target);
      }
    }
    base = allNodes.filter((n) => touched.has(n.id));
  }

  const shouldCluster = (
    !focusId && !diffOnly && !expandAllFlag
    && mode !== "modules" && base.length > 75
  );
  const groupOf = (node) => {
    const path = String(node.path || node.name || ".").replaceAll("\\", "/");
    const parts = path.split("/").filter(Boolean);
    if (parts.length <= 1) return "root";
    const first = parts[0];
    if (expanded.has(first) && parts.length > 2) return `${first}/${parts[1]}`;
    return first;
  };
  const groups = new Map();
  if (shouldCluster) {
    for (const node of base) {
      const key = groupOf(node);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(node);
    }
  }

  const map = new Map();
  const elements = [];
  for (const node of base) {
    if (shouldCluster && !overlayIds.has(node.id) && !diff.addedNodes.has(node.id) && !diff.changedNodes.has(node.id) && !diff.removedNodes.has(node.id)) {
      const key = groupOf(node);
      if ((groups.get(key) || []).length > 2 && !expanded.has(key)) {
        map.set(node.id, `cluster:${key}`);
        continue;
      }
    }
    map.set(node.id, node.id);
  }

  const degree = new Map();
  for (const edge of allEdges) {
    if (edge.relation === "CONTAINS") continue;
    if (map.has(edge.source)) degree.set(map.get(edge.source), (degree.get(map.get(edge.source)) || 0) + 1);
    if (map.has(edge.target)) degree.set(map.get(edge.target), (degree.get(map.get(edge.target)) || 0) + 1);
  }

  const emitted = new Set();
  for (const node of base) {
    const mapped = map.get(node.id);
    if (emitted.has(mapped)) continue;
    emitted.add(mapped);
    if (mapped.startsWith("cluster:")) {
      const dir = mapped.slice("cluster:".length);
      const count = (groups.get(dir) || []).length;
      const notebookCount = (groups.get(dir) || []).filter((n) => String(n.path || "").endsWith(".ipynb")).length;
      elements.push({
        data: {
          id: mapped, label: `${truncate(dir, 18)} (${count})`,
          kind: "cluster", path: dir, line: 1, color: "#3d5370", size: 42,
          notebook: notebookCount > 0,
        },
      });
    } else {
      const deg = degree.get(mapped) || 0;
      const size = Math.min(34, Math.max(18, 16 + Math.sqrt(deg) * 3.5));
      const classes = [];
      const isNotebook = String(node.path || "").endsWith(".ipynb") || node.kind === "notebook" || node.notebook === true;
      if (isNotebook) classes.push("notebook");
      if (showChanges && delta) {
        if (diff.removedNodes.has(node.id)) classes.push("removed");
        else if (diff.addedNodes.has(node.id)) classes.push("added");
        else if (diff.changedNodes.has(node.id)) classes.push("changed");
      }
      elements.push({
        data: {
          id: node.id,
          label: `${isNotebook ? "◈ " : ""}${truncate(node.name || node.path, 22)}`,
          fullName: node.name || node.path,
          kind: node.kind, path: node.path, line: node.line,
          color: isNotebook ? NODE_COLORS.notebook : (NODE_COLORS[node.kind] || "#7b8fa8"),
          size: Math.round(size),
          degree: deg,
          notebook: isNotebook,
        },
        classes: classes.join(" "),
      });
    }
  }

  const seenEdges = new Set();
  let index = 0;
  const edgeCap = 600;
  for (const edge of allEdges) {
    if (mode !== "symbols" && edge.relation === "CONTAINS") continue;
    if (!map.has(edge.source) || !map.has(edge.target)) continue;
    const source = map.get(edge.source);
    const target = map.get(edge.target);
    if (source === target) continue;
    const key = `${source}|${edge.relation}|${target}|${edge.__removed ? "r" : "a"}`;
    if (seenEdges.has(key)) continue;
    seenEdges.add(key);
    const classes = [];
    if (showChanges && delta) {
      if (edge.__removed) classes.push("removed");
      else if (diff.addedEdges.has(edgeKey(edge))) classes.push("added");
    }
    elements.push({
      data: {
        id: `e${index++}`, source, target, relation: edge.relation,
        path: edge.path, line: edge.line, method: edge.method,
        bucket: edgeBucket(edge), ecolor: EDGE_COLORS[edge.relation] || "#8094ad",
      },
      classes: classes.join(" "),
    });
    if (index >= edgeCap) break;
  }
  return elements;
}
