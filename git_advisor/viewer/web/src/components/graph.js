import { el, middleTruncate } from "./dom.js";
import { Graph3DRenderer } from "./graph3d.js";

const EDGE_COLORS = {
  REQUESTS: "#63b7df", HANDLED_BY: "#52dbc8", USES_MODEL: "#e0b46f", MAPS_TO: "#e0b46f",
  SENDS: "#8aa8ee", CALLS: "#8ea4dd", IMPORTS: "#9fb4ce", CONTAINS: "#71869f",
  INHERITS: "#c79cff", REFERENCES: "#63d8d0",
};

const NODE_COLORS = {
  function: "#6fa8ff", class: "#bb9eeb", request: "#72c7fc", endpoint: "#52dbc8",
  application: "#82b4ea", router: "#89aaff", orm_model: "#ffc982", table: "#e7a876",
  module: "#8e8dd8", file: "#8fa8c5", symlink: "#8fb785", submodule: "#d99cc0", symbol: "#6fdde4",
};

const DIFF_COLORS = {
  added: "#45c98a",
  changed: "#e8b54a",
  removed: "#ff6b78",
};

function edgeBucket(edge) {
  const method = String(edge.method || "").toLowerCase();
  if (method.includes("scip")) return "scip";
  if (method.includes("heuristic") || method.includes("git-tree")) return "heuristic";
  return "ast";
}

function edgeKey(edge) {
  return `${edge.source}|${edge.relation}|${edge.target}`;
}

export class GraphView {
  constructor(container, { onSelect, onExpand, onNavChange } = {}) {
    this.container = container;
    this.onSelect = onSelect || (() => {});
    this.onExpand = onExpand || (() => {});
    this.onNavChange = onNavChange || (() => {});
    this.cy = null;
    this.cyHost = null;
    this.view3d = null;
    this.dimension = "3d";
    this.edgeFilter = "";
    this.theme = "dark";
    this.lastElements = [];
    this.navStack = [];
    this.observer = null;
    this.expanded = new Set();
    this.expandAllFlag = false;
    this.mode = "files";
    this.showChanges = true;
    this.diffOnly = false;
    this.focusId = null;
    this.focusHops = 1;
    this.lastRecord = null;
    this.lastOverlays = {};
  }

  mount() {
    if (this.cy) return;
    const cytoscape = globalThis.cytoscape;
    if (!cytoscape) {
      this.container.append(el("div", { class: "empty", text: "Graph library failed to load." }));
      return;
    }
    this.cyHost = el("div", { class: "graph-2d-host" });
    this.container.append(this.cyHost);
    const ext = globalThis.cytoscapeDagre;
    if (ext && !cytoscape.__dagreRegistered) {
      try { cytoscape.use(ext); cytoscape.__dagreRegistered = true; } catch { /* fallback layout */ }
    }
    const style = getComputedStyle(document.documentElement);
    const text = style.getPropertyValue("--text").trim() || "#e7edf5";
    const border = style.getPropertyValue("--border").trim() || "#2b3542";
    const surface = style.getPropertyValue("--surface").trim() || "#0c1016";
    this.cy = cytoscape({
      container: this.cyHost,
      elements: [],
      wheelSensitivity: 0.2,
      style: [
        {
          selector: "node",
          style: {
            "background-color": "data(color)", "border-color": border, "border-width": 1.2,
            "label": "data(label)", "font-size": 11, "font-family": "Segoe UI, system-ui, sans-serif",
            "color": text, "text-valign": "bottom", "text-halign": "center",
            "text-justification": "center", "text-margin-y": 6, "text-background-color": surface,
            "text-background-opacity": 0.92, "text-background-shape": "roundrectangle",
            "text-background-padding": 3, "text-wrap": "wrap", "text-max-width": 135,
            "text-overflow-wrap": "anywhere", "min-zoomed-font-size": 8, "font-weight": 600,
            "width": "data(size)", "height": "data(size)",
          },
        },
        {
          selector: "edge",
          style: {
            "width": 1.5, "line-color": "data(ecolor)", "target-arrow-color": "data(ecolor)",
            "target-arrow-shape": "triangle", "curve-style": "bezier", "arrow-scale": 0.8, "opacity": 0.82,
          },
        },
        { selector: 'edge[bucket = "scip"]', style: { "width": 2.5, "line-color": "#52dbc8", "target-arrow-color": "#52dbc8" } },
        { selector: 'edge[bucket = "heuristic"]', style: { "line-style": "dashed", "line-dash-pattern": [6, 4] } },
        { selector: "node.added", style: { "border-color": DIFF_COLORS.added, "border-width": 3.5 } },
        { selector: "node.changed", style: { "border-color": DIFF_COLORS.changed, "border-width": 3.5 } },
        { selector: "node.removed", style: { "border-color": DIFF_COLORS.removed, "border-width": 2.5, "border-style": "dashed", "opacity": 0.72 } },
        { selector: "edge.added", style: { "line-color": DIFF_COLORS.added, "target-arrow-color": DIFF_COLORS.added, "width": 2.6, "opacity": 1 } },
        { selector: "edge.removed", style: { "line-color": DIFF_COLORS.removed, "target-arrow-color": DIFF_COLORS.removed, "line-style": "dashed", "opacity": 0.75 } },
        { selector: "node.dimmed", style: { "opacity": 0.16 } },
        { selector: "edge.dimmed", style: { "opacity": 0.1 } },
        { selector: "node.god", style: { "border-color": "#e8b54a", "border-width": 3.5 } },
        { selector: "node.bridge", style: { "border-color": "#ff6b78", "border-width": 3.5 } },
        { selector: "node.cycle", style: { "border-color": "#bb9eeb", "border-width": 3.5 } },
        { selector: "node.blast", style: { "border-color": "#6aa9ff", "border-width": 3.5 } },
        { selector: "node.witness", style: { "border-color": "#45c98a", "border-width": 4 } },
        { selector: "node:selected", style: { "border-color": "#ffffff", "border-width": 4 } },
        {
          selector: 'node[kind = "cluster"]',
          style: {
            "shape": "round-rectangle", "background-color": "#33445c", "width": 44, "height": 28,
            "font-size": 11, "text-valign": "bottom", "text-margin-y": 6,
          },
        },
      ],
      layout: { name: "grid" },
    });
    this.cy.on("tap", "node", (event) => {
      const node = event.target;
      this.onSelect({ id: node.id(), ...node.data() });
    });
    this.cy.on("dbltap", "node", (event) => {
      this._handleDblClick(String(event.target.id()));
    });
    this.cy.on("mouseover", "node", (event) => {
      const node = event.target;
      const neighborhood = node.closedNeighborhood();
      this.cy.elements().difference(neighborhood).addClass("dimmed");
      neighborhood.nodes().style("text-opacity", 1);
    });
    this.cy.on("mouseout", "node", () => {
      this.cy.elements().removeClass("dimmed");
      this._sync2dLabelVisibility();
    });
    this.cy.on("zoom", () => this._sync2dLabelVisibility());
    this.view3d = new Graph3DRenderer(this.container, {
      onSelect: (node) => this.onSelect(node),
      onDblClick: (id) => this._handleDblClick(id),
    });
    this.setDimension(this.dimension);
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(this.container);
  }

  _sync2dLabelVisibility() {
    if (!this.cy) return;
    const zoom = this.cy.zoom();
    this.cy.nodes().forEach((n) => {
      const keep = zoom >= 0.36 || n.selected() || n.hasClass("added") || n.hasClass("changed") || n.hasClass("removed")
        || n.hasClass("god") || n.hasClass("bridge") || n.hasClass("cycle") || n.hasClass("blast") || n.hasClass("witness");
      n.style("text-opacity", keep ? 1 : 0);
    });
  }

  _snapshotNav() {
    return {
      mode: this.mode,
      expanded: [...this.expanded],
      expandAllFlag: this.expandAllFlag,
      focusId: this.focusId,
      focusHops: this.focusHops,
      diffOnly: this.diffOnly,
    };
  }

  _pushNav() {
    const snap = this._snapshotNav();
    const prev = this.navStack[this.navStack.length - 1];
    if (prev && JSON.stringify(prev) === JSON.stringify(snap)) return;
    this.navStack.push(snap);
    if (this.navStack.length > 30) this.navStack.shift();
  }

  _restoreNav(snap) {
    this.mode = snap.mode;
    this.expanded = new Set(snap.expanded || []);
    this.expandAllFlag = Boolean(snap.expandAllFlag);
    this.focusId = snap.focusId || null;
    this.focusHops = snap.focusHops || 1;
    this.diffOnly = Boolean(snap.diffOnly);
    if (this.lastRecord) this._applyElements(this.lastRecord, this.lastOverlays || {});
    this.onExpand();
    this.onNavChange();
  }

  canGoBack() {
    return this.navStack.length > 0;
  }

  goBack() {
    if (!this.navStack.length) return false;
    const snap = this.navStack.pop();
    this._restoreNav(snap);
    return true;
  }

  canGoUp() {
    return Boolean(this.focusId || this.expandAllFlag || this.expanded.size > 0 || this.diffOnly || this.mode !== "modules");
  }

  goUp() {
    if (!this.canGoUp()) return false;
    this._pushNav();
    if (this.focusId) {
      this.focusId = null;
    } else if (this.diffOnly) {
      this.diffOnly = false;
    } else if (this.expandAllFlag) {
      this.expandAllFlag = false;
    } else if (this.expanded.size > 0) {
      // Collapse the deepest expanded directory first
      const list = [...this.expanded].sort((a, b) => b.split("/").length - a.split("/").length);
      this.expanded.delete(list[0]);
    } else if (this.mode === "symbols") {
      this.mode = "files";
    } else if (this.mode === "files") {
      this.mode = "modules";
    }
    if (this.lastRecord) this._applyElements(this.lastRecord, this.lastOverlays || {});
    this.onExpand();
    this.onNavChange();
    return true;
  }

  getBreadcrumbs() {
    const modeLabel = this.mode === "modules" ? "Modules" : (this.mode === "symbols" ? "Symbols" : "Files");
    const crumbs = [{ label: modeLabel, action: () => this.collapseAll() }];
    if (this.expandAllFlag) {
      crumbs.push({ label: "All expanded", action: () => {} });
    } else if (this.expanded.size > 0) {
      const dirs = [...this.expanded].sort((a, b) => a.split("/").length - b.split("/").length);
      for (const dir of dirs) {
        crumbs.push({
          label: dir,
          action: () => {
            this._pushNav();
            this.focusId = null;
            this.expandAllFlag = false;
            this.expanded = new Set(dirs.filter((d) => d === dir || dir.startsWith(`${d}/`)));
            if (this.lastRecord) this._applyElements(this.lastRecord, this.lastOverlays || {});
            this.onExpand();
            this.onNavChange();
          },
        });
      }
    }
    if (this.diffOnly) {
      crumbs.push({ label: "Diff only", action: () => {} });
    }
    if (this.focusId) {
      const target = (this.lastRecord?.nodes || []).find((n) => n.id === this.focusId);
      const name = target ? (target.name || target.path) : this.focusId;
      crumbs.push({ label: `Focus: ${middleTruncate(name, 24)} (${this.focusHops}-hop)`, action: () => {} });
    }
    return crumbs;
  }

  _handleDblClick(id) {
    if (id.startsWith("cluster:")) {
      this._pushNav();
      const dir = id.slice("cluster:".length);
      if (this.expanded.has(dir)) this.expanded.delete(dir); else this.expanded.add(dir);
      this.expandAllFlag = false;
      this._applyElements(this.lastRecord, this.lastOverlays);
      this.onExpand();
      this.onNavChange();
    } else {
      this.setFocus(id, 1);
      this.onExpand();
    }
  }

  _collectDiffSets(delta) {
    const addedNodes = new Set((delta?.added_nodes || []).map((n) => n.id));
    const removedNodes = new Map((delta?.removed_nodes || []).map((n) => [n.id, n]));
    const changedNodes = new Set((delta?.changed_nodes || []).map((item) => item.after?.id || item.before?.id).filter(Boolean));
    const addedEdges = new Set((delta?.added_edges || []).map(edgeKey));
    const removedEdges = (delta?.removed_edges || []);
    return { addedNodes, removedNodes, changedNodes, addedEdges, removedEdges };
  }

  _neighborhoodIds(focusId, edges, hops) {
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

  _elementsFor(record, overlays = {}) {
    const delta = record.delta || null;
    const diff = this._collectDiffSets(delta);
    const allNodes = [...(record.nodes || [])];
    const allNodeIds = new Set(allNodes.map((n) => n.id));
    const allEdges = [...(record.edges || [])];

    // Inject removed ghost nodes & edges when viewing diff
    if (this.showChanges && delta) {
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

    // Determine visible node pool by mode
    let base;
    if (this.mode === "symbols") {
      base = allNodes.filter((n) => n.kind !== "module");
    } else if (this.mode === "modules") {
      base = allNodes.filter((n) => n.kind === "module");
    } else {
      base = allNodes.filter((n) => n.kind === "file" || n.kind === "symlink" || n.kind === "submodule" || diff.removedNodes.has(n.id));
    }

    // Apply focus (ego-graph) or diffOnly filter
    if (this.focusId && allNodeIds.has(this.focusId)) {
      const keep = this._neighborhoodIds(this.focusId, allEdges, this.focusHops);
      base = allNodes.filter((n) => keep.has(n.id));
    } else if (this.diffOnly && delta) {
      const touched = new Set([
        ...diff.addedNodes, ...diff.changedNodes, ...diff.removedNodes.keys(),
      ]);
      for (const edge of allEdges) {
        if (edge.__removed || diff.addedEdges.has(edgeKey(edge))) {
          touched.add(edge.source);
          touched.add(edge.target);
        }
      }
      base = allNodes.filter((n) => touched.has(n.id));
    }

    // Smart clustering: ONLY when not focused, not diffOnly, not expandAll, and node count is large
    const shouldCluster = (
      !this.focusId && !this.diffOnly && !this.expandAllFlag
      && this.mode !== "modules" && base.length > 75
    );
    const groupOf = (node) => {
      const path = String(node.path || node.name || ".").replaceAll("\\", "/");
      const parts = path.split("/").filter(Boolean);
      if (parts.length <= 1) return "root";
      const first = parts[0];
      if (this.expanded.has(first) && parts.length > 2) return `${first}/${parts[1]}`;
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
        if ((groups.get(key) || []).length > 2 && !this.expanded.has(key)) {
          map.set(node.id, `cluster:${key}`);
          continue;
        }
      }
      map.set(node.id, node.id);
    }

    // Degree-based node sizing for instant visual hierarchy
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
        elements.push({
          data: {
            id: mapped, label: `${middleTruncate(dir, 18)} (${count})`,
            kind: "cluster", path: dir, line: 1, color: "#3d5370", size: 42,
          },
        });
      } else {
        const deg = degree.get(mapped) || 0;
        const size = Math.min(34, Math.max(18, 16 + Math.sqrt(deg) * 3.5));
        const classes = [];
        if (this.showChanges && delta) {
          if (diff.removedNodes.has(node.id)) classes.push("removed");
          else if (diff.addedNodes.has(node.id)) classes.push("added");
          else if (diff.changedNodes.has(node.id)) classes.push("changed");
        }
        elements.push({
          data: {
            id: node.id,
            label: middleTruncate(node.name || node.path, 22),
            fullName: node.name || node.path,
            kind: node.kind, path: node.path, line: node.line,
            color: NODE_COLORS[node.kind] || "#7b8fa8",
            size: Math.round(size),
            degree: deg,
          },
          classes: classes.join(" "),
        });
      }
    }

    const seenEdges = new Set();
    let index = 0;
    const edgeCap = 600;
    for (const edge of allEdges) {
      if (this.mode !== "symbols" && edge.relation === "CONTAINS") continue;
      if (!map.has(edge.source) || !map.has(edge.target)) continue;
      const source = map.get(edge.source);
      const target = map.get(edge.target);
      if (source === target) continue;
      const key = `${source}|${edge.relation}|${target}|${edge.__removed ? "r" : "a"}`;
      if (seenEdges.has(key)) continue;
      seenEdges.add(key);
      const classes = [];
      if (this.showChanges && delta) {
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

  _applyElements(record, overlays = {}) {
    if (!this.cy) return;
    this.lastRecord = record;
    this.lastOverlays = overlays;
    const elements = this._elementsFor(record || { nodes: [], edges: [] }, overlays);
    this.lastElements = elements;
    this.cy.elements().remove();
    this.cy.add(elements);
    this.applyOverlays(overlays);
    this.setEdgeFilter(this.edgeFilter);
    if (this.view3d) {
      this.view3d.setData(elements, overlays);
    }
    if (this.dimension === "2d") {
      this.cy.resize();
      this.relayout();
      this.cy.fit(undefined, 56);
    }
  }

  render(record, overlays = {}) {
    this.mount();
    if (!this.cy) return;
    if (!this.lastRecord || record.revision !== this.lastRecord.revision) {
      this.expanded.clear();
      this.navStack = [];
    }
    this._applyElements(record, overlays);
    this.onNavChange();
  }

  setMode(mode) {
    const next = mode || "files";
    if (next !== this.mode) this._pushNav();
    this.mode = next;
    this.expandAllFlag = false;
    if (this.lastRecord) this._applyElements(this.lastRecord, this.lastOverlays || {});
    this.onNavChange();
  }

  setDiffOptions({ showChanges, diffOnly }) {
    if (typeof diffOnly === "boolean" && diffOnly !== this.diffOnly) this._pushNav();
    if (typeof showChanges === "boolean") this.showChanges = showChanges;
    if (typeof diffOnly === "boolean") this.diffOnly = diffOnly;
    if (this.lastRecord) this._applyElements(this.lastRecord, this.lastOverlays || {});
    this.onNavChange();
  }

  setFocus(id, hops = 1) {
    const nextId = id || null;
    if (nextId !== this.focusId || hops !== this.focusHops) this._pushNav();
    this.focusId = nextId;
    this.focusHops = hops;
    if (this.lastRecord) this._applyElements(this.lastRecord, this.lastOverlays || {});
    this.onNavChange();
  }

  expandAll() {
    if (!this.expandAllFlag) this._pushNav();
    this.expandAllFlag = true;
    if (this.lastRecord) this._applyElements(this.lastRecord, this.lastOverlays || {});
    this.onNavChange();
  }

  collapseAll() {
    if (this.expandAllFlag || this.expanded.size > 0 || this.focusId) this._pushNav();
    this.expandAllFlag = false;
    this.expanded.clear();
    this.focusId = null;
    if (this.lastRecord) this._applyElements(this.lastRecord, this.lastOverlays || {});
    this.onNavChange();
  }

  setDimension(dim) {
    this.dimension = dim === "2d" ? "2d" : "3d";
    if (this.cyHost) this.cyHost.hidden = this.dimension !== "2d";
    if (this.view3d) this.view3d.setVisible(this.dimension === "3d");
    if (this.dimension === "2d" && this.cy) {
      requestAnimationFrame(() => {
        if (!this.cy || this.dimension !== "2d") return;
        this.cy.resize();
        if (this.cy.nodes().length) {
          this.relayout();
        }
      });
    } else if (this.dimension === "3d" && this.view3d) {
      requestAnimationFrame(() => {
        if (!this.view3d || this.dimension !== "3d") return;
        this.view3d.resize();
        this.view3d.fit();
      });
    }
  }

  toggleAutoRotate(force) {
    return this.view3d ? this.view3d.toggleAutoRotate(force) : false;
  }

  setEdgeFilter(relation) {
    this.edgeFilter = relation || "";
    if (this.cy) {
      this.cy.edges().forEach((edge) => {
        edge.style("display", !this.edgeFilter || edge.data("relation") === this.edgeFilter ? "element" : "none");
      });
    }
    if (this.view3d) this.view3d.setEdgeFilter(this.edgeFilter);
  }

  applyOverlays(overlays = {}) {
    if (!this.cy) return;
    this.lastOverlays = overlays;
    this.cy.nodes().removeClass("god bridge cycle blast witness");
    const mark = (ids, cls) => {
      for (const id of ids || []) {
        const node = this.cy.getElementById(id);
        if (node.length) node.addClass(cls);
      }
    };
    mark(overlays.godNodes, "god");
    mark(overlays.bridges, "bridge");
    mark(overlays.cycles, "cycle");
    mark(overlays.blast, "blast");
    mark(overlays.witness, "witness");
    if (this.view3d) this.view3d.applyOverlays(overlays);
  }

  _separateOverlaps(nodeList, minDx = 165, minDy = 82, maxIter = 80) {
    if (!this.cy) return;
    const nodes = nodeList || this.cy.nodes().toArray();
    const n = nodes.length;
    if (n <= 1) return;
    const pos = nodes.map((node) => ({ node, ...node.position() }));
    for (let iter = 0; iter < maxIter; iter += 1) {
      let moved = false;
      for (let i = 0; i < n; i += 1) {
        for (let j = i + 1; j < n; j += 1) {
          let dx = pos[j].x - pos[i].x;
          let dy = pos[j].y - pos[i].y;
          if (Math.abs(dx) < minDx && Math.abs(dy) < minDy) {
            if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5) {
              const ang = ((i * 7 + j * 13) % 360) * (Math.PI / 180);
              dx = Math.cos(ang) * 10;
              dy = Math.sin(ang) * 10;
            }
            const overlapX = minDx - Math.abs(dx);
            const overlapY = minDy - Math.abs(dy);
            if (overlapX / minDx < overlapY / minDy) {
              const push = (overlapX * 0.55) * (dx >= 0 ? 1 : -1);
              pos[i].x -= push;
              pos[j].x += push;
            } else {
              const push = (overlapY * 0.55) * (dy >= 0 ? 1 : -1);
              pos[i].y -= push;
              pos[j].y += push;
            }
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    this.cy.batch(() => {
      for (const item of pos) item.node.position({ x: item.x, y: item.y });
    });
  }

  _arrangeIsolatedGrid(isolated, connected) {
    if (!isolated.length) return;
    const colGap = 175;
    const rowGap = 86;
    const cols = Math.max(4, Math.min(10, Math.ceil(Math.sqrt(isolated.length * 1.6))));
    let startX = 0;
    let startY = 0;
    if (connected.length) {
      let minX = Infinity;
      let maxY = -Infinity;
      for (const node of connected) {
        const p = node.position();
        if (p.x < minX) minX = p.x;
        if (p.y > maxY) maxY = p.y;
      }
      startX = Number.isFinite(minX) ? minX : 0;
      startY = Number.isFinite(maxY) ? maxY + 150 : 0;
    }
    this.cy.batch(() => {
      isolated.forEach((node, idx) => {
        const col = idx % cols;
        const row = Math.floor(idx / cols);
        node.position({ x: startX + col * colGap, y: startY + row * rowGap });
      });
    });
  }

  relayout() {
    if (this.dimension === "3d" && this.view3d) {
      this.view3d.relayout();
      return;
    }
    if (!this.cy) return;
    this.cy.resize();
    const allNodes = this.cy.nodes();
    if (!allNodes.length) return;
    const connected = allNodes.filter((n) => n.connectedEdges().length > 0);
    const isolated = allNodes.filter((n) => n.connectedEdges().length === 0);

    if (connected.length > 0) {
      const sub = connected.union(connected.edgesWith(connected));
      const useDagre = connected.length <= 60;
      const options = useDagre
        ? {
          name: "dagre", rankDir: "LR", nodeSep: 88, rankSep: 140, edgeSep: 32,
          nodeDimensionsIncludeLabels: true, animate: false, fit: false, padding: 56,
        }
        : {
          name: "cose", animate: false, fit: false, padding: 56,
          nodeRepulsion: () => 850000, idealEdgeLength: () => 180, edgeElasticity: () => 80,
          nodeOverlap: 60, componentSpacing: 160, gravity: 0.2, numIter: 1000,
        };
      try {
        const layout = sub.layout(options);
        if (layout && layout.run) layout.run();
      } catch {
        sub.layout({ name: "breadthfirst", directed: true, spacingFactor: 1.5, animate: false, nodeDimensionsIncludeLabels: true }).run();
      }
      this._separateOverlaps(connected.toArray(), 165, 82, 80);
    }

    if (isolated.length > 0) {
      this._arrangeIsolatedGrid(isolated.toArray(), connected.toArray());
    }

    this.cy.fit(undefined, 56);
    this._sync2dLabelVisibility();
  }

  applyTheme(theme) {
    this.theme = theme === "light" ? "light" : "dark";
    if (this.view3d) this.view3d.applyTheme(this.theme);
    if (!this.cy) return;
    const color = theme === "light" ? "#102033" : "#f5f8fc";
    const surface = theme === "light" ? "#ffffff" : "#131922";
    const border = theme === "light" ? "#9aa8ba" : "#5b6b80";
    this.cy.style().selector("node")
      .style({ "color": color, "text-background-color": surface, "border-color": border }).update();
  }

  fit() {
    if (this.dimension === "3d" && this.view3d) { this.view3d.fit(); return; }
    if (this.cy) this.cy.fit(this.cy.elements(), 48);
  }
  center() {
    if (this.dimension === "3d" && this.view3d) { this.view3d.center(); return; }
    if (this.cy) { this.cy.center(); this.cy.fit(undefined, 56); }
  }
  zoomBy(factor) {
    if (this.dimension === "3d" && this.view3d) { this.view3d.zoomBy(factor); return; }
    if (this.cy) this.cy.zoom({ level: this.cy.zoom() * factor, renderedPosition: { x: this.cy.width() / 2, y: this.cy.height() / 2 } });
  }
  select(id) {
    if (!this.cy) return;
    let node = this.cy.getElementById(id);
    if (!node.length && this.lastRecord) {
      this.setFocus(id, 1);
      node = this.cy.getElementById(id);
    }
    if (node.length) {
      this.cy.elements().unselect();
      node.select();
      this.cy.center(node);
    }
    if (this.view3d) this.view3d.select(id);
  }
  highlight(ids) { this.applyOverlays({ witness: ids }); }
  resize() {
    if (this.cy && this.dimension === "2d") this.cy.resize();
    if (this.view3d && this.dimension === "3d") this.view3d.resize();
  }
}
