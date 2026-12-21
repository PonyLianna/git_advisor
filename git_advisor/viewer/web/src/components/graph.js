import { el, middleTruncate } from "./dom.js";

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

function edgeBucket(edge) {
  const method = String(edge.method || "").toLowerCase();
  if (method.includes("scip")) return "scip";
  if (method.includes("heuristic") || method.includes("git-tree")) return "heuristic";
  return "ast";
}

export class GraphView {
  constructor(container, { onSelect } = {}) {
    this.container = container;
    this.onSelect = onSelect || (() => {});
    this.cy = null;
    this.observer = null;
  }

  mount() {
    if (this.cy) return;
    const cytoscape = globalThis.cytoscape;
    if (!cytoscape) {
      this.container.append(el("div", { class: "empty", text: "Graph library failed to load." }));
      return;
    }
    const ext = globalThis.cytoscapeDagre;
    if (ext && !cytoscape.__dagreRegistered) {
      try { cytoscape.use(ext); cytoscape.__dagreRegistered = true; } catch { /* fallback layout below */ }
    }
    const style = getComputedStyle(document.documentElement);
    const text = style.getPropertyValue("--text").trim() || "#e7edf5";
    const border = style.getPropertyValue("--border").trim() || "#2b3542";
    const surface = style.getPropertyValue("--surface").trim() || "#0c1016";
    this.cy = cytoscape({
      container: this.container,
      elements: [],
      wheelSensitivity: 0.2,
      style: [
        {
          selector: "node",
          style: {
            "background-color": "data(color)", "border-color": border, "border-width": 1,
            "label": "data(label)", "font-size": 11, "font-family": "Segoe UI, system-ui, sans-serif",
            "color": text, "text-valign": "bottom", "text-halign": "center",
            "text-justification": "center", "text-margin-y": 7, "text-background-color": surface,
            "text-background-opacity": 1, "text-background-shape": "roundrectangle",
            "text-background-padding": 5, "text-wrap": "wrap", "text-max-width": 120,
            "text-overflow-wrap": "anywhere", "min-zoomed-font-size": 12, "font-weight": 600,
            "width": "data(size)", "height": "data(size)",
          },
        },
        {
          selector: "edge",
          style: {
            "width": 1.4, "line-color": "data(ecolor)", "target-arrow-color": "data(ecolor)",
            "target-arrow-shape": "triangle", "curve-style": "bezier", "arrow-scale": 0.8, "opacity": 0.85,
          },
        },
        { selector: 'edge[bucket = "scip"]', style: { "width": 2.4, "line-color": "#52dbc8", "target-arrow-color": "#52dbc8" } },
        { selector: 'edge[bucket = "heuristic"]', style: { "line-style": "dashed", "line-dash-pattern": [6, 4] } },
        { selector: "node.dimmed", style: { "opacity": 0.2 } },
        { selector: "edge.dimmed", style: { "opacity": 0.15 } },
        { selector: "node.god", style: { "border-color": "#e8b54a", "border-width": 3 } },
        { selector: "node.bridge", style: { "border-color": "#ff6b78", "border-width": 3 } },
        { selector: "node.cycle", style: { "border-color": "#bb9eeb", "border-width": 3 } },
        { selector: "node.blast", style: { "border-color": "#6aa9ff", "border-width": 3 } },
        { selector: "node.witness", style: { "border-color": "#45c98a", "border-width": 4 } },
        { selector: "node:selected", style: { "border-color": "#ffffff", "border-width": 4 } },
        { selector: 'node[kind = "cluster"]', style: { "shape": "round-rectangle", "background-color": "#33445c", "width": 40, "height": 26, "font-size": 11, "text-valign": "bottom", "text-margin-y": 7 } },
      ],
      layout: { name: "grid" },
    });
    this.expanded = new Set();
    this.mode = "architecture";
    this.lastRecord = null;
    this.cy.on("tap", "node", (event) => {
      const node = event.target;
      this.onSelect({ id: node.id(), ...node.data() });
    });
    this.cy.on("dbltap", "node", (event) => {
      const id = String(event.target.id());
      if (!id.startsWith("cluster:")) return;
      const dir = id.slice("cluster:".length);
      if (this.expanded.has(dir)) this.expanded.delete(dir); else this.expanded.add(dir);
      this._applyElements(this.lastRecord, this.lastOverlays);
    });
    this.cy.on("mouseover", "node", (event) => {
      const node = event.target;
      const neighborhood = node.closedNeighborhood();
      this.cy.elements().difference(neighborhood).addClass("dimmed");
    });
    this.cy.on("mouseout", "node", () => this.cy.elements().removeClass("dimmed"));
    this.cy.on("zoom", () => {
      // LOD: hide node labels when zoomed far out; Cytoscape min-zoomed-font-size handles readability.
      const zoom = this.cy.zoom();
      this.cy.nodes().style("text-opacity", zoom < 0.35 ? 0 : 1);
    });
    this.observer = new ResizeObserver(() => this.cy && this.cy.resize());
    this.observer.observe(this.container);
  }

  _elementsFor(record, mode) {
    const allNodes = record.nodes || [];
    const wanted = ["file", "module"];
    let base = mode === "all" ? allNodes : allNodes.filter((node) => wanted.includes(node.kind));
    const groupOf = (node) => {
      const path = node.path || node.name || ".";
      const parts = path.split("/").filter(Boolean);
      if (parts.length <= 1) return "root";
      const first = parts[0];
      if (this.expanded.has(first) && parts.length > 2) return `${first}/${parts[1]}`;
      return first;
    };
    const groups = new Map();
    for (const node of base) {
      const key = groupOf(node);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(node);
    }
    const map = new Map();
    const elements = [];
    const useClusters = base.length > 40;
    for (const node of base) {
      const key = groupOf(node);
      if (useClusters && groups.get(key).length > 1) map.set(node.id, `cluster:${key}`);
      else if (useClusters) map.set(node.id, `cluster:${key}`);
      else map.set(node.id, node.id);
    }
    const emitted = new Set();
    for (const node of base) {
      const mapped = map.get(node.id);
      if (emitted.has(mapped)) continue;
      emitted.add(mapped);
      if (mapped.startsWith("cluster:")) {
        const dir = mapped.slice("cluster:".length);
        elements.push({ data: { id: mapped, label: `${middleTruncate(dir, 18)} (${(groups.get(dir) || []).length})`, kind: "cluster", path: dir, line: 1, color: "#3d5370", size: 40 } });
      } else {
        elements.push({ data: { id: node.id, label: middleTruncate(node.name, 18), kind: node.kind, path: node.path, line: node.line, color: NODE_COLORS[node.kind] || "#7b8fa8", size: 20 } });
      }
    }
    const seenEdges = new Set();
    let index = 0;
    for (const edge of record.edges || []) {
      if (!map.has(edge.source) || !map.has(edge.target)) continue;
      const source = map.get(edge.source);
      const target = map.get(edge.target);
      if (source === target) continue;
      const key = `${source}|${edge.relation}|${target}`;
      if (seenEdges.has(key)) continue;
      seenEdges.add(key);
      elements.push({ data: { id: `e${index++}`, source, target, relation: edge.relation, path: edge.path, line: edge.line, method: edge.method, bucket: edgeBucket(edge), ecolor: EDGE_COLORS[edge.relation] || "#8094ad" } });
    }
    return elements;
  }

  _applyElements(record, overlays = {}) {
    if (!this.cy) return;
    this.lastRecord = record;
    this.lastOverlays = overlays;
    const elements = this._elementsFor(record || { nodes: [], edges: [] }, this.mode);
    this.cy.elements().remove();
    this.cy.add(elements);
    this.applyOverlays(overlays);
    this.cy.resize();
    this.relayout();
    this.cy.fit(undefined, 70);
    if (this.cy.zoom() < 0.8) {
      this.cy.zoom(0.8);
      this.cy.center();
    }
  }

  render(record, overlays = {}) {
    this.mount();
    if (!this.cy) return;
    if (this.lastRecord && record.revision === this.lastRecord.revision) {
      this._applyElements(record, overlays);
    } else {
      this.expanded.clear();
      this._applyElements(record, overlays);
    }
  }

  setMode(mode) {
    this.mode = mode || "architecture";
    if (this.lastRecord) this._applyElements(this.lastRecord, this.lastOverlays || {});
  }

  applyOverlays(overlays = {}) {
    if (!this.cy) return;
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
  }

  relayout() {
    if (!this.cy) return;
    const options = { name: "dagre", rankDir: "TB", nodeSep: 55, rankSep: 95, animate: false, fit: true, padding: 40 };
    try {
      const layout = this.cy.layout(options);
      if (layout && layout.run) { layout.run(); return; }
    } catch { /* dagre unavailable */ }
    this.cy.layout({ name: "breadthfirst", directed: true, spacingFactor: 1.2, animate: false, nodeDimensionsIncludeLabels: true }).run();
  }

  applyTheme(theme) {
    if (!this.cy) return;
    const color = theme === "light" ? "#102033" : "#f5f8fc";
    const surface = theme === "light" ? "#ffffff" : "#131922";
    const border = theme === "light" ? "#9aa8ba" : "#5b6b80";
    this.cy.style().selector("node")
      .style({ "color": color, "text-background-color": surface, "border-color": border }).update();

  }

  fit() { if (this.cy) this.cy.fit(this.cy.elements(), 36); }
  center() { if (this.cy) { this.cy.center(); this.cy.fit(undefined, 48); } }
  zoomBy(factor) { if (this.cy) this.cy.zoom({ level: this.cy.zoom() * factor, renderedPosition: { x: this.cy.width() / 2, y: this.cy.height() / 2 } }); }
  select(id) { if (this.cy) { const node = this.cy.getElementById(id); if (node.length) { this.cy.elements().unselect(); node.select(); this.cy.center(node); } } }
  highlight(ids) { if (this.cy) this.applyOverlays({ witness: ids }); }
  resize() { if (this.cy) this.cy.resize(); }
}
