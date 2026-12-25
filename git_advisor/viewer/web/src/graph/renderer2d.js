/** Modular Cytoscape 2D renderer facade using the shared pure graph model. */
import { el } from "../components/dom.js";

export class Graph2DRenderer {
  constructor(container, { onSelect, onDblClick } = {}) {
    this.container = container;
    this.onSelect = onSelect || (() => {});
    this.onDblClick = onDblClick || (() => {});
    this.cy = null;
    this.host = null;
    this.theme = "dark";
  }

  mount() {
    if (this.cy) return this.cy;
    const cytoscape = globalThis.cytoscape;
    if (!cytoscape) {
      this.container.append(el("div", { class: "empty", text: "Graph library failed to load." }));
      return null;
    }
    this.host = el("div", { class: "graph-2d-host" });
    this.container.append(this.host);
    const ext = globalThis.cytoscapeDagre;
    if (ext && !cytoscape.__dagreRegistered) {
      try { cytoscape.use(ext); cytoscape.__dagreRegistered = true; } catch { /* optional */ }
    }
    const style = getComputedStyle(document.documentElement);
    const text = style.getPropertyValue("--text").trim() || "#e7edf5";
    const border = style.getPropertyValue("--border").trim() || "#2b3542";
    const surface = style.getPropertyValue("--surface").trim() || "#0c1016";
    this.cy = cytoscape({
      container: this.host,
      elements: [],
      wheelSensitivity: 0.2,
      textureOnViewport: true,
      hideEdgesOnViewport: false,
      style: [
        { selector: "node", style: {
          "background-color": "data(color)", "border-color": border, "border-width": 1.2,
          "label": "data(label)", "font-size": 11, "font-family": "Segoe UI, system-ui, sans-serif",
          "color": text, "text-valign": "bottom", "text-halign": "center", "text-margin-y": 6,
          "text-background-color": surface, "text-background-opacity": 0.92,
          "text-background-shape": "roundrectangle", "text-background-padding": 3,
          "text-wrap": "wrap", "text-max-width": 135, "min-zoomed-font-size": 8, "font-weight": 600,
          "width": "data(size)", "height": "data(size)",
        } },
        { selector: "edge", style: {
          "width": 1.5, "line-color": "data(ecolor)", "target-arrow-color": "data(ecolor)",
          "target-arrow-shape": "triangle", "curve-style": "bezier", "arrow-scale": 0.8, "opacity": 0.82,
        } },
        { selector: 'edge[bucket = "scip"]', style: { "width": 2.5, "line-color": "#52dbc8", "target-arrow-color": "#52dbc8" } },
        { selector: 'edge[bucket = "heuristic"]', style: { "line-style": "dashed", "line-dash-pattern": [6, 4] } },
        { selector: "node.added", style: { "border-color": "#45c98a", "border-width": 3.5 } },
        { selector: "node.changed", style: { "border-color": "#e8b54a", "border-width": 3.5 } },
        { selector: "node.removed", style: { "border-color": "#ff6b78", "border-width": 2.5, "border-style": "dashed", "opacity": 0.72 } },
        { selector: "node.notebook", style: { "shape": "round-rectangle" } },
        { selector: "node.dimmed", style: { "opacity": 0.16 } },
        { selector: "edge.dimmed", style: { "opacity": 0.1 } },
        { selector: "node.god", style: { "border-color": "#e8b54a", "border-width": 3.5 } },
        { selector: "node.bridge", style: { "border-color": "#ff6b78", "border-width": 3.5 } },
        { selector: "node.cycle", style: { "border-color": "#bb9eeb", "border-width": 3.5 } },
        { selector: "node.blast", style: { "border-color": "#6aa9ff", "border-width": 3.5 } },
        { selector: "node.witness", style: { "border-color": "#45c98a", "border-width": 4 } },
        { selector: "node:selected", style: { "border-color": "#ffffff", "border-width": 4 } },
      ],
      layout: { name: "grid" },
    });
    this.cy.on("tap", "node", (event) => {
      const node = event.target;
      this.onSelect({ id: node.id(), ...node.data() });
    });
    this.cy.on("dbltap", "node", (event) => this.onDblClick(String(event.target.id())));
    return this.cy;
  }

  render(elements, { fit = true } = {}) {
    const cy = this.mount();
    if (!cy) return;
    cy.elements().remove();
    cy.add(elements || []);
    const edgeCount = (elements || []).filter((item) => item.data?.source && item.data?.target).length;
    cy.options().hideEdgesOnViewport = edgeCount > 120;
    cy.layout({ name: globalThis.cytoscapeDagre ? "dagre" : "cose", animate: false, fit, padding: 48 }).run();
  }

  applyOverlays(overlays = {}) {
    if (!this.cy) return;
    for (const cls of ["god", "bridge", "cycle", "blast", "witness"]) {
      const ids = new Set((overlays[`${cls}Nodes`] || overlays[cls] || []).map((item) => (typeof item === "string" ? item : item.id)).filter(Boolean));
      this.cy.nodes().forEach((node) => node.toggleClass(cls, ids.has(node.id())));
    }
  }

  setEdgeFilter(relation) {
    if (!this.cy) return;
    this.cy.edges().forEach((edge) => {
      const hide = relation && edge.data("relation") !== relation;
      edge.toggleClass("dimmed", Boolean(hide));
    });
  }

  select(id) {
    if (!this.cy) return;
    this.cy.elements().unselect();
    const node = this.cy.$id(id);
    if (node.length) node.select();
  }

  resize() { this.cy?.resize(); }
  fit() { this.cy?.fit(undefined, 56); }
  center() { this.cy?.center(); }
  zoomBy(factor) { if (this.cy) this.cy.zoom(this.cy.zoom() * factor); }
  applyTheme(theme) { this.theme = theme; }
}
