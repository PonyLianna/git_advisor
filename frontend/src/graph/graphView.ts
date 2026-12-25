/** Typed 2D Cytoscape + 3D Canvas GraphView with smooth cursor zoom, lazy sync, and non-blocking layouts. */
import cytoscape, { type Core, type NodeSingular } from "cytoscape";
import dagre from "cytoscape-dagre";
import type {
  GraphDimension,
  GraphLayoutMode,
  GraphMode,
  GraphNode,
  GraphOverlayState,
  GraphRecord,
  ThemeMode,
} from "../types/api";
import { middleTruncate } from "../utils/format";
import { buildGraphModel, DIFF_COLORS, type GraphElement } from "./model";
import { Graph3DRenderer } from "./renderer3d";

let dagreRegistered = false;
function ensureDagre(): void {
  if (!dagreRegistered) {
    cytoscape.use(dagre);
    dagreRegistered = true;
  }
}

export interface BreadcrumbItem {
  label: string;
  action: () => void;
}

export interface GraphCounts {
  shownNodes: number;
  shownEdges: number;
  totalCandidates: number;
  truncated: boolean;
}

interface NavSnapshot {
  mode: GraphMode;
  expanded: string[];
  expandAllFlag: boolean;
  focusId: string | null;
  focusHops: number;
  diffOnly: boolean;
}

interface GraphViewCallbacks {
  onSelect?: (node: GraphNode) => void;
  onExpand?: () => void;
  onNavChange?: () => void;
}

export class GraphView {
  private readonly container: HTMLElement;
  private readonly onSelect: (node: GraphNode) => void;
  private readonly onExpand: () => void;
  private readonly onNavChange: () => void;

  cy: Core | null = null;
  private cyHost: HTMLDivElement | null = null;
  private view3d: Graph3DRenderer | null = null;
  private observer: ResizeObserver | null = null;
  private wheelHandler: ((e: WheelEvent) => void) | null = null;

  dimension: GraphDimension = "3d";
  edgeFilter = "";
  theme: ThemeMode = "dark";
  mode: GraphMode = "files";
  layoutMode: GraphLayoutMode = "hierarchy";
  showChanges = true;
  diffOnly = false;
  focusId: string | null = null;
  focusHops = 1;

  private expanded = new Set<string>();
  private expandAllFlag = false;
  private navStack: NavSnapshot[] = [];
  private lastRecord: GraphRecord | null = null;
  private lastOverlays: GraphOverlayState = {};
  private lastElements: GraphElement[] = [];
  private lastMeta = { shownNodes: 0, shownEdges: 0, totalCandidates: 0, truncated: false };
  private dirty2d = false;
  private dirty3d = false;

  constructor(container: HTMLElement, callbacks: GraphViewCallbacks = {}) {
    this.container = container;
    this.onSelect = callbacks.onSelect ?? (() => {});
    this.onExpand = callbacks.onExpand ?? (() => {});
    this.onNavChange = callbacks.onNavChange ?? (() => {});
  }

  mount(): void {
    if (this.cy) return;
    ensureDagre();
    this.cyHost = document.createElement("div");
    this.cyHost.className = "graph-2d-host";
    this.container.append(this.cyHost);

    const style = getComputedStyle(document.documentElement);
    const text = style.getPropertyValue("--text").trim() || "#e7edf5";
    const border = style.getPropertyValue("--border").trim() || "#2b3542";
    const surface = style.getPropertyValue("--surface").trim() || "#0c1016";

    this.cy = cytoscape({
      container: this.cyHost,
      elements: [],
      // Custom cursor-centered smooth wheel zoom below (replaces sluggish native Cytoscape wheelSensitivity)
      userZoomingEnabled: false,
      minZoom: 0.08,
      maxZoom: 4.5,
      textureOnViewport: true,
      hideEdgesOnViewport: false,
      style: [
        {
          selector: "node",
          style: {
            "background-color": "data(color)",
            "border-color": border,
            "border-width": 1.2,
            label: "data(label)",
            "font-size": 11,
            "font-family": "Segoe UI, system-ui, sans-serif",
            color: text,
            "text-valign": "bottom",
            "text-halign": "center",
            "text-justification": "center",
            "text-margin-y": 6,
            "text-background-color": surface,
            "text-background-opacity": 0.92,
            "text-background-shape": "roundrectangle",
            "text-background-padding": "3px",
            "text-wrap": "wrap",
            "text-max-width": "135px",
            "text-overflow-wrap": "anywhere",
            "min-zoomed-font-size": 8,
            "font-weight": 600,
            width: "data(size)",
            height: "data(size)",
          },
        },
        {
          selector: "edge",
          style: {
            width: 1.5,
            "line-color": "data(ecolor)",
            "target-arrow-color": "data(ecolor)",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            "arrow-scale": 0.8,
            opacity: 0.82,
          },
        },
        { selector: 'edge[bucket = "scip"]', style: { width: 2.5, "line-color": "#52dbc8", "target-arrow-color": "#52dbc8" } },
        { selector: 'edge[bucket = "heuristic"]', style: { "line-style": "dashed", "line-dash-pattern": [6, 4] } },
        { selector: "node.added", style: { "border-color": DIFF_COLORS.added, "border-width": 3.5 } },
        { selector: "node.changed", style: { "border-color": DIFF_COLORS.changed, "border-width": 3.5 } },
        { selector: "node.removed", style: { "border-color": DIFF_COLORS.removed, "border-width": 2.5, "border-style": "dashed", opacity: 0.72 } },
        { selector: "edge.added", style: { "line-color": DIFF_COLORS.added, "target-arrow-color": DIFF_COLORS.added, width: 2.6, opacity: 1 } },
        { selector: "edge.removed", style: { "line-color": DIFF_COLORS.removed, "target-arrow-color": DIFF_COLORS.removed, "line-style": "dashed", opacity: 0.75 } },
        { selector: "node.dimmed", style: { opacity: 0.16 } },
        { selector: "edge.dimmed", style: { opacity: 0.1 } },
        { selector: "node.method-muted", style: { opacity: 0.22 } },
        { selector: "edge.method-muted", style: { opacity: 0.12 } },
        { selector: "node.god", style: { "border-color": "#e8b54a", "border-width": 3.5 } },
        { selector: "node.bridge", style: { "border-color": "#ff6b78", "border-width": 3.5 } },
        { selector: "node.cycle", style: { "border-color": "#bb9eeb", "border-width": 4 } },
        { selector: "node.blast", style: { "border-color": "#6aa9ff", "border-width": 4, "text-opacity": 1 } },
        { selector: "node.witness", style: { "border-color": "#45c98a", "border-width": 4.5, "text-opacity": 1 } },
        { selector: "edge.method-hit", style: { "line-color": "#6aa9ff", "target-arrow-color": "#6aa9ff", width: 2.4, opacity: 0.95 } },
        { selector: "node:selected", style: { "border-color": "#ffffff", "border-width": 4 } },
        {
          selector: 'node[kind = "cluster"]',
          style: {
            shape: "round-rectangle",
            "background-color": "#33445c",
            width: 44,
            height: 28,
            "font-size": 11,
            "text-valign": "bottom",
            "text-margin-y": 6,
          },
        },
      ],
      layout: { name: "grid" },
    });

    // Smooth, responsive cursor-anchored wheel & trackpad zoom for 2D Cytoscape
    this.wheelHandler = (e: WheelEvent) => {
      if (this.dimension !== "2d" || !this.cy || !this.cyHost) return;
      e.preventDefault();
      let dy = e.deltaY;
      if (e.deltaMode === 1) dy *= 32;
      else if (e.deltaMode === 2) dy *= 400;
      const clamped = Math.max(-220, Math.min(220, dy));
      const sensitivity = e.ctrlKey ? 0.008 : 0.0028;
      const factor = Math.exp(-clamped * sensitivity);
      const next = Math.max(0.08, Math.min(4.5, this.cy.zoom() * factor));
      const rect = this.cyHost.getBoundingClientRect();
      this.cy.zoom({
        level: next,
        renderedPosition: { x: e.clientX - rect.left, y: e.clientY - rect.top },
      });
    };
    this.cyHost.addEventListener("wheel", this.wheelHandler, { passive: false });

    this.cy.on("tap", "node", (event) => {
      const node = event.target as NodeSingular;
      const data = node.data() as Record<string, unknown>;
      this.onSelect({ kind: String(data.kind ?? "node"), ...data, id: node.id() });
    });
    this.cy.on("dbltap", "node", (event) => {
      this.handleDblClick(String((event.target as NodeSingular).id()));
    });
    this.cy.on("mouseover", "node", (event) => {
      const node = event.target as NodeSingular;
      const neighborhood = node.closedNeighborhood();
      this.cy?.elements().difference(neighborhood).addClass("dimmed");
      neighborhood.nodes().style("text-opacity", 1);
    });
    this.cy.on("mouseout", "node", () => {
      this.cy?.elements().removeClass("dimmed");
      this.sync2dLabelVisibility();
    });
    this.cy.on("zoom", () => this.sync2dLabelVisibility());

    this.view3d = new Graph3DRenderer(this.container, {
      onSelect: (node) => this.onSelect(node),
      onDblClick: (id) => this.handleDblClick(id),
    });
    this.setDimension(this.dimension);
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(this.container);
  }

  destroy(): void {
    if (this.cyHost && this.wheelHandler) {
      this.cyHost.removeEventListener("wheel", this.wheelHandler);
    }
    this.observer?.disconnect();
    this.view3d?.destroy();
    this.cy?.destroy();
    this.cyHost?.remove();
    this.cy = null;
    this.view3d = null;
    this.cyHost = null;
  }

  private sync2dLabelVisibility(): void {
    if (!this.cy) return;
    const zoom = this.cy.zoom();
    this.cy.batch(() => {
      this.cy!.nodes().forEach((n) => {
        const keep =
          zoom >= 0.34 ||
          n.selected() ||
          n.hasClass("added") ||
          n.hasClass("changed") ||
          n.hasClass("removed") ||
          n.hasClass("god") ||
          n.hasClass("bridge") ||
          n.hasClass("cycle") ||
          n.hasClass("blast") ||
          n.hasClass("witness");
        n.style("text-opacity", keep ? 1 : 0);
      });
    });
  }

  private snapshotNav(): NavSnapshot {
    return {
      mode: this.mode,
      expanded: [...this.expanded],
      expandAllFlag: this.expandAllFlag,
      focusId: this.focusId,
      focusHops: this.focusHops,
      diffOnly: this.diffOnly,
    };
  }

  private pushNav(): void {
    const snap = this.snapshotNav();
    const prev = this.navStack[this.navStack.length - 1];
    if (prev && JSON.stringify(prev) === JSON.stringify(snap)) return;
    this.navStack.push(snap);
    if (this.navStack.length > 30) this.navStack.shift();
  }

  private restoreNav(snap: NavSnapshot): void {
    this.mode = snap.mode;
    this.expanded = new Set(snap.expanded);
    this.expandAllFlag = snap.expandAllFlag;
    this.focusId = snap.focusId;
    this.focusHops = snap.focusHops;
    this.diffOnly = snap.diffOnly;
    if (this.lastRecord) this.applyElements(this.lastRecord, this.lastOverlays);
    this.onExpand();
    this.onNavChange();
  }

  canGoBack(): boolean {
    return this.navStack.length > 0;
  }

  goBack(): boolean {
    const snap = this.navStack.pop();
    if (!snap) return false;
    this.restoreNav(snap);
    return true;
  }

  canGoUp(): boolean {
    return Boolean(this.focusId || this.expandAllFlag || this.expanded.size > 0 || this.diffOnly || this.mode !== "modules");
  }

  goUp(): boolean {
    if (!this.canGoUp()) return false;
    this.pushNav();
    if (this.focusId) this.focusId = null;
    else if (this.diffOnly) this.diffOnly = false;
    else if (this.expandAllFlag) this.expandAllFlag = false;
    else if (this.expanded.size > 0) {
      const list = [...this.expanded].sort((a, b) => b.split("/").length - a.split("/").length);
      this.expanded.delete(list[0]);
    } else if (this.mode === "symbols") this.mode = "files";
    else if (this.mode === "files") this.mode = "modules";

    if (this.lastRecord) this.applyElements(this.lastRecord, this.lastOverlays);
    this.onExpand();
    this.onNavChange();
    return true;
  }

  getBreadcrumbs(): BreadcrumbItem[] {
    const modeLabel = this.mode === "modules" ? "Modules" : this.mode === "symbols" ? "Symbols" : "Files";
    const crumbs: BreadcrumbItem[] = [{ label: modeLabel, action: () => this.collapseAll() }];
    if (this.expandAllFlag) {
      crumbs.push({ label: "All expanded", action: () => {} });
    } else if (this.expanded.size > 0) {
      const dirs = [...this.expanded].sort((a, b) => a.split("/").length - b.split("/").length);
      for (const dir of dirs) {
        crumbs.push({
          label: dir,
          action: () => {
            this.pushNav();
            this.focusId = null;
            this.expandAllFlag = false;
            this.expanded = new Set(dirs.filter((d) => d === dir || dir.startsWith(`${d}/`)));
            if (this.lastRecord) this.applyElements(this.lastRecord, this.lastOverlays);
            this.onExpand();
            this.onNavChange();
          },
        });
      }
    }
    if (this.diffOnly) crumbs.push({ label: "Diff only", action: () => {} });
    if (this.focusId) {
      const target = (this.lastRecord?.nodes ?? []).find((n) => n.id === this.focusId);
      const name = target ? (target.name || target.path || this.focusId) : this.focusId;
      crumbs.push({ label: `Focus: ${middleTruncate(name, 24)} (${this.focusHops}-hop)`, action: () => {} });
    }
    return crumbs;
  }

  private handleDblClick(id: string): void {
    if (id.startsWith("cluster:")) {
      this.pushNav();
      const dir = id.slice("cluster:".length);
      if (this.expanded.has(dir)) this.expanded.delete(dir);
      else this.expanded.add(dir);
      this.expandAllFlag = false;
      if (this.lastRecord) this.applyElements(this.lastRecord, this.lastOverlays);
      this.onExpand();
      this.onNavChange();
    } else {
      this.setFocus(id, 1);
      this.onExpand();
    }
  }

  private sync2dNow(): void {
    if (!this.cy) return;
    this.dirty2d = false;
    const edgeCount = this.lastMeta.shownEdges;
    const opts = (this.cy as unknown as { options?: () => Record<string, unknown> }).options?.();
    if (opts) {
      opts.hideEdgesOnViewport = edgeCount > 110;
      opts.textureOnViewport = true;
    }
    this.cy.batch(() => {
      this.cy!.elements().remove();
      this.cy!.add(this.lastElements as unknown as cytoscape.ElementDefinition[]);
    });
    this.apply2dOverlays(this.lastOverlays);
    this.apply2dEdgeFilter(this.edgeFilter);
    this.cy.resize();
    this.relayout2d();
  }

  private sync3dNow(): void {
    if (!this.view3d) return;
    this.dirty3d = false;
    this.view3d.setEdgeFilter(this.edgeFilter);
    this.view3d.setData(this.lastElements, this.lastOverlays);
  }

  private applyElements(record: GraphRecord, overlays: GraphOverlayState = {}): void {
    if (!this.cy) return;
    this.lastRecord = record;
    this.lastOverlays = overlays;
    const built = buildGraphModel(record, overlays, {
      mode: this.mode,
      expanded: this.expanded,
      expandAllFlag: this.expandAllFlag,
      focusId: this.focusId,
      focusHops: this.focusHops,
      diffOnly: this.diffOnly,
      showChanges: this.showChanges,
    });
    this.lastElements = built.elements;
    let shownNodes = 0;
    let shownEdges = 0;
    for (const el of built.elements) {
      if (el.data.source && el.data.target) shownEdges += 1;
      else shownNodes += 1;
    }
    this.lastMeta = {
      shownNodes,
      shownEdges,
      totalCandidates: built.totalCandidates,
      truncated: built.truncated,
    };

    // Only pay layout/render cost for the currently visible renderer; sync the other lazily on switch!
    if (this.dimension === "2d") {
      this.dirty3d = true;
      this.sync2dNow();
    } else {
      this.dirty2d = true;
      this.sync3dNow();
    }
  }

  render(record: GraphRecord, overlays: GraphOverlayState = {}): void {
    this.mount();
    if (!this.cy) return;
    if (!this.lastRecord || record.revision !== this.lastRecord.revision) {
      this.expanded.clear();
      this.navStack = [];
    }
    this.applyElements(record, overlays);
    this.onNavChange();
  }

  setMode(mode: GraphMode): void {
    if (mode !== this.mode) this.pushNav();
    this.mode = mode;
    this.expandAllFlag = false;
    if (this.lastRecord) this.applyElements(this.lastRecord, this.lastOverlays);
    this.onNavChange();
  }

  setLayoutMode(layoutMode: GraphLayoutMode): void {
    this.layoutMode = layoutMode;
    this.relayout();
  }

  setDiffOptions(opts: { showChanges?: boolean; diffOnly?: boolean }): void {
    if (typeof opts.diffOnly === "boolean" && opts.diffOnly !== this.diffOnly) this.pushNav();
    if (typeof opts.showChanges === "boolean") this.showChanges = opts.showChanges;
    if (typeof opts.diffOnly === "boolean") this.diffOnly = opts.diffOnly;
    if (this.lastRecord) this.applyElements(this.lastRecord, this.lastOverlays);
    this.onNavChange();
  }

  setFocus(id: string | null, hops = 1): void {
    if (id !== this.focusId || hops !== this.focusHops) this.pushNav();
    this.focusId = id;
    this.focusHops = hops;
    if (this.lastRecord) this.applyElements(this.lastRecord, this.lastOverlays);
    this.onNavChange();
  }

  expandAll(): void {
    if (!this.expandAllFlag) this.pushNav();
    this.expandAllFlag = true;
    if (this.lastRecord) this.applyElements(this.lastRecord, this.lastOverlays);
    this.onNavChange();
  }

  collapseAll(): void {
    if (this.expandAllFlag || this.expanded.size > 0 || this.focusId) this.pushNav();
    this.expandAllFlag = false;
    this.expanded.clear();
    this.focusId = null;
    if (this.lastRecord) this.applyElements(this.lastRecord, this.lastOverlays);
    this.onNavChange();
  }

  setDimension(dim: GraphDimension): void {
    this.dimension = dim;
    if (this.cyHost) this.cyHost.hidden = dim !== "2d";
    this.view3d?.setVisible(dim === "3d");
    if (dim === "2d" && this.cy) {
      requestAnimationFrame(() => {
        if (!this.cy || this.dimension !== "2d") return;
        if (this.dirty2d) this.sync2dNow();
        else {
          this.cy.resize();
          if (this.cy.nodes().length) this.cy.fit(undefined, 56);
        }
      });
    } else if (dim === "3d" && this.view3d) {
      requestAnimationFrame(() => {
        if (!this.view3d || this.dimension !== "3d") return;
        if (this.dirty3d) this.sync3dNow();
        else {
          this.view3d.resize();
          this.view3d.fit();
        }
      });
    }
  }

  toggleAutoRotate(force?: boolean): boolean {
    return this.view3d ? this.view3d.toggleAutoRotate(force) : false;
  }

  private apply2dEdgeFilter(relation: string): void {
    this.cy?.batch(() => {
      this.cy!.edges().forEach((edge) => {
        edge.style("display", !relation || edge.data("relation") === relation ? "element" : "none");
      });
    });
  }

  setEdgeFilter(relation: string): void {
    this.edgeFilter = relation;
    if (!this.dirty2d) this.apply2dEdgeFilter(relation);
    if (!this.dirty3d) this.view3d?.setEdgeFilter(relation);
  }

  private apply2dOverlays(overlays: GraphOverlayState): void {
    if (!this.cy) return;
    this.cy.batch(() => {
      this.cy!.nodes().removeClass("god bridge cycle blast witness method-muted");
      this.cy!.edges().removeClass("method-muted method-hit");
      const hitIds = new Set<string>();
      const mark = (ids: string[] | undefined, cls: string) => {
        for (const id of ids ?? []) {
          const node = this.cy!.getElementById(id);
          if (node.length) {
            node.addClass(cls);
            hitIds.add(id);
          }
        }
      };
      mark(overlays.godNodes, "god");
      mark(overlays.bridges, "bridge");
      mark(overlays.cycles, "cycle");
      mark(overlays.blast, "blast");
      mark(overlays.witness, "witness");
      if (overlays.dimOthers && hitIds.size > 0) {
        this.cy!.nodes().forEach((n) => {
          if (!hitIds.has(n.id())) n.addClass("method-muted");
        });
        this.cy!.edges().forEach((e) => {
          const srcHit = hitIds.has(e.source().id());
          const dstHit = hitIds.has(e.target().id());
          if (srcHit && dstHit) e.addClass("method-hit");
          else if (!srcHit && !dstHit) e.addClass("method-muted");
        });
      }
    });
    this.sync2dLabelVisibility();
  }

  applyOverlays(overlays: GraphOverlayState = {}): void {
    this.lastOverlays = overlays;
    // Check if any overlay target is currently hidden inside a cluster; if so rebuild elements once
    const wanted = [
      ...(overlays.godNodes ?? []),
      ...(overlays.bridges ?? []),
      ...(overlays.cycles ?? []),
      ...(overlays.blast ?? []),
      ...(overlays.witness ?? []),
    ];
    if (wanted.length && this.lastRecord) {
      const visibleIds = new Set(this.lastElements.filter((e) => !e.data.source).map((e) => e.data.id));
      const needsUncluster = wanted.some((id) => !visibleIds.has(id));
      if (needsUncluster) {
        this.applyElements(this.lastRecord, overlays);
        return;
      }
    }
    if (!this.dirty2d) this.apply2dOverlays(overlays);
    if (!this.dirty3d) this.view3d?.applyOverlays(overlays);
  }

  private separateOverlaps(nodes: NodeSingular[], minDx = 155, minDy = 78): void {
    // Bounded O(N^2) polish: skip on huge graphs so main thread stays < 12ms
    if (!this.cy || nodes.length <= 1 || nodes.length > 110) return;
    const pos = nodes.map((node) => ({ node, ...node.position() }));
    const n = pos.length;
    const maxIter = n > 70 ? 14 : 28;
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
            const ox = minDx - Math.abs(dx);
            const oy = minDy - Math.abs(dy);
            if (ox / minDx < oy / minDy) {
              const push = ox * 0.55 * (dx >= 0 ? 1 : -1);
              pos[i].x -= push;
              pos[j].x += push;
            } else {
              const push = oy * 0.55 * (dy >= 0 ? 1 : -1);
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

  private arrangeIsolatedGrid(isolated: NodeSingular[], connected: NodeSingular[]): void {
    if (!this.cy || !isolated.length) return;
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
        node.position({ x: startX + (idx % cols) * 170, y: startY + Math.floor(idx / cols) * 84 });
      });
    });
  }

  private relayout2d(): void {
    if (!this.cy) return;
    this.cy.resize();
    const allNodes = this.cy.nodes();
    if (!allNodes.length) return;
    const connected = allNodes.filter((n) => n.connectedEdges().length > 0);
    const isolated = allNodes.filter((n) => n.connectedEdges().length === 0);

    if (connected.length > 0) {
      const sub = connected.union(connected.edgesWith(connected));
      const useDagre = connected.length <= 70;
      let options: Record<string, unknown>;
      if (this.layoutMode === "radial" || connected.length > 130) {
        // Concentric is O(N log N) and instant (< 10ms) even on dense graphs
        options = {
          name: "concentric",
          animate: false,
          fit: false,
          padding: 56,
          minNodeSpacing: 65,
          levelWidth: (nodes: cytoscape.NodeCollection) => Math.max(2, Math.round(Math.sqrt(nodes.length) / 2)),
          concentric: (node: NodeSingular) => node.degree(false),
        };
      } else if (this.layoutMode === "subsystems") {
        options = useDagre
          ? { name: "dagre", rankDir: "TB", nodeSep: 42, rankSep: 110, edgeSep: 22, nodeDimensionsIncludeLabels: true, animate: false, fit: false, padding: 56 }
          : { name: "cose", animate: false, fit: false, padding: 56, randomize: false, nodeRepulsion: () => 260000, idealEdgeLength: () => 120, nodeOverlap: 32, componentSpacing: 80, gravity: 0.45, numIter: 140 };
      } else {
        options = useDagre
          ? { name: "dagre", rankDir: "LR", nodeSep: 84, rankSep: 135, edgeSep: 30, nodeDimensionsIncludeLabels: true, animate: false, fit: false, padding: 56 }
          : { name: "cose", animate: false, fit: false, padding: 56, randomize: false, nodeRepulsion: () => 420000, idealEdgeLength: () => 145, nodeOverlap: 40, componentSpacing: 110, gravity: 0.25, numIter: 140 };
      }
      try {
        sub.layout(options as unknown as cytoscape.LayoutOptions).run();
      } catch {
        sub.layout({ name: "breadthfirst", directed: true, spacingFactor: 1.4, animate: false }).run();
      }
      this.separateOverlaps(connected.toArray() as NodeSingular[]);
    }

    if (isolated.length > 0) {
      this.arrangeIsolatedGrid(isolated.toArray() as NodeSingular[], connected.toArray() as NodeSingular[]);
    }
    this.cy.fit(undefined, 56);
    this.sync2dLabelVisibility();
  }

  relayout(): void {
    if (this.dimension === "3d") {
      if (this.dirty3d) this.sync3dNow();
      else this.view3d?.relayout();
      return;
    }
    if (this.dirty2d) this.sync2dNow();
    else this.relayout2d();
  }

  applyTheme(theme: ThemeMode): void {
    this.theme = theme;
    this.view3d?.applyTheme(theme);
    if (!this.cy) return;
    const style = getComputedStyle(document.documentElement);
    const text = style.getPropertyValue("--text").trim() || "#e7edf5";
    const border = style.getPropertyValue("--border").trim() || "#2b3542";
    const surface = style.getPropertyValue("--surface").trim() || "#0c1016";
    this.cy.style()
      .selector("node")
      .style({ color: text, "border-color": border, "text-background-color": surface })
      .update();
  }

  resize(): void {
    if (this.dimension === "3d") this.view3d?.resize();
    else this.cy?.resize();
  }

  fit(): void {
    if (this.dimension === "3d") this.view3d?.fit();
    else this.cy?.fit(undefined, 56);
  }

  center(): void {
    if (this.dimension === "3d") this.view3d?.center();
    else this.cy?.center();
  }

  resetCamera(): void {
    if (this.dimension === "3d") this.view3d?.resetCamera();
    else this.fit();
  }

  zoomBy(factor: number): void {
    if (this.dimension === "3d") this.view3d?.zoomBy(factor);
    else if (this.cy) {
      const next = Math.max(0.08, Math.min(4.5, this.cy.zoom() * factor));
      this.cy.zoom({ level: next, renderedPosition: { x: this.cy.width() / 2, y: this.cy.height() / 2 } });
    }
  }

  select(id: string): void {
    if (!this.dirty3d) this.view3d?.select(id);
    if (!this.cy || this.dirty2d) return;
    const node = this.cy.getElementById(id);
    if (!node.length) return;
    this.cy.elements().unselect();
    node.select();
    if (this.dimension === "2d") this.cy.center(node);
    this.sync2dLabelVisibility();
  }

  counts(): GraphCounts {
    return { ...this.lastMeta };
  }
}
