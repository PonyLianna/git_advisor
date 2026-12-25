/**
 * Interactive 3D force-directed graph renderer (zero external deps, strict CSP safe).
 * Supports 3D orbit/pan/zoom, depth sorting, specular spheres, diff & method overlay dimming,
 * non-overlapping screen-space labels, hover neighborhood dimming, and click/dblclick picking.
 */
import type { GraphNode, GraphOverlayState, ThemeMode } from "../types/api";
import type { GraphElement, GraphElementData } from "./model";
import { requestWorkerLayout } from "./layoutWorker";

const OVERLAY_RINGS: Record<string, string> = {
  witness: "#45c98a",
  blast: "#6aa9ff",
  cycle: "#bb9eeb",
  bridge: "#ff6b78",
  god: "#e8b54a",
  added: "#45c98a",
  changed: "#e8b54a",
  removed: "#ff6b78",
};

const KIND_LAYER_Y: Record<string, number> = {
  module: -120,
  application: -95,
  router: -70,
  endpoint: -45,
  file: 0,
  cluster: 0,
  class: 45,
  orm_model: 65,
  table: 85,
  function: 105,
  symbol: 120,
};

interface Node3D {
  id: string;
  data: GraphElementData;
  classes: Set<string>;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  radius: number;
}

interface Edge3D {
  source: Node3D;
  target: Node3D;
  data: GraphElementData;
  classes: Set<string>;
}

interface ProjectedNode {
  node: Node3D;
  sx: number;
  sy: number;
  scale: number;
  depth: number;
  rz: number;
  screenR: number;
}

interface Renderer3DCallbacks {
  onSelect?: (node: GraphNode) => void;
  onDblClick?: (id: string) => void;
}

function hashUnit(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 10000) / 10000;
}

export class Graph3DRenderer {
  private readonly container: HTMLElement;
  private readonly onSelect: (node: GraphNode) => void;
  private readonly onDblClick: (id: string) => void;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly observer: ResizeObserver;

  private nodes: Node3D[] = [];
  private nodeMap = new Map<string, Node3D>();
  private edges: Edge3D[] = [];
  private projected: ProjectedNode[] = [];
  private edgeFilter = "";
  private theme: ThemeMode = "dark";
  private selectedId: string | null = null;
  private hoveredId: string | null = null;
  private dimOthers = false;
  private active = false;
  private width = 800;
  private height = 520;

  private yaw = 0.55;
  private pitch = 0.28;
  private distance = 620;
  private panX = 0;
  private panY = 0;
  private autoRotate = false;

  private dragging = false;
  private dragButton = 0;
  private dragMoved = false;
  private lastX = 0;
  private lastY = 0;
  private rafId = 0;
  private simStepsLeft = 0;
  private layoutGen = 0;

  constructor(container: HTMLElement, callbacks: Renderer3DCallbacks = {}) {
    this.container = container;
    this.onSelect = callbacks.onSelect ?? (() => {});
    this.onDblClick = callbacks.onDblClick ?? (() => {});
    this.canvas = document.createElement("canvas");
    this.canvas.className = "graph-3d-canvas";
    this.canvas.setAttribute("aria-label", "3D architecture graph");
    const ctx = this.canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas context unavailable");
    this.ctx = ctx;

    this.bindEvents();
    this.container.append(this.canvas);
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(this.container);
    this.resize();
  }

  destroy(): void {
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.observer.disconnect();
    this.canvas.remove();
  }

  private bindEvents(): void {
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("pointerdown", (e) => {
      if (!this.active) return;
      this.canvas.setPointerCapture(e.pointerId);
      this.dragging = true;
      this.dragMoved = false;
      this.dragButton = e.shiftKey || e.button === 2 ? 2 : 0;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.active) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      if (this.dragging) {
        const dx = e.clientX - this.lastX;
        const dy = e.clientY - this.lastY;
        if (Math.abs(dx) + Math.abs(dy) > 2) this.dragMoved = true;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        if (this.dragButton === 2) {
          this.panX += dx;
          this.panY += dy;
        } else {
          this.yaw += dx * 0.0065;
          this.pitch = Math.max(-1.35, Math.min(1.35, this.pitch + dy * 0.0065));
        }
        this.requestFrame();
      } else {
        const hit = this.pick(mx, my);
        const nextHover = hit ? hit.id : null;
        if (nextHover !== this.hoveredId) {
          this.hoveredId = nextHover;
          this.canvas.style.cursor = nextHover ? "pointer" : "grab";
          this.requestFrame();
        }
      }
    });
    this.canvas.addEventListener("pointerup", (e) => {
      if (!this.active) return;
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
      const wasDrag = this.dragMoved;
      this.dragging = false;
      if (!wasDrag) {
        const rect = this.canvas.getBoundingClientRect();
        const hit = this.pick(e.clientX - rect.left, e.clientY - rect.top);
        if (hit) {
          this.selectedId = hit.id;
          this.onSelect({ kind: hit.data.kind || "node", ...hit.data, id: hit.id });
          this.requestFrame();
        }
      }
    });
    this.canvas.addEventListener("dblclick", (e) => {
      if (!this.active) return;
      const rect = this.canvas.getBoundingClientRect();
      const hit = this.pick(e.clientX - rect.left, e.clientY - rect.top);
      if (hit) this.onDblClick(hit.id);
    });
    this.canvas.addEventListener(
      "wheel",
      (e) => {
        if (!this.active) return;
        e.preventDefault();
        const factor = e.deltaY > 0 ? 1.12 : 0.89;
        this.zoomBy(1 / factor);
      },
      { passive: false },
    );
  }

  resetCamera(): void {
    this.yaw = 0.55;
    this.pitch = 0.28;
    this.distance = 620;
    this.panX = 0;
    this.panY = 0;
    this.requestFrame();
  }

  setVisible(visible: boolean): void {
    this.active = visible;
    this.canvas.hidden = !this.active;
    if (this.active) {
      this.resize();
      this.requestFrame();
    } else if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
  }

  applyTheme(theme: ThemeMode): void {
    this.theme = theme;
    this.requestFrame();
  }

  setEdgeFilter(relation: string): void {
    this.edgeFilter = relation;
    this.requestFrame();
  }

  toggleAutoRotate(force?: boolean): boolean {
    this.autoRotate = typeof force === "boolean" ? force : !this.autoRotate;
    this.requestFrame();
    return this.autoRotate;
  }

  setData(elements: GraphElement[], overlays: GraphOverlayState = {}): void {
    const rawNodes: GraphElement[] = [];
    const rawEdges: GraphElement[] = [];
    for (const item of elements) {
      if (item.data.source && item.data.target) rawEdges.push(item);
      else if (item.data.id) rawNodes.push(item);
    }

    const prevPos = new Map(this.nodes.map((n) => [n.id, { x: n.x, y: n.y, z: n.z }]));
    const count = Math.max(1, rawNodes.length);
    const radius = Math.max(170, Math.min(420, 95 + Math.sqrt(count) * 32));
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));

    this.nodes = rawNodes.map((item, idx) => {
      const id = item.data.id;
      const classes = new Set(String(item.classes ?? "").split(/\s+/).filter(Boolean));
      const existing = prevPos.get(id);
      let x: number;
      let y: number;
      let z: number;
      if (existing) {
        ({ x, y, z } = existing);
      } else {
        const t = count === 1 ? 0 : 1 - (idx / (count - 1)) * 2;
        const r = Math.sqrt(Math.max(0, 1 - t * t));
        const theta = goldenAngle * idx + hashUnit(id) * 0.4;
        const kindY = KIND_LAYER_Y[item.data.kind ?? ""] ?? 0;
        x = Math.cos(theta) * r * radius;
        y = t * radius * 0.65 + kindY * 0.35;
        z = Math.sin(theta) * r * radius;
      }
      return {
        id,
        data: item.data,
        classes,
        x,
        y,
        z,
        vx: 0,
        vy: 0,
        vz: 0,
        radius: Math.max(7, Math.min(18, (item.data.size ?? 20) * 0.46)),
      };
    });

    this.nodeMap = new Map(this.nodes.map((n) => [n.id, n]));
    this.edges = rawEdges
      .map((item) => {
        const source = this.nodeMap.get(item.data.source!);
        const target = this.nodeMap.get(item.data.target!);
        if (!source || !target) return null;
        return {
          source,
          target,
          data: item.data,
          classes: new Set(String(item.classes ?? "").split(/\s+/).filter(Boolean)),
        };
      })
      .filter((e): e is Edge3D => e !== null);

    this.applyOverlays(overlays);
    this.relayout();
  }

  applyOverlays(overlays: GraphOverlayState = {}): void {
    const clearSet = ["god", "bridge", "cycle", "blast", "witness"];
    for (const node of this.nodes) {
      for (const cls of clearSet) node.classes.delete(cls);
    }
    let hasHit = false;
    const mark = (ids: string[] | undefined, cls: string) => {
      for (const id of ids ?? []) {
        const node = this.nodeMap.get(id);
        if (node) {
          node.classes.add(cls);
          hasHit = true;
        }
      }
    };
    mark(overlays.godNodes, "god");
    mark(overlays.bridges, "bridge");
    mark(overlays.cycles, "cycle");
    mark(overlays.blast, "blast");
    mark(overlays.witness, "witness");
    this.dimOthers = Boolean(overlays.dimOthers && hasHit);
    this.requestFrame();
  }

  relayout(): void {
    this.layoutGen += 1;
    const gen = this.layoutGen;
    if (!this.nodes.length) {
      this.requestFrame();
      return;
    }
    const n = this.nodes.length;
    if (n <= 45) {
      // Tiny graphs settle in < 2 ms synchronously with zero jank
      this.runForceSteps(24);
      this.simStepsLeft = 10;
      this.fit();
      this.requestFrame();
      return;
    }
    // Larger graphs paint immediately with Fibonacci-sphere positions and relax off-thread in Worker
    this.simStepsLeft = 0;
    this.fit();
    this.requestFrame();
    if (typeof Worker !== "undefined") {
      const idToIdx = new Map(this.nodes.map((node, idx) => [node.id, idx]));
      const workerNodes = this.nodes.map((_node, idx) => ({ id: idx }));
      const workerEdges = this.edges
        .map((edge) => ({ source: idToIdx.get(edge.source.id)!, target: idToIdx.get(edge.target.id)! }))
        .filter((edge) => edge.source != null && edge.target != null);
      const iterations = n > 160 ? 55 : 75;
      void requestWorkerLayout(workerNodes, workerEdges, { iterations, width: this.width, height: this.height })
        .then((result) => {
          if (gen !== this.layoutGen || !result || result.count !== this.nodes.length) return;
          for (let idx = 0; idx < this.nodes.length; idx += 1) {
            const node = this.nodes[idx];
            node.x = result.positions[idx * 3];
            node.y = result.positions[idx * 3 + 1];
            node.z = result.positions[idx * 3 + 2];
          }
          this.fit();
          this.requestFrame();
        })
        .catch(() => {});
    }
  }

  private runForceSteps(steps: number): void {
    const nodes = this.nodes;
    const n = nodes.length;
    if (n <= 1) return;
    const repulsion = n > 120 ? 15000 : 22000;
    const idealLen = n > 120 ? 115 : 135;
    const minDist = n > 120 ? 52 : 68;
    const gravity = 0.012;

    for (let s = 0; s < steps; s += 1) {
      const cooling = Math.max(0.2, 1 - s / (steps + 20));
      for (let i = 0; i < n; i += 1) {
        const a = nodes[i];
        const targetY = KIND_LAYER_Y[a.data.kind ?? ""] ?? 0;
        a.vx += -a.x * gravity;
        a.vy += (targetY - a.y) * gravity * 1.15;
        a.vz += -a.z * gravity;

        for (let j = i + 1; j < n; j += 1) {
          const b = nodes[j];
          let dx = a.x - b.x;
          let dy = a.y - b.y;
          let dz = a.z - b.z;
          let distSq = dx * dx + dy * dy + dz * dz;
          if (distSq < 1) {
            dx = (hashUnit(`${a.id}:${j}`) - 0.5) * 4;
            dy = (hashUnit(`${b.id}:${i}`) - 0.5) * 4;
            dz = (hashUnit(`${a.id}:${b.id}`) - 0.5) * 4;
            distSq = dx * dx + dy * dy + dz * dz + 1;
          }
          const dist = Math.sqrt(distSq);
          let force = repulsion / (distSq + 180);
          if (dist < minDist) force += (minDist - dist) * 0.42;
          const fx = (dx / dist) * force;
          const fy = (dy / dist) * force;
          const fz = (dz / dist) * force;
          a.vx += fx;
          a.vy += fy;
          a.vz += fz;
          b.vx -= fx;
          b.vy -= fy;
          b.vz -= fz;
        }
      }

      for (const edge of this.edges) {
        const a = edge.source;
        const b = edge.target;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dz = b.z - a.z;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
        const delta = (dist - idealLen) * 0.024;
        const fx = (dx / dist) * delta;
        const fy = (dy / dist) * delta;
        const fz = (dz / dist) * delta;
        a.vx += fx;
        a.vy += fy;
        a.vz += fz;
        b.vx -= fx;
        b.vy -= fy;
        b.vz -= fz;
      }

      for (const a of nodes) {
        const speed = Math.sqrt(a.vx * a.vx + a.vy * a.vy + a.vz * a.vz);
        const cap = 26 * cooling;
        if (speed > cap) {
          const scale = cap / speed;
          a.vx *= scale;
          a.vy *= scale;
          a.vz *= scale;
        }
        a.x += a.vx;
        a.y += a.vy;
        a.z += a.vz;
        a.vx *= 0.72;
        a.vy *= 0.72;
        a.vz *= 0.72;
      }
    }

    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (const a of nodes) {
      cx += a.x;
      cy += a.y;
      cz += a.z;
    }
    cx /= n;
    cy /= n;
    cz /= n;
    for (const a of nodes) {
      a.x -= cx;
      a.y -= cy;
      a.z -= cz;
    }
  }

  fit(): void {
    if (!this.nodes.length) {
      this.distance = 580;
      this.panX = 0;
      this.panY = 0;
      this.requestFrame();
      return;
    }
    let maxR = 120;
    for (const n of this.nodes) {
      const r = Math.sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
      if (r > maxR) maxR = r;
    }
    this.distance = Math.max(320, Math.min(1800, maxR * 2.55));
    this.panX = 0;
    this.panY = 0;
    this.requestFrame();
  }

  center(): void {
    this.yaw = 0.55;
    this.pitch = 0.28;
    this.fit();
  }

  zoomBy(factor: number): void {
    this.distance = Math.max(160, Math.min(2400, this.distance / factor));
    this.requestFrame();
  }

  select(id: string): void {
    this.selectedId = id;
    if (this.nodeMap.has(id)) {
      this.panX = 0;
      this.panY = 0;
    }
    this.requestFrame();
  }

  resize(): void {
    const rect = this.container.getBoundingClientRect();
    const w = Math.max(320, Math.round(rect.width || 800));
    const h = Math.max(320, Math.round(rect.height || 520));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.width = w;
    this.height = h;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.requestFrame();
  }

  private requestFrame(): void {
    if (!this.active || this.rafId) return;
    this.rafId = requestAnimationFrame(() => {
      this.rafId = 0;
      if (!this.active) return;
      if (this.simStepsLeft > 0) {
        this.runForceSteps(2);
        this.simStepsLeft -= 1;
      }
      if (this.autoRotate && !this.dragging) {
        this.yaw += 0.0045;
      }
      this.draw();
      if (this.simStepsLeft > 0 || this.autoRotate) {
        this.requestFrame();
      }
    });
  }

  private project(x: number, y: number, z: number) {
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const rx = x * cy - z * sy;
    const rz1 = x * sy + z * cy;
    const ry = y * cp - rz1 * sp;
    const rz = y * sp + rz1 * cp;
    const fov = 560;
    const depth = this.distance + rz;
    if (depth < 40) return null;
    const scale = fov / depth;
    return {
      sx: this.width / 2 + this.panX + rx * scale,
      sy: this.height / 2 + this.panY + ry * scale,
      scale,
      depth,
      rz,
    };
  }

  private pick(mx: number, my: number): Node3D | null {
    for (let i = this.projected.length - 1; i >= 0; i -= 1) {
      const p = this.projected[i];
      const hitR = Math.max(10, p.screenR + 5);
      const dx = mx - p.sx;
      const dy = my - p.sy;
      if (dx * dx + dy * dy <= hitR * hitR) return p.node;
    }
    return null;
  }

  private ringColor(node: Node3D): string | null {
    for (const key of ["witness", "blast", "cycle", "bridge", "god", "added", "changed", "removed"]) {
      if (node.classes.has(key)) return OVERLAY_RINGS[key];
    }
    return null;
  }

  private isMethodHit(node: Node3D): boolean {
    return (
      node.classes.has("witness") ||
      node.classes.has("blast") ||
      node.classes.has("cycle") ||
      node.classes.has("god") ||
      node.classes.has("bridge")
    );
  }

  private drawReferenceGrid(ctx: CanvasRenderingContext2D, isLight: boolean): void {
    ctx.save();
    ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(148, 163, 184, 0.09)";
    ctx.lineWidth = 1;
    const ringY = 145;
    for (const r of [140, 260]) {
      ctx.beginPath();
      let started = false;
      for (let i = 0; i <= 48; i += 1) {
        const ang = (i / 48) * Math.PI * 2;
        const p = this.project(Math.cos(ang) * r, ringY, Math.sin(ang) * r);
        if (!p) {
          started = false;
          continue;
        }
        if (!started) {
          ctx.moveTo(p.sx, p.sy);
          started = true;
        } else {
          ctx.lineTo(p.sx, p.sy);
        }
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  private draw(): void {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const isLight = this.theme === "light";

    const bg = ctx.createRadialGradient(w / 2, h / 2, 40, w / 2, h / 2, Math.max(w, h) * 0.72);
    bg.addColorStop(0, isLight ? "#ffffff" : "#121a26");
    bg.addColorStop(1, isLight ? "#eef3f9" : "#090d13");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    if (!this.nodes.length) {
      ctx.fillStyle = isLight ? "#475569" : "#94a3b8";
      ctx.font = "13px 'Segoe UI', system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No nodes to display in 3D.", w / 2, h / 2);
      return;
    }

    this.drawReferenceGrid(ctx, isLight);

    const projMap = new Map<string, ProjectedNode>();
    const projected: ProjectedNode[] = [];
    for (const node of this.nodes) {
      const p = this.project(node.x, node.y, node.z);
      if (!p) continue;
      const screenR = Math.max(3.5, Math.min(26, node.radius * p.scale * 1.15));
      const item: ProjectedNode = { node, ...p, screenR };
      projMap.set(node.id, item);
      projected.push(item);
    }
    projected.sort((a, b) => b.depth - a.depth);
    this.projected = projected;

    const activeNeighbors = new Set<string>();
    if (this.hoveredId) {
      activeNeighbors.add(this.hoveredId);
      for (const e of this.edges) {
        if (this.edgeFilter && e.data.relation !== this.edgeFilter) continue;
        if (e.source.id === this.hoveredId) activeNeighbors.add(e.target.id);
        if (e.target.id === this.hoveredId) activeNeighbors.add(e.source.id);
      }
    }

    // Draw edges
    ctx.save();
    for (const edge of this.edges) {
      if (this.edgeFilter && edge.data.relation !== this.edgeFilter) continue;
      const a = projMap.get(edge.source.id);
      const b = projMap.get(edge.target.id);
      if (!a || !b) continue;
      const hoverHit = !this.hoveredId || edge.source.id === this.hoveredId || edge.target.id === this.hoveredId;
      const methodHit = !this.dimOthers || this.isMethodHit(edge.source) || this.isMethodHit(edge.target);
      const isHighlighted = hoverHit && methodHit;
      const avgDepth = (a.depth + b.depth) / 2;
      const depthAlpha = Math.max(isLight ? 0.42 : 0.22, Math.min(isLight ? 0.92 : 0.85, 680 / Math.max(240, avgDepth)));
      if (this.dragging && !isHighlighted) continue;
      const alpha = isHighlighted ? depthAlpha : isLight ? 0.1 : 0.06;

      let color = isLight ? "#475569" : (edge.data.ecolor || "#7d93b0");
      let width = isLight ? 1.35 : 1.15;
      let dashed = edge.data.bucket === "heuristic";
      if (this.dimOthers && this.isMethodHit(edge.source) && this.isMethodHit(edge.target)) {
        color = "#6aa9ff";
        width = 2.2;
      }
      if (edge.data.bucket === "scip") {
        color = isLight ? "#0f766e" : "#52dbc8";
        width = 2.1;
      }
      if (edge.classes.has("added")) {
        color = isLight ? "#15803d" : "#45c98a";
        width = 2.2;
      }
      if (edge.classes.has("removed")) {
        color = isLight ? "#be123c" : "#ff6b78";
        width = 1.6;
        dashed = true;
      }

      ctx.strokeStyle = color;
      ctx.globalAlpha = alpha;
      ctx.lineWidth = isHighlighted && this.hoveredId ? width * 1.35 : width;
      ctx.setLineDash(dashed ? [5, 4] : []);
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();

      if (isHighlighted && a.scale > 0.55) {
        const dx = b.sx - a.sx;
        const dy = b.sy - a.sy;
        const len = Math.hypot(dx, dy);
        if (len > b.screenR + 12) {
          const ux = dx / len;
          const uy = dy / len;
          const tx = b.sx - ux * (b.screenR + 3);
          const ty = b.sy - uy * (b.screenR + 3);
          const ah = 5.5;
          ctx.setLineDash([]);
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.moveTo(tx, ty);
          ctx.lineTo(tx - ux * ah - uy * (ah * 0.55), ty - uy * ah + ux * (ah * 0.55));
          ctx.lineTo(tx - ux * ah + uy * (ah * 0.55), ty - uy * ah - ux * (ah * 0.55));
          ctx.closePath();
          ctx.fill();
        }
      }
    }
    ctx.restore();

    // Draw 3D shaded spheres back-to-front
    for (const p of projected) {
      const { node, sx, sy, screenR, depth } = p;
      const hoverDimmed = Boolean(this.hoveredId && !activeNeighbors.has(node.id));
      const methodDimmed = this.dimOthers && !this.isMethodHit(node) && node.id !== this.selectedId;
      const dimmed = hoverDimmed || methodDimmed;
      const fog = Math.max(0.32, Math.min(1, 780 / Math.max(260, depth)));
      const alpha = dimmed ? 0.16 : node.classes.has("removed") ? fog * 0.72 : fog;
      const baseColor = node.data.color || "#7b8fa8";
      const ring = this.ringColor(node);

      ctx.save();
      ctx.globalAlpha = alpha;
      if (!dimmed && (node.id === this.selectedId || node.id === this.hoveredId || ring)) {
        ctx.beginPath();
        ctx.arc(sx, sy, screenR + 4.5, 0, Math.PI * 2);
        ctx.strokeStyle = node.id === this.selectedId ? (isLight ? "#0f172a" : "#ffffff") : (ring || baseColor);
        ctx.lineWidth = node.id === this.selectedId ? 2.6 : 2.1;
        if (node.classes.has("removed")) ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      const grad = ctx.createRadialGradient(
        sx - screenR * 0.34,
        sy - screenR * 0.34,
        screenR * 0.12,
        sx,
        sy,
        screenR,
      );
      grad.addColorStop(0, isLight ? "rgba(255,255,255,0.75)" : "rgba(255,255,255,0.85)");
      grad.addColorStop(isLight ? 0.18 : 0.28, baseColor);
      grad.addColorStop(1, isLight ? "rgba(15,23,42,0.72)" : "rgba(4,8,14,0.82)");

      ctx.beginPath();
      if (node.data.kind === "cluster") {
        const rw = screenR * 2.1;
        const rh = screenR * 1.45;
        ctx.roundRect(sx - rw / 2, sy - rh / 2, rw, rh, 6);
      } else {
        ctx.arc(sx, sy, screenR, 0, Math.PI * 2);
      }
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.lineWidth = isLight ? 1.4 : 1;
      ctx.strokeStyle = isLight ? "rgba(15,23,42,0.52)" : "rgba(255,255,255,0.22)";
      ctx.stroke();
      ctx.restore();
    }

    // Draw non-overlapping labels front-to-back
    const labelCandidates = [...projected].sort((a, b) => {
      const score = (item: ProjectedNode) => {
        const id = item.node.id;
        if (id === this.hoveredId) return 10000;
        if (id === this.selectedId) return 9000;
        if (this.ringColor(item.node)) return 5000 - item.depth;
        if (item.node.data.kind === "cluster") return 3500 - item.depth;
        return (item.node.data.degree ?? 0) * 40 - item.depth;
      };
      return score(b) - score(a);
    });

    const placedBoxes: Array<{ x: number; y: number; w: number; h: number }> = [];
    ctx.save();
    ctx.font = "600 11px 'Segoe UI', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const textBg = isLight ? "rgba(255,255,255,0.9)" : "rgba(12,16,22,0.86)";
    const textFg = isLight ? "#102033" : "#edf3fb";

    for (const p of labelCandidates) {
      const { node, sx, sy, screenR } = p;
      const force = node.id === this.hoveredId || node.id === this.selectedId;
      if (this.dragging && !force) continue;
      if (!force && this.hoveredId && !activeNeighbors.has(node.id)) continue;
      if (!force && this.dimOthers && !this.isMethodHit(node)) continue;
      if (!force && p.scale < 0.42 && !this.ringColor(node)) continue;

      const label = String(node.data.label || node.id);
      const tw = ctx.measureText(label).width + 10;
      const th = 18;
      const bx = sx - tw / 2;
      const by = sy + screenR + 5;
      if (bx < 4 || by < 4 || bx + tw > w - 4 || by + th > h - 4) continue;

      if (!force) {
        const overlaps = placedBoxes.some(
          (box) => bx < box.x + box.w + 4 && bx + tw + 4 > box.x && by < box.y + box.h + 3 && by + th + 3 > box.y,
        );
        if (overlaps) continue;
      }
      placedBoxes.push({ x: bx, y: by, w: tw, h: th });

      ctx.fillStyle = textBg;
      ctx.beginPath();
      ctx.roundRect(bx, by, tw, th, 4);
      ctx.fill();
      if (isLight) {
        ctx.strokeStyle = "rgba(15,23,42,0.18)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      ctx.fillStyle = textFg;
      ctx.fillText(label, sx, by + 3);
      if (placedBoxes.length >= 42 && !force) break;
    }

    ctx.font = "11px 'Segoe UI', system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = isLight ? "rgba(15,23,42,0.5)" : "rgba(148,163,184,0.6)";
    ctx.fillText("3D · Drag: orbit · Shift+Drag: pan · Wheel: zoom · Dbl-click: focus/expand", 12, h - 18);
    ctx.restore();
  }
}
