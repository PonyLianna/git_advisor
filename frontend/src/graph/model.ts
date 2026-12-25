/** Pure graph element model builder shared by 2D Cytoscape and 3D Canvas renderers. */
import type { GraphDelta, GraphEdge, GraphMode, GraphNode, GraphOverlayState, GraphRecord } from "../types/api";

export const MAX_VISIBLE_NODES = 240;
export const MAX_VISIBLE_EDGES = 450;

export const EDGE_COLORS: Record<string, string> = {
  REQUESTS: "#63b7df",
  HANDLED_BY: "#52dbc8",
  USES_MODEL: "#e0b46f",
  MAPS_TO: "#e0b46f",
  SENDS: "#8aa8ee",
  CALLS: "#8ea4dd",
  IMPORTS: "#9fb4ce",
  CONTAINS: "#71869f",
  INHERITS: "#c79cff",
  REFERENCES: "#63d8d0",
};

export const NODE_COLORS: Record<string, string> = {
  function: "#6fa8ff",
  class: "#bb9eeb",
  request: "#72c7fc",
  endpoint: "#52dbc8",
  application: "#82b4ea",
  router: "#89aaff",
  orm_model: "#ffc982",
  table: "#e7a876",
  module: "#8e8dd8",
  file: "#8fa8c5",
  symlink: "#8fb785",
  submodule: "#d99cc0",
  symbol: "#6fdde4",
  notebook: "#e0a458",
};

export const DIFF_COLORS = {
  added: "#45c98a",
  changed: "#e8b54a",
  removed: "#ff6b78",
} as const;

export interface GraphElementData {
  id: string;
  label?: string;
  fullName?: string;
  kind?: string;
  path?: string;
  line?: number;
  color?: string;
  size?: number;
  degree?: number;
  notebook?: boolean;
  source?: string;
  target?: string;
  relation?: string;
  method?: string;
  bucket?: "scip" | "ast" | "heuristic";
  ecolor?: string;
}

export interface GraphElement {
  data: GraphElementData;
  classes?: string;
}

export interface BuildGraphOptions {
  mode?: GraphMode;
  expanded?: Set<string>;
  expandAllFlag?: boolean;
  focusId?: string | null;
  focusHops?: number;
  diffOnly?: boolean;
  showChanges?: boolean;
  maxNodes?: number;
}

export interface BuildGraphResult {
  elements: GraphElement[];
  totalCandidates: number;
  truncated: boolean;
}

function truncate(text: unknown, max = 22): string {
  const raw = String(text ?? "");
  if (raw.length <= max) return raw;
  const keep = Math.max(6, Math.floor((max - 3) / 2));
  return `${raw.slice(0, keep)}…${raw.slice(-keep)}`;
}

export function edgeBucket(edge: GraphEdge): "scip" | "ast" | "heuristic" {
  const method = String(edge.method ?? "").toLowerCase();
  if (method.includes("scip")) return "scip";
  if (method.includes("heuristic") || method.includes("git-tree")) return "heuristic";
  return "ast";
}

export function edgeKey(edge: Pick<GraphEdge, "source" | "relation" | "target">): string {
  return `${edge.source}|${edge.relation}|${edge.target}`;
}

function collectDiffSets(delta?: GraphDelta | null) {
  const addedNodes = new Set((delta?.added_nodes ?? []).map((n) => n.id));
  const removedNodes = new Map((delta?.removed_nodes ?? []).map((n) => [n.id, n]));
  const changedNodes = new Set(
    (delta?.changed_nodes ?? []).map((item) => item.after?.id ?? item.before?.id).filter((id): id is string => Boolean(id)),
  );
  const addedEdges = new Set((delta?.added_edges ?? []).map(edgeKey));
  const removedEdges = delta?.removed_edges ?? [];
  return { addedNodes, removedNodes, changedNodes, addedEdges, removedEdges };
}

function neighborhoodIds(focusId: string, edges: GraphEdge[], hops: number): Set<string> {
  const adj = new Map<string, string[]>();
  for (const edge of edges) {
    if (edge.relation === "CONTAINS") continue;
    if (!adj.has(edge.source)) adj.set(edge.source, []);
    if (!adj.has(edge.target)) adj.set(edge.target, []);
    adj.get(edge.source)!.push(edge.target);
    adj.get(edge.target)!.push(edge.source);
  }
  const visited = new Set<string>([focusId]);
  let frontier = [focusId];
  for (let step = 0; step < hops; step += 1) {
    const next: string[] = [];
    for (const id of frontier) {
      for (const neighbor of adj.get(id) ?? []) {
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

export function buildGraphModel(
  record: GraphRecord | null,
  overlays: GraphOverlayState = {},
  options: BuildGraphOptions = {},
): BuildGraphResult {
  const {
    mode = "files",
    expanded = new Set<string>(),
    expandAllFlag = false,
    focusId = null,
    focusHops = 1,
    diffOnly = false,
    showChanges = true,
    maxNodes = MAX_VISIBLE_NODES,
  } = options;

  const delta = record?.delta ?? null;
  const diff = collectDiffSets(delta);
  const allNodes: GraphNode[] = [...(record?.nodes ?? [])];
  const allNodeIds = new Set(allNodes.map((n) => n.id));
  const allEdges: GraphEdge[] = [...(record?.edges ?? [])];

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
    ...(overlays.godNodes ?? []),
    ...(overlays.bridges ?? []),
    ...(overlays.cycles ?? []),
    ...(overlays.blast ?? []),
    ...(overlays.witness ?? []),
  ]);

  let base: GraphNode[];
  if (mode === "symbols") {
    base = allNodes.filter((n) => n.kind !== "module");
  } else if (mode === "modules") {
    base = allNodes.filter((n) => n.kind === "module");
  } else {
    base = allNodes.filter(
      (n) => n.kind === "file" || n.kind === "symlink" || n.kind === "submodule" || diff.removedNodes.has(n.id),
    );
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

  const totalCandidates = base.length;
  const shouldCluster = !focusId && !diffOnly && !expandAllFlag && mode !== "modules" && base.length > 65;

  const groupOf = (node: GraphNode): string => {
    const path = String(node.path || node.name || ".").replaceAll("\\", "/");
    const parts = path.split("/").filter(Boolean);
    if (parts.length <= 1) return "root";
    const first = parts[0];
    if (expanded.has(first) && parts.length > 2) return `${first}/${parts[1]}`;
    return first;
  };

  const groups = new Map<string, GraphNode[]>();
  if (shouldCluster) {
    for (const node of base) {
      const key = groupOf(node);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push(node);
    }
  }

  const map = new Map<string, string>();
  for (const node of base) {
    if (
      shouldCluster &&
      !overlayIds.has(node.id) &&
      !diff.addedNodes.has(node.id) &&
      !diff.changedNodes.has(node.id) &&
      !diff.removedNodes.has(node.id)
    ) {
      const key = groupOf(node);
      if ((groups.get(key)?.length ?? 0) > 2 && !expanded.has(key)) {
        map.set(node.id, `cluster:${key}`);
        continue;
      }
    }
    map.set(node.id, node.id);
  }

  const degree = new Map<string, number>();
  for (const edge of allEdges) {
    if (edge.relation === "CONTAINS") continue;
    const src = map.get(edge.source);
    const dst = map.get(edge.target);
    if (src) degree.set(src, (degree.get(src) ?? 0) + 1);
    if (dst) degree.set(dst, (degree.get(dst) ?? 0) + 1);
  }

  // Smart render budget: prevent browser freeze when Symbols or Expand produces > maxNodes items
  const uniqueMapped: Array<{ mapped: string; node: GraphNode; priority: number }> = [];
  const seenMapped = new Set<string>();
  for (const node of base) {
    const mapped = map.get(node.id)!;
    if (seenMapped.has(mapped)) continue;
    seenMapped.add(mapped);
    let priority = degree.get(mapped) ?? 0;
    if (mapped === focusId) priority += 10_000;
    if (overlayIds.has(node.id)) priority += 5_000;
    if (diff.addedNodes.has(node.id) || diff.changedNodes.has(node.id) || diff.removedNodes.has(node.id)) priority += 2_000;
    if (mapped.startsWith("cluster:")) priority += 1_500;
    uniqueMapped.push({ mapped, node, priority });
  }

  let truncated = false;
  let kept = uniqueMapped;
  if (uniqueMapped.length > maxNodes) {
    truncated = true;
    uniqueMapped.sort((a, b) => b.priority - a.priority);
    kept = uniqueMapped.slice(0, maxNodes);
  }

  const keptIds = new Set(kept.map((item) => item.mapped));
  const elements: GraphElement[] = [];

  for (const { mapped, node } of kept) {
    if (mapped.startsWith("cluster:")) {
      const dir = mapped.slice("cluster:".length);
      const members = groups.get(dir) ?? [];
      const notebookCount = members.filter((n) => String(n.path ?? "").endsWith(".ipynb")).length;
      elements.push({
        data: {
          id: mapped,
          label: `${truncate(dir, 18)} (${members.length})`,
          kind: "cluster",
          path: dir,
          line: 1,
          color: "#3d5370",
          size: 42,
          notebook: notebookCount > 0,
        },
      });
    } else {
      const deg = degree.get(mapped) ?? 0;
      const size = Math.min(34, Math.max(18, 16 + Math.sqrt(deg) * 3.5));
      const classes: string[] = [];
      const isNotebook = String(node.path ?? "").endsWith(".ipynb") || node.kind === "notebook" || node.notebook === true;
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
          kind: node.kind,
          path: node.path,
          line: node.line,
          color: isNotebook ? NODE_COLORS.notebook : (NODE_COLORS[node.kind] || "#7b8fa8"),
          size: Math.round(size),
          degree: deg,
          notebook: isNotebook,
        },
        classes: classes.join(" "),
      });
    }
  }

  const seenEdges = new Set<string>();
  let index = 0;
  for (const edge of allEdges) {
    if (mode !== "symbols" && edge.relation === "CONTAINS") continue;
    const source = map.get(edge.source);
    const target = map.get(edge.target);
    if (!source || !target || source === target || !keptIds.has(source) || !keptIds.has(target)) continue;
    const key = `${source}|${edge.relation}|${target}|${edge.__removed ? "r" : "a"}`;
    if (seenEdges.has(key)) continue;
    seenEdges.add(key);
    const classes: string[] = [];
    if (showChanges && delta) {
      if (edge.__removed) classes.push("removed");
      else if (diff.addedEdges.has(edgeKey(edge))) classes.push("added");
    }
    elements.push({
      data: {
        id: `e${index++}`,
        source,
        target,
        relation: edge.relation,
        path: edge.path,
        line: edge.line,
        method: edge.method,
        bucket: edgeBucket(edge),
        ecolor: EDGE_COLORS[edge.relation] || "#8094ad",
      },
      classes: classes.join(" "),
    });
    if (index >= MAX_VISIBLE_EDGES) break;
  }

  return { elements, totalCandidates, truncated };
}
