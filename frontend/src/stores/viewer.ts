import { defineStore } from "pinia";
import { ref, computed } from "vue";
import { useStorage } from "@vueuse/core";
import { api, isAbortError } from "../api/client";
import type {
  EmbeddingPoint,
  FreshnessReport,
  GraphDimension,
  GraphNode,
  GraphOverlayState,
  GraphRecord,
  GraphReport,
  IndexEntry,
  IndexDescription,
  IndexesResponse,
  JobStatus,
  MethodOverlayBanner,
  MethodOverlaySpec,
  OodGeometry,
  RevisionItem,
  TabId,
  ThemeMode,
} from "../types/api";

const MAX_GRAPH_CACHE = 30;

export const useViewerStore = defineStore("viewer", () => {
  const activeTab = ref<TabId>("overview");
  const theme = useStorage<ThemeMode>("git-advisor-theme", "dark");
  const graphDim = useStorage<GraphDimension>("git-advisor-graph-dim", "3d");

  const sidebarOpen = ref(false);
  const inspectorOpen = ref(false);
  const connectOpen = ref(false);

  const database = ref("");
  const source = ref<string | null>(null);
  const workspace = ref("");
  const readOnly = ref(false);
  const revisions = ref<RevisionItem[]>([]);
  const revision = ref<string | null>(null);
  const compareFrom = ref("");
  const indexes = ref<IndexEntry[]>([]);

  const graph = ref<GraphRecord | null>(null);
  const graphLoading = ref(false);
  const selectedNode = ref<GraphNode | null>(null);
  const freshness = ref<FreshnessReport | null>(null);
  const scipCovered = ref(0);
  const report = ref<GraphReport | null>(null);
  const embeddingPoints = ref<EmbeddingPoint[]>([]);
  const ood = ref<OodGeometry | null>(null);
  const confidenceGateReasons = ref<string[]>([]);
  const job = ref<JobStatus>({ status: "idle" });
  const globalError = ref("");

  // Client-side LRU cache for instant commit switching + neighbor prefetch
  const graphCache = new Map<string, GraphRecord>();
  let prefetchTimer: number | null = null;

  const overlayToggles = ref({ gods: false, bridges: false, cycles: false, blast: false });
  const witnessIds = ref<string[]>([]);
  const blastIds = ref<string[]>([]);
  const methodCycleIds = ref<string[]>([]);
  const methodOverlay = ref<MethodOverlayBanner | null>(null);

  const gatePrefill = ref<{ files: string; autoRun: number }>({ files: "", autoRun: 0 });
  const testsPrefill = ref<{ files: string; candidateId: string }>({ files: "", candidateId: "" });
  const focusSearchNonce = ref(0);
  const auditAutoRunNonce = ref(0);
  const fitGraphNonce = ref(0);
  const pendingSelectNodeId = ref<{ id: string; nonce: number } | null>(null);

  const isConnected = computed(() => revisions.value.length > 0);
  const activeRevisionMeta = computed(() => revisions.value.find((r) => r.sha === revision.value) ?? null);
  const nodeMap = computed(() => new Map((graph.value?.nodes ?? []).map((n) => [n.id, n])));

  const activeOverlays = computed<GraphOverlayState>(() => {
    const rep = report.value;
    const ids = (items?: unknown[]): string[] =>
      (items ?? [])
        .map((item) => {
          if (typeof item === "string") return item;
          if (item && typeof item === "object") {
            const rec = item as Record<string, unknown>;
            return String(rec.id ?? rec.node ?? rec.target ?? rec.source ?? "");
          }
          return "";
        })
        .filter(Boolean);

    const hasMethod = Boolean(methodOverlay.value);
    const cycles = [
      ...(overlayToggles.value.cycles ? ids(rep?.cycles as unknown[]) : []),
      ...methodCycleIds.value,
    ];
    const blast = overlayToggles.value.blast || hasMethod ? blastIds.value : [];
    const witness = witnessIds.value;
    return {
      godNodes: overlayToggles.value.gods ? ids(rep?.god_nodes as unknown[]) : [],
      bridges: overlayToggles.value.bridges ? ids(rep?.surprising_connections as unknown[]) : [],
      cycles,
      blast,
      witness,
      dimOthers: hasMethod && (blast.length > 0 || witness.length > 0 || cycles.length > 0),
    };
  });

  function graphCacheKey(sha: string | null | undefined, cmp: string): string {
    return `${database.value}|${sha ?? ""}|${cmp && cmp !== sha ? cmp : ""}`;
  }

  function storeCachedGraph(key: string, data: GraphRecord): void {
    graphCache.delete(key);
    graphCache.set(key, data);
    while (graphCache.size > MAX_GRAPH_CACHE) {
      const oldest = graphCache.keys().next().value;
      if (oldest !== undefined) graphCache.delete(oldest);
    }
  }

  function scheduleNeighborPrefetch(sha: string): void {
    if (prefetchTimer !== null) window.clearTimeout(prefetchTimer);
    prefetchTimer = window.setTimeout(() => {
      const idx = revisions.value.findIndex((r) => r.sha === sha);
      if (idx < 0) return;
      const neighbors = [revisions.value[idx + 1]?.sha, revisions.value[idx - 1]?.sha].filter(
        (s): s is string => Boolean(s),
      );
      for (const targetSha of neighbors) {
        const cmp = compareFrom.value && compareFrom.value !== targetSha ? compareFrom.value : "";
        const key = graphCacheKey(targetSha, cmp);
        if (graphCache.has(key)) continue;
        const params: Record<string, string> = { revision: targetSha };
        if (cmp) params.compare_from = cmp;
        void api
          .get<GraphRecord>("/api/graph", params)
          .then((data) => storeCachedGraph(key, data))
          .catch(() => {});
      }
    }, 90);
  }

  function applyTheme(next?: ThemeMode): void {
    if (next) theme.value = next;
    document.documentElement.dataset.theme = theme.value;
  }

  function toggleTheme(): void {
    applyTheme(theme.value === "light" ? "dark" : "light");
  }

  function switchTab(tab: TabId): void {
    activeTab.value = tab;
    if (tab === "graph") fitGraphNonce.value += 1;
  }

  function resolvePathsToNodeIds(paths: string[] = []): string[] {
    const nodes = graph.value?.nodes ?? [];
    const norm = (p: string) => p.replaceAll("\\", "/").replace(/^\.\//, "");
    const wanted = new Set(paths.map(norm).filter(Boolean));
    if (!wanted.size) return [];
    const fileMatch = new Map<string, string>();
    const fallbackMatch = new Map<string, string>();
    for (const node of nodes) {
      const p = norm(node.path ?? "");
      if (!wanted.has(p)) continue;
      if (node.kind === "file" || node.kind === "symlink") fileMatch.set(p, node.id);
      else if (!fallbackMatch.has(p)) fallbackMatch.set(p, node.id);
    }
    const out: string[] = [];
    for (const p of wanted) {
      const id = fileMatch.get(p) ?? fallbackMatch.get(p);
      if (id) out.push(id);
    }
    return out;
  }

  function showMethodOverlay(spec: MethodOverlaySpec): void {
    const primaryIds = resolvePathsToNodeIds(spec.primaryPaths ?? []);
    const primarySet = new Set(primaryIds);
    const secondaryIds = resolvePathsToNodeIds(spec.secondaryPaths ?? []).filter((id) => !primarySet.has(id));
    const cycleIds = resolvePathsToNodeIds(spec.cyclePaths ?? []);
    if (secondaryIds.length > 0) overlayToggles.value.blast = true;
    witnessIds.value = primaryIds;
    blastIds.value = secondaryIds;
    methodCycleIds.value = cycleIds;
    methodOverlay.value = {
      method: spec.method || "Method",
      label: spec.label || "Highlighted on graph",
      primaryCount: primaryIds.length,
      secondaryCount: secondaryIds.length,
      cycleCount: cycleIds.length,
    };
    if (spec.dimension === "2d" || spec.dimension === "3d") {
      graphDim.value = spec.dimension;
    }
    activeTab.value = "graph";
    const firstId = primaryIds[0] ?? secondaryIds[0] ?? cycleIds[0];
    if (firstId) {
      const node = nodeMap.value.get(firstId) ?? null;
      if (node) selectedNode.value = node;
      pendingSelectNodeId.value = { id: firstId, nonce: Date.now() };
    }
    fitGraphNonce.value += 1;
  }

  function clearMethodOverlay(): void {
    witnessIds.value = [];
    blastIds.value = [];
    methodCycleIds.value = [];
    methodOverlay.value = null;
  }

  function selectNodeByPath(path: string): void {
    const nodes = graph.value?.nodes ?? [];
    const found =
      nodes.find((n) => n.path === path && (n.kind === "file" || n.kind === "module")) ??
      nodes.find((n) => n.path === path) ??
      null;
    activeTab.value = "graph";
    if (found) {
      selectedNode.value = found;
      inspectorOpen.value = true;
      pendingSelectNodeId.value = { id: found.id, nonce: Date.now() };
    }
  }

  function openGateForPath(path: string): void {
    gatePrefill.value = { files: path, autoRun: Date.now() };
    activeTab.value = "gate";
  }

  function openTestsFor(opts: { files?: string; candidateId?: string }): void {
    testsPrefill.value = {
      files: opts.files ?? testsPrefill.value.files,
      candidateId: opts.candidateId ?? testsPrefill.value.candidateId,
    };
    activeTab.value = "gate";
  }

  async function loadFreshness(): Promise<void> {
    try {
      const data = await api.get<FreshnessReport>("/api/freshness");
      freshness.value = data;
      scipCovered.value = data.settings?.scip_covered_files ?? scipCovered.value;
    } catch {
      freshness.value = { status: "detached" };
    }
  }

  async function loadIndexes(): Promise<void> {
    try {
      const data = await api.get<IndexesResponse>("/api/indexes");
      indexes.value = data.indexes ?? [];
    } catch {
      indexes.value = [];
    }
  }

  async function loadReport(force = false): Promise<GraphReport | null> {
    if (report.value && !force) return report.value;
    try {
      const data = await api.get<GraphReport>("/api/report");
      report.value = data;
      return data;
    } catch {
      return null;
    }
  }

  async function loadEmbeddingMap(force = false): Promise<void> {
    if (!force && embeddingPoints.value.length > 0) return;
    try {
      const data = await api.get<{ points?: EmbeddingPoint[] }>("/api/embedding-map", { max_points: 120 });
      embeddingPoints.value = data.points ?? [];
    } catch {
      embeddingPoints.value = [];
    }
  }

  async function loadGraph(sha?: string | null): Promise<void> {
    const cmp = compareFrom.value && compareFrom.value !== sha ? compareFrom.value : "";
    const key = graphCacheKey(sha, cmp);
    const cached = graphCache.get(key);
    if (cached) {
      revision.value = cached.revision;
      graph.value = cached;
      globalError.value = "";
      graphLoading.value = false;
      scheduleNeighborPrefetch(cached.revision);
      return;
    }

    if (sha) revision.value = sha;
    graphLoading.value = true;
    try {
      const params: Record<string, string> = {};
      if (sha) params.revision = sha;
      if (cmp) params.compare_from = cmp;
      const data = await api.get<GraphRecord>("/api/graph", params, { cancelKey: "active-graph" });
      storeCachedGraph(graphCacheKey(data.revision, cmp), data);
      storeCachedGraph(key, data);
      revision.value = data.revision;
      graph.value = data;
      globalError.value = "";
      scheduleNeighborPrefetch(data.revision);
    } catch (error) {
      if (isAbortError(error)) return;
      globalError.value = `Graph unavailable: ${(error as Error).message}`;
    } finally {
      graphLoading.value = false;
    }
  }

  async function refreshAll(): Promise<void> {
    graphCache.clear();
    const index = await api.get<IndexDescription>("/api/index");
    database.value = index.database ?? "";
    source.value = index.source ?? null;
    revisions.value = index.revisions ?? [];
    readOnly.value = Boolean(index.read_only);
    scipCovered.value = index.scip?.covered_files ?? 0;
    workspace.value = String(index.workspace ?? index.settings?.workspace ?? workspace.value ?? "");

    await Promise.all([loadFreshness(), loadIndexes()]);
    if (revisions.value.length > 0) {
      await Promise.all([loadGraph(revisions.value[0].sha), loadEmbeddingMap(true), loadReport(true)]);
    } else {
      revision.value = null;
      graph.value = null;
      embeddingPoints.value = [];
      report.value = null;
    }
  }

  async function selectDatabase(dbPath: string): Promise<void> {
    await api.post("/api/indexes/select", { database: dbPath });
    clearMethodOverlay();
    await refreshAll();
  }

  let pollTimer: number | null = null;
  async function pollJob(onStatus?: (msg: string, isError?: boolean) => void): Promise<void> {
    if (pollTimer !== null) window.clearTimeout(pollTimer);
    try {
      const current = await api.get<JobStatus>("/api/status");
      job.value = current;
      if (current.status === "running") {
        pollTimer = window.setTimeout(() => void pollJob(onStatus), 600);
      } else if (current.status === "ready") {
        onStatus?.("Index ready.");
        await refreshAll();
      } else if (current.status === "failed") {
        onStatus?.(current.error || "Index failed.", true);
      }
    } catch {
      /* ignore transient poll error */
    }
  }

  async function triggerReindex(): Promise<void> {
    await api.post("/api/reindex", {});
    await pollJob();
  }

  return {
    activeTab,
    theme,
    graphDim,
    sidebarOpen,
    inspectorOpen,
    connectOpen,
    database,
    source,
    workspace,
    readOnly,
    revisions,
    revision,
    compareFrom,
    indexes,
    graph,
    graphLoading,
    selectedNode,
    freshness,
    scipCovered,
    report,
    embeddingPoints,
    ood,
    confidenceGateReasons,
    job,
    globalError,
    overlayToggles,
    witnessIds,
    blastIds,
    methodCycleIds,
    methodOverlay,
    gatePrefill,
    testsPrefill,
    focusSearchNonce,
    auditAutoRunNonce,
    fitGraphNonce,
    pendingSelectNodeId,
    isConnected,
    activeRevisionMeta,
    nodeMap,
    activeOverlays,
    applyTheme,
    toggleTheme,
    switchTab,
    showMethodOverlay,
    clearMethodOverlay,
    selectNodeByPath,
    openGateForPath,
    openTestsFor,
    loadFreshness,
    loadIndexes,
    loadReport,
    loadEmbeddingMap,
    loadGraph,
    refreshAll,
    selectDatabase,
    pollJob,
    triggerReindex,
  };
});
