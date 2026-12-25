<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { onClickOutside, useEventListener } from "@vueuse/core";
import { useViewerStore } from "../../stores/viewer";
import type { GraphDimension, GraphLayoutMode, GraphMode, GraphNode } from "../../types/api";
import { middleTruncate } from "../../utils/format";
import { GraphView, type BreadcrumbItem, type GraphCounts } from "../../graph/graphView";
import StatusBadge from "../common/StatusBadge.vue";
import ChartPanel from "../common/ChartPanel.vue";
import GraphMethodBar from "./graph/GraphMethodBar.vue";
import GraphDiffPanel from "./graph/GraphDiffPanel.vue";

const store = useViewerStore();

const cyContainer = ref<HTMLElement | null>(null);
const searchInput = ref<HTMLInputElement | null>(null);
const searchWrap = ref<HTMLElement | null>(null);
const searchQuery = ref("");
const searchOpen = ref(false);

const mode = ref<GraphMode>("files");
const layoutMode = ref<GraphLayoutMode>("hierarchy");
const edgeFilter = ref("");
const showChanges = ref(true);
const diffOnly = ref(false);
const autoRotate = ref(false);

const canGoBack = ref(false);
const canGoUp = ref(false);
const breadcrumbs = ref<BreadcrumbItem[]>([]);
const counts = ref<GraphCounts>({ shownNodes: 0, shownEdges: 0, totalCandidates: 0, truncated: false });
const focusId = ref<string | null>(null);
const focusHops = ref(1);

let graphView: GraphView | null = null;

onClickOutside(searchWrap, () => {
  searchOpen.value = false;
});

const revisionIndex = computed(() => store.revisions.findIndex((r) => r.sha === store.revision));
const canPrev = computed(() => revisionIndex.value >= 0 && revisionIndex.value < store.revisions.length - 1);
const canNext = computed(() => revisionIndex.value > 0);

const edgeRelations = computed(() => {
  const rels = new Set<string>();
  for (const edge of store.graph?.edges ?? []) rels.add(edge.relation);
  return [...rels];
});

const edgeBuckets = computed(() => {
  const buckets = { SCIP: 0, AST: 0, HEURISTIC: 0 };
  for (const edge of store.graph?.edges ?? []) {
    const m = String(edge.method ?? "").toLowerCase();
    if (m.includes("scip")) buckets.SCIP += 1;
    else if (m.includes("heuristic") || m.includes("git-tree")) buckets.HEURISTIC += 1;
    else buckets.AST += 1;
  }
  return buckets;
});

const searchMatches = computed(() => {
  const q = searchQuery.value.trim().toLowerCase();
  if (!q || !store.graph) return [];
  return store.graph.nodes
    .filter((n) => `${n.name || ""} ${n.path || ""} ${n.kind || ""}`.toLowerCase().includes(q))
    .slice(0, 12);
});

const countLine = computed(() => {
  if (store.globalError) return store.globalError;
  if (!store.graph) return "Connect a repository to inspect its graph.";
  const focusNote = focusId.value ? ` · focus: ${middleTruncate(focusId.value, 24)} (${focusHops.value}-hop)` : "";
  return `${counts.value.shownNodes} shown · ${counts.value.shownEdges} edges · total ${store.graph.nodes.length} nodes / ${store.graph.edges.length} edges${focusNote}`;
});

function syncNav(): void {
  if (!graphView) return;
  canGoBack.value = graphView.canGoBack();
  canGoUp.value = graphView.canGoUp();
  breadcrumbs.value = graphView.getBreadcrumbs();
  mode.value = graphView.mode;
  diffOnly.value = graphView.diffOnly;
  focusId.value = graphView.focusId;
  focusHops.value = graphView.focusHops;
  counts.value = graphView.counts();
}

function setDimension(dim: GraphDimension): void {
  store.graphDim = dim;
  graphView?.setDimension(dim);
  if (store.graph) {
    graphView?.applyOverlays(store.activeOverlays);
    requestAnimationFrame(() => graphView?.fit());
  }
}

function selectSearchNode(node: GraphNode): void {
  searchOpen.value = false;
  store.selectedNode = node;
  store.inspectorOpen = true;
  graphView?.select(node.id);
  syncNav();
}

function focusNode(id: string | null, hops = 1): void {
  graphView?.setFocus(id, hops);
  syncNav();
}

function toggleOverlayReport(key: "gods" | "bridges" | "cycles"): void {
  if (store.overlayToggles[key]) void store.loadReport();
}

function goPrevCommit(): void {
  if (canPrev.value) void store.loadGraph(store.revisions[revisionIndex.value + 1].sha);
}

function goNextCommit(): void {
  if (canNext.value) void store.loadGraph(store.revisions[revisionIndex.value - 1].sha);
}

useEventListener(document, "keydown", (event: KeyboardEvent) => {
  if (store.activeTab !== "graph") return;
  const tag = (event.target as HTMLElement | null)?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if (event.key === "Backspace" || (event.altKey && event.key === "ArrowLeft")) {
    if (graphView?.canGoBack()) {
      event.preventDefault();
      graphView.goBack();
    } else if (graphView?.canGoUp()) {
      event.preventDefault();
      graphView.goUp();
    }
  }
});

onMounted(() => {
  if (!cyContainer.value) return;
  graphView = new GraphView(cyContainer.value, {
    onSelect: (node) => {
      store.selectedNode = node;
      store.inspectorOpen = true;
    },
    onExpand: () => syncNav(),
    onNavChange: () => syncNav(),
  });
  graphView.mount();
  graphView.applyTheme(store.theme);
  graphView.setDimension(store.graphDim);
  if (store.graph) {
    graphView.render(store.graph, store.activeOverlays);
    syncNav();
  }
});

onBeforeUnmount(() => {
  graphView?.destroy();
  graphView = null;
});

watch(
  () => store.graph,
  (rec) => {
    if (rec && graphView) {
      graphView.render(rec, store.activeOverlays);
      syncNav();
    }
  },
);

// Lightweight overlay update (no double full layout on commit switches!)
watch(
  () => store.activeOverlays,
  (ov) => {
    if (store.graph && graphView) {
      graphView.applyOverlays(ov);
      syncNav();
    }
  },
  { deep: true },
);

watch(
  () => store.graphDim,
  (dim) => {
    graphView?.setDimension(dim);
    if (store.graph) graphView?.applyOverlays(store.activeOverlays);
  },
);
watch(() => store.theme, (t) => graphView?.applyTheme(t));
watch(
  () => store.fitGraphNonce,
  () => {
    void nextTick(() => {
      graphView?.resize();
      requestAnimationFrame(() => graphView?.fit());
    });
  },
);
watch(
  () => store.pendingSelectNodeId,
  (req) => {
    if (!req) return;
    void nextTick(() => {
      graphView?.select(req.id);
      syncNav();
    });
  },
);
watch(() => store.focusSearchNonce, () => void nextTick(() => searchInput.value?.focus()));
watch(mode, (m) => { graphView?.setMode(m); syncNav(); });
watch(layoutMode, (l) => { graphView?.setLayoutMode(l); syncNav(); });
watch(edgeFilter, (rel) => graphView?.setEdgeFilter(rel));
watch([showChanges, diffOnly], ([sc, d]) => { graphView?.setDiffOptions({ showChanges: sc, diffOnly: d }); syncNav(); });
watch(() => store.compareFrom, () => { if (store.revision) void store.loadGraph(store.revision); });

defineExpose({ focusNode });
</script>

<template>
  <section class="panel" role="tabpanel" aria-labelledby="tab-graph">
    <div class="row">
      <div class="grow">
        <h1>Repository graph</h1>
        <p class="muted">{{ store.activeRevisionMeta?.subject || "Select a repository and commit to explore." }}</p>
      </div>
      <div class="row">
        <StatusBadge v-if="store.graphLoading" label="Loading…" tone="info" />
        <button class="button small" type="button" title="Older commit" :disabled="!canPrev" @click="goPrevCommit">◀ Prev</button>
        <button class="button small" type="button" title="Newer commit" :disabled="!canNext" @click="goNextCommit">Next ▶</button>
        <code v-if="store.revision">{{ store.revision.slice(0, 12) }}</code>
      </div>
    </div>

    <div class="toolbar">
      <div ref="searchWrap" class="search-wrap">
        <input
          ref="searchInput"
          v-model="searchQuery"
          type="search"
          placeholder="Search files, classes, functions…"
          autocomplete="off"
          @focus="searchOpen = true"
          @input="searchOpen = true"
          @keydown.escape="searchOpen = false"
          @keydown.enter.prevent="searchMatches[0] && selectSearchNode(searchMatches[0])"
        />
        <div v-if="searchOpen && searchQuery.trim()" class="search-dropdown">
          <div v-if="!searchMatches.length" class="muted" style="padding: 6px">No matches</div>
          <button v-for="item in searchMatches" :key="item.id" type="button" @click="selectSearchNode(item)">
            <strong>{{ String(item.path || "").endsWith(".ipynb") ? "◈ " : "" }}{{ item.name || item.path }} </strong>
            <span class="muted">{{ item.kind }}</span>
            <small>{{ item.path || "" }}</small>
          </button>
        </div>
      </div>

      <select v-model="mode" style="max-width: 140px" aria-label="Graph granularity">
        <option value="files">Files</option>
        <option value="symbols">Symbols</option>
        <option value="modules">Modules</option>
      </select>

      <select v-model="layoutMode" style="max-width: 190px" title="2D layout mode" aria-label="2D layout mode">
        <option value="hierarchy">Hierarchy (Dagre)</option>
        <option value="subsystems">Subsystems (Boxes)</option>
        <option value="radial">Radial Focus</option>
      </select>

      <select v-model="edgeFilter" style="max-width: 160px" aria-label="Edge relation filter">
        <option value="">All edges</option>
        <option v-for="rel in edgeRelations" :key="rel" :value="rel">{{ rel }}</option>
      </select>

      <select v-model="store.compareFrom" style="max-width: 210px" title="Compare graph against an earlier commit">
        <option value="">Diff vs parent</option>
        <option v-for="rev in store.revisions" :key="rev.sha" :value="rev.sha">
          {{ rev.sha.slice(0, 7) }} — {{ (rev.subject || "commit").slice(0, 32) }}
        </option>
      </select>

      <label><input v-model="showChanges" type="checkbox" /> Diff</label>
      <label><input v-model="diffOnly" type="checkbox" /> Diff only</label>
      <label><input v-model="store.overlayToggles.gods" type="checkbox" @change="toggleOverlayReport('gods')" /> God nodes</label>
      <label><input v-model="store.overlayToggles.bridges" type="checkbox" @change="toggleOverlayReport('bridges')" /> Bridges</label>
      <label><input v-model="store.overlayToggles.cycles" type="checkbox" @change="toggleOverlayReport('cycles')" /> Cycles</label>
      <label><input v-model="store.overlayToggles.blast" type="checkbox" /> Blast</label>
    </div>

    <GraphMethodBar @set-dimension="setDimension" />

    <div class="graph-nav">
      <button class="button small" type="button" :disabled="!canGoBack" title="Previous view (Alt+Left / Backspace)" @click="graphView?.goBack()">← Back</button>
      <button class="button small" type="button" :disabled="!canGoUp" title="Go up one layer" @click="graphView?.goUp()">↑ Up a layer</button>
      <nav class="breadcrumbs" aria-label="Graph layer path">
        <template v-for="(crumb, idx) in breadcrumbs" :key="idx">
          <span v-if="idx > 0" class="crumb-sep">›</span>
          <button type="button" class="crumb" :class="{ active: idx === breadcrumbs.length - 1 }" :disabled="idx === breadcrumbs.length - 1" @click="crumb.action()">
            {{ crumb.label }}
          </button>
        </template>
      </nav>
    </div>

    <div class="graph-stage">
      <div ref="cyContainer" class="cy" />
      <div class="graph-controls">
        <div class="dim-toggle" role="group" aria-label="Graph dimension">
          <button class="button small" :class="{ primary: store.graphDim === '2d' }" type="button" @click="setDimension('2d')">2D</button>
          <button class="button small" :class="{ primary: store.graphDim === '3d' }" type="button" @click="setDimension('3d')">3D</button>
        </div>
        <button
          v-if="store.graphDim === '3d'"
          class="button small"
          :class="{ primary: autoRotate }"
          type="button"
          title="Toggle 3D auto-orbit"
          @click="autoRotate = graphView?.toggleAutoRotate() ?? false"
        >Spin</button>
        <button class="button small" type="button" title="Expand clusters" @click="graphView?.expandAll(); syncNav()">Expand</button>
        <button class="button small" type="button" title="Collapse clusters" @click="graphView?.collapseAll(); syncNav()">Collapse</button>
        <button class="button small" type="button" title="Reset camera" @click="graphView?.resetCamera()">Reset Camera</button>
        <button class="button small" type="button" @click="graphView?.fit()">Fit</button>
        <button class="button small" type="button" @click="graphView?.center()">Center</button>
        <button class="button small" type="button" @click="graphView?.relayout()">Relayout</button>
        <button class="button small" type="button" @click="graphView?.zoomBy(0.8)">−</button>
        <button class="button small" type="button" @click="graphView?.zoomBy(1.2)">+</button>
      </div>
    </div>

    <div class="row">
      <span class="muted">{{ countLine }}</span>
      <StatusBadge
        v-if="counts.truncated"
        :label="`capped at top ${counts.shownNodes} of ${counts.totalCandidates} — use Search or Focus`"
        tone="warn"
      />
      <button v-if="focusId" class="button small" type="button" @click="focusNode(null)">Clear focus</button>
      <span class="grow" />
    </div>

    <div class="legend">
      <span><i class="swatch" style="background: #45c98a" />Added</span>
      <span><i class="swatch" style="background: #e8b54a" />Changed</span>
      <span><i class="swatch dashed" style="border-color: #ff6b78" />Removed</span>
      <span>SCIP: solid thick</span>
      <span>AST: solid thin</span>
      <span>HEURISTIC: dashed</span>
      <span><i class="swatch" style="background: #e0a458" />Notebook (◈)</span>
      <span>2D: smooth cursor wheel zoom · 3D: drag orbit, wheel zoom</span>
    </div>

    <GraphDiffPanel @select-node="selectSearchNode" />

    <div class="map-grid">
      <ChartPanel v-if="store.embeddingPoints.length" kind="embedding" :points="store.embeddingPoints" :active-sha="store.revision" @select-sha="(sha) => store.loadGraph(sha)" />
      <ChartPanel v-if="store.embeddingPoints.length" kind="drift" :points="store.embeddingPoints" :active-sha="store.revision" @select-sha="(sha) => store.loadGraph(sha)" />
      <ChartPanel kind="doughnut" short title="Edge source coverage" :labels="Object.keys(edgeBuckets)" :values="Object.values(edgeBuckets)" />
    </div>
  </section>
</template>
