<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { useClipboard } from "@vueuse/core";
import { Check, Copy, RefreshCw, X } from "@lucide/vue";
import { api } from "../../api/client";
import { useViewerStore } from "../../stores/viewer";
import type { ExploreResult, GraphNode, SelectTestsResult } from "../../types/api";
import { middleTruncate, pct } from "../../utils/format";
import StatusBadge from "../common/StatusBadge.vue";
import CodeViewer from "../common/CodeViewer.vue";

const emit = defineEmits<{ focusNode: [id: string, hops: number] }>();
const store = useViewerStore();
const { copy, copied } = useClipboard();

const exploreResult = ref<ExploreResult | null>(null);
const exploreStatus = ref("");
const exploreErr = ref(false);
const minimalTests = ref<SelectTestsResult | null>(null);
const crossRepoItems = ref<unknown[] | null>(null);
const crossRepoErr = ref("");
const crossRepoLoading = ref(false);

const node = computed(() => store.selectedNode);
const isCluster = computed(() => String(node.value?.id ?? "").startsWith("cluster:"));
const isNotebook = computed(() => String(node.value?.path ?? "").endsWith(".ipynb"));

const outgoing = computed(() => {
  if (!node.value || !store.graph) return [];
  return store.graph.edges.filter((e) => e.source === node.value!.id && e.relation !== "CONTAINS");
});

const incoming = computed(() => {
  if (!node.value || !store.graph) return [];
  return store.graph.edges.filter((e) => e.target === node.value!.id && e.relation !== "CONTAINS");
});

const exploreBlast = computed(() => {
  const b = exploreResult.value?.blast_radius;
  if (!b || !Object.keys(b).length) return null;
  const ci = b.conformal_ci ?? b;
  return {
    est: ci.size_point_estimate ?? "—",
    move: ci.movement_probability != null ? pct(ci.movement_probability) : "—",
    files: b.files?.length ?? 0,
  };
});

const suggestedTests = computed(() => {
  const r = exploreResult.value;
  return r?.minimal_tests ?? r?.tests ?? r?.suggested_tests ?? [];
});

async function runExplore(target: GraphNode | null = node.value): Promise<void> {
  if (!target || String(target.id).startsWith("cluster:")) return;
  exploreResult.value = null;
  minimalTests.value = null;
  exploreErr.value = false;
  exploreStatus.value = "Exploring symbol…";

  const cleanPath = String(target.path || target.fullName || "").replaceAll("\\", "/");
  const isFileNode = ["file", "module", "symlink", "submodule"].includes(target.kind);
  const body: Record<string, unknown> = {
    query: isFileNode ? "" : (target.name || target.fullName || ""),
    symbol: isFileNode ? null : (target.name || target.fullName || null),
    file: cleanPath || null,
    scope: ".",
    max_tokens: 2200,
  };
  if (store.workspace) body.workspace = store.workspace;

  try {
    const res = await api.post<ExploreResult>("/api/explore", body);
    exploreResult.value = res;
    const hit = res.targets?.[0]?.name || res.targets?.[0]?.symbol || target.name || target.path;
    exploreStatus.value = `Explored ${hit}.`;
  } catch (error) {
    exploreStatus.value = (error as Error).message;
    exploreErr.value = true;
  }
}

async function selectMinimalTests(): Promise<void> {
  if (!node.value) return;
  exploreErr.value = false;
  exploreStatus.value = "Selecting minimal tests…";
  try {
    const res = await api.post<SelectTestsResult>("/api/select-tests", {
      touched_files: node.value.path ? [node.value.path] : [],
      touched_symbols: node.value.name && node.value.kind !== "file" ? [node.value.name] : [],
      limit: 5,
    });
    minimalTests.value = res;
    exploreStatus.value = `Selected ${res.selected_count ?? 0} test file(s).`;
  } catch (error) {
    exploreStatus.value = (error as Error).message;
    exploreErr.value = true;
  }
}

async function checkCrossRepo(): Promise<void> {
  if (!node.value || !store.workspace) return;
  crossRepoLoading.value = true;
  crossRepoErr.value = "";
  try {
    const cleanPath = String(node.value.path || node.value.fullName || "").replaceAll("\\", "/");
    const isFileNode = ["file", "module", "symlink", "submodule"].includes(node.value.kind);
    const res = await api.post<ExploreResult>("/api/explore", {
      query: isFileNode ? "" : (node.value.name || node.value.fullName || ""),
      symbol: isFileNode ? null : (node.value.name || node.value.fullName || null),
      file: cleanPath || null,
      workspace: store.workspace,
      max_tokens: 2000,
    });
    const fed = res.federation ?? res.cross_repo ?? {};
    crossRepoItems.value = fed.databases ?? fed.imports ?? res.databases ?? [];
  } catch (error) {
    crossRepoErr.value = (error as Error).message;
  } finally {
    crossRepoLoading.value = false;
  }
}

function jumpTo(targetId: string): void {
  const target = store.nodeMap.get(targetId);
  if (!target) return;
  store.selectedNode = target;
  store.pendingSelectNodeId = { id: target.id, nonce: Date.now() };
}

function nodeLabel(id: string): string {
  const target = store.nodeMap.get(id);
  return middleTruncate(target ? (target.name || target.path || id) : id, 28);
}

watch(
  () => node.value?.id,
  () => {
    crossRepoItems.value = null;
    crossRepoErr.value = "";
    if (node.value && !isCluster.value) void runExplore(node.value);
    else {
      exploreResult.value = null;
      exploreStatus.value = "";
    }
  },
);
</script>

<template>
  <aside class="inspector" :class="{ open: store.inspectorOpen }" aria-label="Graph inspector">
    <div class="row" style="margin-bottom: 8px">
      <h2 class="grow" style="margin: 0">Inspector</h2>
      <button class="button small drawer-toggle" type="button" @click="store.inspectorOpen = false">
        <X :size="14" />
        Close
      </button>
    </div>

    <p v-if="!node" class="muted">Select a node to see its connections and source locations.</p>

    <template v-else>
      <div class="card">
        <strong>{{ node.fullName || node.label || node.name || node.id }}</strong>
        <div class="muted" style="font-size: 12px">
          {{ isNotebook ? "notebook · " : "" }}{{ node.kind || "node" }}{{ node.degree != null ? ` · degree ${node.degree}` : "" }}
        </div>
        <span v-if="node.path" class="path" :title="`${node.path}:${node.line || 1}`">
          {{ middleTruncate(`${node.path}:${node.line || 1}`, 42) }}
        </span>

        <div class="row" style="margin-top: 8px">
          <template v-if="!isCluster">
            <button class="button small" type="button" @click="emit('focusNode', node.id, 1)">Focus 1-hop</button>
            <button class="button small" type="button" @click="emit('focusNode', node.id, 2)">Focus 2-hop</button>
            <button class="button small primary" type="button" @click="runExplore(node)">Explore symbol</button>
          </template>
          <button v-if="node.path" class="button small" type="button" @click="store.openTestsFor({ files: node.path })">
            Select tests
          </button>
          <button v-if="node.path" class="button small" type="button" @click="store.openGateForPath(node.path)">
            Run Gate
          </button>
          <button v-if="node.path" class="button small" type="button" @click="copy(`${node.path}:${node.line || 1}`)">
            <Check v-if="copied" :size="12" />
            <Copy v-else :size="12" />
            {{ copied ? "Copied" : "Copy path" }}
          </button>
        </div>
      </div>

      <div class="card">
        <div class="row" style="margin-bottom: 6px">
          <h3 class="grow" style="margin: 0">Explore</h3>
          <button v-if="!isCluster" class="button small" type="button" @click="runExplore(node)">
            <RefreshCw :size="12" />
            Refresh
          </button>
        </div>
        <p v-if="exploreStatus" class="status" :class="{ error: exploreErr }">{{ exploreStatus }}</p>
        <p v-if="isCluster" class="muted">Expand the cluster to explore symbols.</p>

        <template v-else-if="minimalTests">
          <div class="card">
            <strong>{{ minimalTests.selected_count ?? 0 }} minimal test file(s) · −{{ minimalTests.suite_reduction_pct ?? 0 }}%</strong>
            <div v-for="t in minimalTests.selected_tests ?? []" :key="t.path" class="row" style="margin-top: 6px">
              <span class="path grow" :title="t.path">{{ middleTruncate(t.path, 30) }}</span>
              <button class="button small" type="button" @click="store.openTestsFor({ files: t.path })">Open Gate</button>
            </div>
          </div>
        </template>

        <template v-else-if="exploreResult">
          <div class="row" style="margin-bottom: 8px">
            <StatusBadge :label="`explore: ${exploreResult.schema || 'explore-v1'}`" tone="info" />
            <StatusBadge :label="`${exploreResult.snippets?.length ?? 0} snippet(s)`" tone="muted" />
            <span class="grow" />
            <button class="button small" type="button" @click="selectMinimalTests">Select minimal tests</button>
          </div>

          <div v-if="exploreResult.callers?.length" class="card">
            <h3>1–2 hop callers ({{ exploreResult.callers.length }})</h3>
            <div v-for="(item, i) in exploreResult.callers.slice(0, 8)" :key="i" class="inspector-hop" :title="`${item.path || ''}:${item.line || ''}`">
              <span class="mono path">{{ item.symbol || item.name || item.path }}</span>
              <small v-if="item.path && item.symbol" class="muted path">{{ middleTruncate(`${item.path}:${item.line || ''}`, 34) }}</small>
            </div>
          </div>

          <div v-if="exploreResult.callees?.length" class="card">
            <h3>1–2 hop callees ({{ exploreResult.callees.length }})</h3>
            <div v-for="(item, i) in exploreResult.callees.slice(0, 8)" :key="i" class="inspector-hop" :title="`${item.path || ''}:${item.line || ''}`">
              <span class="mono path">{{ item.symbol || item.name || item.path }}</span>
              <small v-if="item.path && item.symbol" class="muted path">{{ middleTruncate(`${item.path}:${item.line || ''}`, 34) }}</small>
            </div>
          </div>

          <div v-if="exploreBlast" class="card">
            <h3>Blast radius</h3>
            <div class="muted mono" style="font-size: 12px">
              est={{ exploreBlast.est }} · P(move)={{ exploreBlast.move }} · files={{ exploreBlast.files }}
            </div>
          </div>

          <div v-if="suggestedTests.length" class="card">
            <h3>Suggested tests</h3>
            <div v-for="(item, i) in suggestedTests.slice(0, 6)" :key="i" class="path">
              {{ typeof item === "string" ? item : (item.path || item.name) }}
            </div>
          </div>

          <div v-for="(snippet, i) in (exploreResult.snippets ?? []).slice(0, 4)" :key="i" class="card">
            <CodeViewer
              :text="snippet.text"
              :start-line="snippet.start_line ?? snippet.line ?? 1"
              :language="snippet.language"
              :title="snippet.path"
              :cell="snippet.cell ?? null"
            />
          </div>
        </template>
      </div>

      <div class="card">
        <div class="row" style="margin-bottom: 6px">
          <h3 class="grow" style="margin: 0">Cross-Repo Blast Radius</h3>
          <button class="button small" type="button" :disabled="!store.workspace || crossRepoLoading" @click="checkCrossRepo">
            Check cross-repo
          </button>
        </div>
        <div v-if="crossRepoErr" class="banner">{{ crossRepoErr }}</div>
        <template v-else-if="crossRepoItems">
          <div v-if="crossRepoItems.length" class="mono muted" style="font-size: 12px">
            <div v-for="(item, i) in crossRepoItems.slice(0, 12)" :key="i">
              {{ typeof item === "string" ? item : JSON.stringify(item) }}
            </div>
          </div>
          <p v-else class="muted">No cross-repo import edges reported.</p>
        </template>
        <p v-else class="muted">
          {{ store.workspace ? `Workspace: ${store.workspace}` : "Connect a workspace to inspect federated impact." }}
        </p>
      </div>

      <div class="card">
        <h3>Outgoing ({{ outgoing.length }})</h3>
        <template v-if="outgoing.length">
          <button
            v-for="(edge, i) in outgoing.slice(0, 20)"
            :key="i"
            class="inspector-edge"
            type="button"
            :title="`${edge.relation} via ${edge.method || 'ast'} (${edge.path || ''}:${edge.line || ''})`"
            @click="jumpTo(edge.target)"
          >
            <span class="mono muted" style="font-size: 12px">{{ edge.relation }}</span>
            <span class="path">{{ nodeLabel(edge.target) }}</span>
          </button>
        </template>
        <p v-else class="muted">None</p>
      </div>

      <div class="card">
        <h3>Incoming ({{ incoming.length }})</h3>
        <template v-if="incoming.length">
          <button
            v-for="(edge, i) in incoming.slice(0, 20)"
            :key="i"
            class="inspector-edge"
            type="button"
            :title="`${edge.relation} via ${edge.method || 'ast'} (${edge.path || ''}:${edge.line || ''})`"
            @click="jumpTo(edge.source)"
          >
            <span class="mono muted" style="font-size: 12px">{{ edge.relation }}</span>
            <span class="path">{{ nodeLabel(edge.source) }}</span>
          </button>
        </template>
        <p v-else class="muted">None</p>
      </div>
    </template>
  </aside>
</template>
