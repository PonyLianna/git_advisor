<script setup lang="ts">
import { computed } from "vue";
import { Download, Menu, Moon, PanelRight, Plug, RefreshCw, Sun } from "@lucide/vue";
import { useViewerStore } from "../../stores/viewer";
import { downloadText } from "../../utils/format";
import StatusBadge from "../common/StatusBadge.vue";

const store = useViewerStore();

const freshnessTone = computed(() => {
  const s = store.freshness?.status;
  return s === "current" || s === "fresh" ? "ok" : "warn";
});

const freshnessLabel = computed(() => {
  const f = store.freshness;
  if (!f) return "Freshness: —";
  return `Freshness: ${f.status || "current"}${f.commits_behind ? ` (+${f.commits_behind})` : ""}`;
});

const showReindex = computed(() => Boolean(store.freshness?.status && store.freshness.status !== "detached"));

async function onSelectIndex(event: Event): Promise<void> {
  const target = event.target as HTMLSelectElement;
  if (target.value) await store.selectDatabase(target.value);
}

async function exportReport(): Promise<void> {
  const rep = await store.loadReport(true);
  if (rep?.markdown) downloadText("GRAPH_REPORT.md", rep.markdown, "text/markdown");
}
</script>

<template>
  <header class="app-bar">
    <button
      class="button small drawer-toggle"
      type="button"
      aria-label="Toggle history sidebar"
      @click="store.sidebarOpen = !store.sidebarOpen"
    >
      <Menu :size="15" />
    </button>

    <a class="brand" href="/">◈ git-advisor</a>

    <div class="source-label">
      <span class="dot" :class="{ connected: store.isConnected }" />
      <span class="source-name" :title="store.source ?? ''">{{ store.source || "No repository connected" }}</span>
    </div>

    <select
      aria-label="Switch index"
      title="Switch indexed repository"
      style="max-width: 220px"
      :value="store.database"
      @change="onSelectIndex"
    >
      <option v-for="item in store.indexes" :key="item.database" :value="item.database">
        {{ item.name }} ({{ item.snapshots }})
      </option>
    </select>

    <StatusBadge :label="freshnessLabel" :tone="freshnessTone" />

    <button v-if="showReindex" class="button small" type="button" @click="store.triggerReindex()">
      <RefreshCw :size="13" />
      Re-index
    </button>

    <StatusBadge
      :label="store.scipCovered > 0 ? `SCIP ${store.scipCovered}` : 'AST only'"
      :tone="store.scipCovered > 0 ? 'info' : 'muted'"
    />

    <button class="button small" type="button" title="Toggle theme" @click="store.toggleTheme()">
      <Moon v-if="store.theme === 'light'" :size="14" />
      <Sun v-else :size="14" />
    </button>

    <button class="button small" type="button" title="Download GRAPH_REPORT.md" @click="exportReport">
      <Download :size="13" />
      Export report
    </button>

    <button class="button small primary" type="button" @click="store.connectOpen = !store.connectOpen; store.sidebarOpen = true">
      <Plug :size="13" />
      Connect
    </button>

    <button
      class="button small drawer-toggle"
      type="button"
      aria-label="Toggle inspector"
      @click="store.inspectorOpen = !store.inspectorOpen"
    >
      <PanelRight :size="15" />
      Inspector
    </button>
  </header>
</template>
