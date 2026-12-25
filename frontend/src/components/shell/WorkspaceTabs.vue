<script setup lang="ts">
import { useViewerStore } from "../../stores/viewer";
import type { TabId } from "../../types/api";

const store = useViewerStore();

const TABS: Array<{ id: TabId; num: number; label: string }> = [
  { id: "overview", num: 1, label: "Overview" },
  { id: "advise", num: 2, label: "Advise" },
  { id: "graph", num: 3, label: "Graph" },
  { id: "audit", num: 4, label: "Audit & Refactor" },
  { id: "gate", num: 5, label: "Gate & Tests" },
  { id: "corpus", num: 6, label: "Corpus & MCP" },
];
</script>

<template>
  <nav class="tabs" role="tablist" aria-label="Workspace views">
    <button
      v-for="tab in TABS"
      :key="tab.id"
      :id="`tab-${tab.id}`"
      class="tab"
      type="button"
      role="tab"
      :aria-selected="store.activeTab === tab.id"
      @click="store.switchTab(tab.id)"
    >
      {{ tab.num }} {{ tab.label }}
    </button>
    <span class="muted" style="margin-left: auto; white-space: nowrap; font-size: 12px">
      / search · 1–6 tabs · F fit · Esc reset
    </span>
  </nav>
</template>
