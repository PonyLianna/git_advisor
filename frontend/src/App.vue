<script setup lang="ts">
import { onMounted, ref, watch } from "vue";
import { useEventListener } from "@vueuse/core";
import { useViewerStore } from "./stores/viewer";
import type { TabId } from "./types/api";
import AppHeader from "./components/shell/AppHeader.vue";
import WorkspaceTabs from "./components/shell/WorkspaceTabs.vue";
import HistorySidebar from "./components/shell/HistorySidebar.vue";
import NodeInspector from "./components/shell/NodeInspector.vue";
import OverviewPanel from "./components/panels/OverviewPanel.vue";
import AdvisePanel from "./components/panels/AdvisePanel.vue";
import GraphPanel from "./components/panels/GraphPanel.vue";
import AuditPanel from "./components/panels/AuditPanel.vue";
import GatePanel from "./components/panels/GatePanel.vue";
import CorpusPanel from "./components/panels/CorpusPanel.vue";

const store = useViewerStore();
const contentEl = ref<HTMLElement | null>(null);
const graphPanelRef = ref<InstanceType<typeof GraphPanel> | null>(null);

const TAB_KEYS: TabId[] = ["overview", "advise", "graph", "audit", "gate", "corpus"];

watch(
  () => store.activeTab,
  () => {
    if (contentEl.value) contentEl.value.scrollTop = 0;
  },
);

useEventListener(document, "keydown", (event: KeyboardEvent) => {
  const tag = (event.target as HTMLElement | null)?.tagName;
  const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
  if (event.key === "Escape") {
    store.sidebarOpen = false;
    store.inspectorOpen = false;
    return;
  }
  if (typing) return;
  if (["1", "2", "3", "4", "5", "6"].includes(event.key)) {
    store.switchTab(TAB_KEYS[Number(event.key) - 1]);
  } else if (event.key === "/") {
    event.preventDefault();
    store.switchTab("graph");
    store.focusSearchNonce += 1;
  } else if (event.key.toLowerCase() === "f") {
    store.fitGraphNonce += 1;
  }
});

onMounted(() => {
  store.applyTheme();
  void store.refreshAll().catch((err: Error) => {
    store.globalError = `Viewer loading failed: ${err.message}`;
  });
});
</script>

<template>
  <div class="shell">
    <AppHeader />
    <WorkspaceTabs />
    <main class="workspace">
      <HistorySidebar />
      <section ref="contentEl" class="content">
        <OverviewPanel v-show="store.activeTab === 'overview'" />
        <AdvisePanel v-show="store.activeTab === 'advise'" />
        <GraphPanel ref="graphPanelRef" v-show="store.activeTab === 'graph'" />
        <AuditPanel v-show="store.activeTab === 'audit'" />
        <GatePanel v-show="store.activeTab === 'gate'" />
        <CorpusPanel v-show="store.activeTab === 'corpus'" />
      </section>
      <NodeInspector @focus-node="(id, hops) => graphPanelRef?.focusNode(id, hops)" />
    </main>
  </div>
</template>
