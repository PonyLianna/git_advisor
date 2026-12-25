<script setup lang="ts">
import { computed } from "vue";
import { useViewerStore } from "../../../stores/viewer";
import type { GraphNode } from "../../../types/api";
import { middleTruncate } from "../../../utils/format";
import StatusBadge from "../../common/StatusBadge.vue";

const emit = defineEmits<{ selectNode: [node: GraphNode] }>();
const store = useViewerStore();

const summary = computed(() => {
  const delta = store.graph?.delta;
  if (!delta) return null;
  const addedNodes = delta.added_nodes ?? [];
  const changedNodes = delta.changed_nodes ?? [];
  const removedNodes = delta.removed_nodes ?? [];
  const addedEdges = delta.added_edges ?? [];
  const removedEdges = delta.removed_edges ?? [];
  return {
    addedNodes,
    changedNodes,
    removedNodes,
    addedEdges,
    removedEdges,
    totalNodes: addedNodes.length + changedNodes.length + removedNodes.length,
  };
});
</script>

<template>
  <template v-if="summary">
    <div class="diff-bar">
      <span class="muted">{{ store.graph?.compare_from ? `vs ${store.graph.compare_from.slice(0, 7)}:` : "vs parent:" }}</span>
      <StatusBadge :label="`+${summary.addedNodes.length} nodes`" :tone="summary.addedNodes.length ? 'ok' : 'muted'" />
      <StatusBadge :label="`~${summary.changedNodes.length} changed`" :tone="summary.changedNodes.length ? 'warn' : 'muted'" />
      <StatusBadge :label="`−${summary.removedNodes.length} removed`" :tone="summary.removedNodes.length ? 'danger' : 'muted'" />
      <StatusBadge :label="`+${summary.addedEdges.length} edges`" :tone="summary.addedEdges.length ? 'ok' : 'muted'" />
      <StatusBadge :label="`−${summary.removedEdges.length} edges`" :tone="summary.removedEdges.length ? 'danger' : 'muted'" />
    </div>

    <details v-if="summary.totalNodes > 0" class="card">
      <summary>Commit graph changes ({{ summary.totalNodes }})</summary>
      <div class="diff-list">
        <button v-for="n in summary.addedNodes.slice(0, 20)" :key="`a-${n.id}`" class="diff-row" type="button" @click="emit('selectNode', n)">
          <StatusBadge label="+" tone="ok" />
          <span class="mono">{{ n.kind }}</span>
          <span class="path grow" :title="n.path">{{ middleTruncate(n.name || n.path, 40) }}</span>
        </button>
        <button
          v-for="(item, idx) in summary.changedNodes.slice(0, 20)"
          :key="`c-${idx}`"
          class="diff-row"
          type="button"
          @click="(item.after || item.before) && emit('selectNode', (item.after || item.before)!)"
        >
          <StatusBadge label="~" tone="warn" />
          <span class="mono">{{ (item.after || item.before)?.kind }}</span>
          <span class="path grow" :title="(item.after || item.before)?.path">
            {{ middleTruncate((item.after || item.before)?.name || (item.after || item.before)?.path, 40) }}
          </span>
        </button>
        <button v-for="n in summary.removedNodes.slice(0, 20)" :key="`r-${n.id}`" class="diff-row" type="button" @click="emit('selectNode', n)">
          <StatusBadge label="−" tone="danger" />
          <span class="mono">{{ n.kind }}</span>
          <span class="path grow" :title="n.path">{{ middleTruncate(n.name || n.path, 40) }}</span>
        </button>
      </div>
    </details>
  </template>
</template>
