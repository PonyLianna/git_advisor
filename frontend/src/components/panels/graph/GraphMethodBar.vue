<script setup lang="ts">
import { ref } from "vue";
import { api } from "../../../api/client";
import { useViewerStore } from "../../../stores/viewer";
import { useAsyncAction } from "../../../composables/useAsyncAction";
import type { AdvisePacket, AuditPlan, GateResult, GraphDimension, SelectTestsResult } from "../../../types/api";
import { middleTruncate } from "../../../utils/format";
import StatusBadge from "../../common/StatusBadge.vue";

const emit = defineEmits<{ setDimension: [dim: GraphDimension] }>();
const store = useViewerStore();
const action = useAsyncAction();
const intent = ref("");

async function runAdvise(): Promise<void> {
  const q = intent.value.trim();
  if (!q) {
    action.status.value = "Enter an intent first.";
    return;
  }
  await action.run(
    "Running advise…",
    () => api.post<AdvisePacket>("/api/advise", { intent: q, scope: ".", top_k: 8, llm_context: false }),
    (packet) => {
      const anchors = (packet.grounding?.anchors ?? []).map((a) => (typeof a === "string" ? a : a.path ?? "")).filter(Boolean);
      const ranked = (packet.impact?.files ?? []).map((f) => f.path).filter(Boolean);
      store.showMethodOverlay({
        method: "Advise",
        label: `"${middleTruncate(q, 36)}" · ${packet.problem_risk?.level || "—"} risk`,
        primaryPaths: anchors.length ? anchors : ranked.slice(0, 2),
        secondaryPaths: ranked,
      });
      return `Highlighted ${ranked.length} impacted file(s).`;
    },
  );
}

async function runGate(): Promise<void> {
  const selPath = store.selectedNode?.path;
  await action.run(
    "Running gate…",
    () => api.post<GateResult>("/api/gate", selPath ? { staged: false, files: [selPath] } : { staged: false }),
    (result) => {
      const changed = result.changed_files ?? (selPath ? [selPath] : []);
      const blastFiles = [
        ...(result.risk_axes?.upstream?.files ?? []),
        ...(result.risk_axes?.downstream?.files ?? []),
      ];
      const cycleFiles = (result.new_cycles ?? []).flatMap((c) => c.files ?? []);
      store.showMethodOverlay({
        method: `Gate: ${result.verdict || "—"}`,
        label: changed.length ? `${changed.length} changed file(s)` : "Clean working tree",
        primaryPaths: changed,
        secondaryPaths: blastFiles,
        cyclePaths: cycleFiles,
      });
      return `Gate ${result.verdict} (${Math.round(result.elapsed_ms ?? 0)} ms).`;
    },
  );
}

async function runAudit(): Promise<void> {
  await action.run(
    "Auditing structure…",
    () => api.post<AuditPlan>("/api/optimize-structure", { scope: ".", limit: 10, llm_context: false }),
    (plan) => {
      const candidates = plan.candidates ?? [];
      const topFiles = candidates[0]?.touched_files ?? candidates[0]?.details?.touched_files ?? [];
      const otherFiles = candidates.slice(1).flatMap((c) => c.touched_files ?? c.details?.touched_files ?? []);
      store.showMethodOverlay({
        method: "Audit",
        label: `${candidates.length} structural candidate(s)`,
        primaryPaths: topFiles,
        secondaryPaths: otherFiles,
      });
      return `Audit highlighted ${candidates.length} candidate(s).`;
    },
  );
}

async function runTests(): Promise<void> {
  const sel = store.selectedNode;
  if (!sel?.path) {
    action.status.value = "Select a node first to highlight its tests.";
    return;
  }
  await action.run(
    "Selecting tests…",
    () =>
      api.post<SelectTestsResult>("/api/select-tests", {
        touched_files: [sel.path!],
        touched_symbols: sel.name && sel.kind !== "file" ? [sel.name] : [],
        limit: 8,
      }),
    (res) => {
      const testPaths = (res.selected_tests ?? []).map((t) => t.path).filter(Boolean);
      store.showMethodOverlay({
        method: "Select Tests",
        label: `${testPaths.length} test(s) for ${middleTruncate(sel.name || sel.path, 26)}`,
        primaryPaths: [sel.path!],
        secondaryPaths: testPaths,
      });
      return `Highlighted ${testPaths.length} regression test(s).`;
    },
  );
}
</script>

<template>
  <div class="method-bar">
    <input
      v-model="intent"
      type="text"
      placeholder="Run Advise on graph (e.g. fix freshness cache)…"
      autocomplete="off"
      @keydown.enter.prevent="runAdvise"
    />
    <button class="button small primary" type="button" :disabled="action.loading.value" @click="runAdvise">Advise</button>
    <button class="button small" type="button" :disabled="action.loading.value" title="Run pre-commit gate on working tree" @click="runGate">Gate</button>
    <button class="button small" type="button" :disabled="action.loading.value" title="Run optimize-structure and highlight candidates" @click="runAudit">Audit</button>
    <button class="button small" type="button" :disabled="action.loading.value" title="Select minimal tests for selected node" @click="runTests">Select tests</button>
    <span v-if="action.status.value" class="muted" style="font-size: 12px">{{ action.status.value }}</span>
  </div>

  <div v-if="store.methodOverlay" class="overlay-banner">
    <StatusBadge :label="store.methodOverlay.method" tone="info" />
    <strong>{{ store.methodOverlay.label }}</strong>
    <StatusBadge v-if="store.methodOverlay.primaryCount" :label="`${store.methodOverlay.primaryCount} primary (green)`" tone="ok" />
    <StatusBadge v-if="store.methodOverlay.secondaryCount" :label="`${store.methodOverlay.secondaryCount} related (blue)`" tone="info" />
    <StatusBadge v-if="store.methodOverlay.cycleCount" :label="`${store.methodOverlay.cycleCount} cycle (purple)`" tone="warn" />
    <span class="grow" />
    <button class="button small" :class="{ primary: store.graphDim === '2d' }" type="button" @click="emit('setDimension', '2d')">2D</button>
    <button class="button small" :class="{ primary: store.graphDim === '3d' }" type="button" @click="emit('setDimension', '3d')">3D</button>
    <button class="button small" type="button" @click="store.clearMethodOverlay()">Clear</button>
  </div>
</template>
