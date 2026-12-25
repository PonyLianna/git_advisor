<script setup lang="ts">
import { computed } from "vue";
import { useViewerStore } from "../../stores/viewer";
import MetricCard from "../common/MetricCard.vue";
import StatusBadge from "../common/StatusBadge.vue";
import ChartPanel from "../common/ChartPanel.vue";

const store = useViewerStore();

const metrics = computed(() => {
  const nodes = store.graph?.nodes ?? [];
  const edges = store.graph?.edges ?? [];
  const files = nodes.filter((n) => ["file", "module", "symlink", "submodule"].includes(n.kind)).length;
  const symbols = nodes.filter((n) => ["function", "class", "symbol", "endpoint", "request", "orm_model", "table"].includes(n.kind)).length;
  const rep = store.report;
  const cycles = (rep?.cycles ?? rep?.structure?.cycles ?? rep?.summary?.cycles ?? []).length;
  const godNodes = (rep?.god_nodes ?? rep?.structure?.god_nodes ?? rep?.summary?.god_nodes ?? []).length;

  const counts = { SCIP: 0, AST: 0, HEURISTIC: 0 };
  for (const edge of edges) {
    const method = String(edge.method ?? "").toLowerCase();
    if (method.includes("scip")) counts.SCIP += 1;
    else if (method.includes("heuristic") || method.includes("git-tree")) counts.HEURISTIC += 1;
    else counts.AST += 1;
  }
  const total = Math.max(1, counts.SCIP + counts.AST + counts.HEURISTIC);
  const ood = store.ood;
  const oodLabel = !ood ? "—" : ood.is_ood ? "OOD" : ood.calibrated === false ? "warmup" : "In-distribution";
  const oodHint = ood ? `distance ${ood.distance ?? "—"} / threshold ${ood.threshold ?? "—"}` : "run an advise";

  return {
    files,
    nodesCount: nodes.length,
    symbols,
    edgesCount: edges.length,
    cycles,
    godNodes,
    counts,
    total,
    oodLabel,
    oodHint,
  };
});

function openDriftCommit(sha: string): void {
  store.switchTab("graph");
  void store.loadGraph(sha);
}

function runQuickGate(): void {
  store.openGateForPath("");
}

function runQuickExplore(): void {
  store.switchTab("graph");
  store.focusSearchNonce += 1;
}

function runQuickAudit(): void {
  store.switchTab("audit");
  store.auditAutoRunNonce += 1;
}
</script>

<template>
  <section class="panel" role="tabpanel" aria-labelledby="tab-overview">
    <div>
      <h1>Architecture Health Overview</h1>
      <p class="muted">Repository health at a glance: graph coverage, cycles, freshness, OOD geometry, and quick actions.</p>
    </div>

    <div class="metric-grid overview-grid">
      <MetricCard label="Files" :value="metrics.files" :hint="`${metrics.nodesCount} graph nodes`" clickable title="Open Graph" @click="store.switchTab('graph')" />
      <MetricCard label="Symbols" :value="metrics.symbols" :hint="`${metrics.edgesCount} edges`" clickable title="Open Graph" @click="store.switchTab('graph')" />
      <MetricCard label="SCIP share" :value="`${Math.round((metrics.counts.SCIP / metrics.total) * 100)}%`" :hint="`${metrics.counts.SCIP} edges`" clickable title="Open Graph" @click="store.switchTab('graph')" />
      <MetricCard label="AST share" :value="`${Math.round((metrics.counts.AST / metrics.total) * 100)}%`" :hint="`${metrics.counts.AST} edges`" clickable title="Open Graph" @click="store.switchTab('graph')" />
      <MetricCard label="Heuristic share" :value="`${Math.round((metrics.counts.HEURISTIC / metrics.total) * 100)}%`" :hint="`${metrics.counts.HEURISTIC} edges`" clickable title="Open Graph" @click="store.switchTab('graph')" />
      <MetricCard label="Cycles" :value="metrics.cycles" hint="dependency cycles" clickable title="Open Audit" @click="store.switchTab('audit')" />
      <MetricCard label="God nodes" :value="metrics.godNodes" hint="high fan-in/out" clickable title="Open Graph" @click="store.switchTab('graph')" />
      <MetricCard
        label="Freshness"
        :value="store.freshness?.status || '—'"
        :hint="store.freshness?.commits_behind ? `+${store.freshness.commits_behind} behind` : 'indexed tip'"
        clickable
        title="Open Graph"
        @click="store.switchTab('graph')"
      />
      <MetricCard label="OOD geometry" :value="metrics.oodLabel" :hint="metrics.oodHint" clickable title="Open Advise" @click="store.switchTab('advise')" />
    </div>

    <div class="toolbar">
      <button class="button primary" type="button" @click="runQuickGate">Run Gate</button>
      <button class="button" type="button" @click="runQuickExplore">Explore Symbol</button>
      <button class="button" type="button" @click="runQuickAudit">Run Audit</button>
    </div>

    <div class="card">
      <template v-if="store.ood">
        <div class="row">
          <strong class="grow">OOD geometry</strong>
          <StatusBadge :label="store.ood.is_ood ? 'OOD' : 'In-Distribution'" :tone="store.ood.is_ood ? 'warn' : 'ok'" />
        </div>
        <p class="mono" style="margin: 6px 0 0; font-size: 13px">
          distance={{ store.ood.distance ?? "—" }} · threshold={{ store.ood.threshold ?? "—" }} · eig={{ store.ood.eig ?? "—" }} · eig_threshold={{ store.ood.eig_threshold ?? "—" }} · alpha={{ store.ood.alpha ?? "—" }}
        </p>
        <p v-if="store.confidenceGateReasons.length" class="muted" style="margin: 4px 0 0">
          abstention reasons: {{ store.confidenceGateReasons.join(", ") }}
        </p>
      </template>
      <div v-else class="row">
        <strong>OOD geometry</strong>
        <span class="muted">Run Advise to compute conformal geometry metrics.</span>
      </div>
    </div>

    <div class="map-grid">
      <ChartPanel
        v-if="store.embeddingPoints.length"
        kind="drift"
        :points="store.embeddingPoints"
        :active-sha="store.revision"
        @select-sha="openDriftCommit"
      />
      <ChartPanel
        kind="bar"
        title="Edge source shares"
        :labels="Object.keys(metrics.counts)"
        :values="Object.values(metrics.counts)"
      />
    </div>
  </section>
</template>
