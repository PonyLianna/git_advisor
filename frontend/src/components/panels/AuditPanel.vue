<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue";
import { api } from "../../api/client";
import { useViewerStore } from "../../stores/viewer";
import type { AuditCandidate, AuditPlan, GraphDimension, JobStatus, VerificationsResponse } from "../../types/api";
import { downloadText, middleTruncate } from "../../utils/format";
import StatusBadge from "../common/StatusBadge.vue";
import MetricCard from "../common/MetricCard.vue";
import VerdictBanner from "../common/VerdictBanner.vue";
import ChartPanel from "../common/ChartPanel.vue";

const store = useViewerStore();

const KINDS = [
  { id: "all", label: "All" },
  { id: "dead_symbol", label: "Dead code" },
  { id: "duplicate_symbol", label: "AST clones" },
  { id: "cycle", label: "Cycles" },
  { id: "misplaced_file", label: "Misplaced" },
];

const activeKind = ref("all");
const scope = ref(".");
const limit = ref(10);
const running = ref(false);
const statusMsg = ref("");
const statusErr = ref(false);
const plan = ref<AuditPlan | null>(null);
const history = ref<VerificationsResponse | null>(null);
const historyErr = ref("");
const verifyState = ref<Record<string, { loading: boolean; message?: string; error?: string; result?: JobStatus["result"] }>>({});

const filteredCandidates = computed(() => {
  const list = plan.value?.candidates ?? [];
  return activeKind.value === "all" ? list : list.filter((c) => c.kind === activeKind.value);
});

const kindCounts = computed(() => {
  const counts: Record<string, number> = {};
  for (const item of plan.value?.candidates ?? []) {
    counts[item.kind] = (counts[item.kind] ?? 0) + 1;
  }
  return counts;
});

function filesOf(candidate: AuditCandidate): string[] {
  return candidate.touched_files ?? candidate.details?.touched_files ?? [];
}

function showCandidateOnGraph(candidate: AuditCandidate, dim: GraphDimension): void {
  const files = filesOf(candidate);
  store.showMethodOverlay({
    method: "Audit",
    label: `Candidate ${candidate.id} (${files.length} file(s))`,
    primaryPaths: files.slice(0, 2),
    secondaryPaths: files.slice(2),
    dimension: dim,
  });
}

async function loadHistory(): Promise<void> {
  historyErr.value = "";
  try {
    history.value = await api.get<VerificationsResponse>("/api/verifications", { limit: 20 });
  } catch (error) {
    historyErr.value = (error as Error).message;
  }
}

async function runAudit(): Promise<void> {
  running.value = true;
  statusErr.value = false;
  statusMsg.value = "Running structural audit…";
  try {
    const res = await api.post<AuditPlan>("/api/optimize-structure", {
      scope: scope.value.trim() || ".",
      limit: Math.max(1, Math.min(30, Number(limit.value) || 10)),
      llm_context: false,
    });
    plan.value = res;
    statusMsg.value = `Audit complete: ${(res.candidates ?? []).length} candidate(s).`;
  } catch (error) {
    statusMsg.value = (error as Error).message;
    statusErr.value = true;
  } finally {
    running.value = false;
  }
}

async function verifyCandidate(candidate: AuditCandidate): Promise<void> {
  verifyState.value[candidate.id] = { loading: true, message: "Verification queued…" };
  try {
    let job = await api.post<JobStatus>("/api/verify-refactor", {
      candidate_id: candidate.id,
      scope: scope.value.trim() || ".",
      async: true,
    });
    const deadline = Date.now() + 180_000;
    while (job.status === "running" && Date.now() < deadline) {
      await new Promise((r) => window.setTimeout(r, 350));
      job = await api.get<JobStatus>("/api/status");
      verifyState.value[candidate.id] = { loading: true, message: `Verification running (${job.kind || "verify-refactor"})…` };
    }
    if (job.status === "failed") {
      verifyState.value[candidate.id] = { loading: false, error: job.error || "Verification failed." };
    } else {
      verifyState.value[candidate.id] = { loading: false, result: job.result ?? (job as unknown as JobStatus["result"]) };
    }
    await loadHistory();
  } catch (error) {
    verifyState.value[candidate.id] = { loading: false, error: (error as Error).message };
  }
}

function exportPlan(): void {
  if (!plan.value) return;
  downloadText("structure-optimization.json", JSON.stringify(plan.value, null, 2), "application/json");
}

function historyTone(verdict?: string) {
  const v = String(verdict ?? "");
  if (v.includes("CERTIFIED")) return "ok";
  if (v.includes("REJECT")) return "danger";
  return "warn";
}

function formatMap(record?: Record<string, number>): string {
  const entries = Object.entries(record ?? {});
  return entries.length ? entries.map(([k, v]) => `${k}=${v}`).join(" · ") : "—";
}

watch(
  () => store.auditAutoRunNonce,
  (val) => {
    if (val > 0) void runAudit();
  },
);

onMounted(() => void loadHistory());
</script>

<template>
  <section class="panel" role="tabpanel" aria-labelledby="tab-audit">
    <div>
      <h1>Audit &amp; Refactor</h1>
      <p class="muted">AST clones, dead code, misplaced files, cycles, and sandboxed verification.</p>
    </div>

    <div class="toolbar">
      <button
        v-for="chip in KINDS"
        :key="chip.id"
        class="button small"
        :class="{ primary: activeKind === chip.id }"
        type="button"
        @click="activeKind = chip.id"
      >
        {{ chip.label }}
      </button>
    </div>

    <div class="form-row">
      <div>
        <label for="audit-scope">Scope</label>
        <input id="audit-scope" v-model="scope" />
      </div>
      <div>
        <label for="audit-limit">Limit</label>
        <input id="audit-limit" v-model.number="limit" type="number" min="1" max="30" />
      </div>
    </div>

    <div class="toolbar">
      <button class="button primary" type="button" :disabled="running" @click="runAudit">Run optimization</button>
      <button class="button" type="button" :disabled="!plan" @click="exportPlan">Export report</button>
    </div>

    <p v-if="statusMsg" class="status" :class="{ error: statusErr }">{{ statusMsg }}</p>

    <template v-if="plan">
      <div class="metric-grid">
        <MetricCard label="Candidates" :value="plan.candidates.length" />
        <MetricCard label="Base revision" :value="String(plan.base_sha || '—').slice(0, 12)" />
        <MetricCard label="Kinds" :value="formatMap(kindCounts)" />
      </div>

      <div v-if="Object.keys(kindCounts).length" class="card">
        <ChartPanel kind="bar" short title="Candidates by kind" :labels="Object.keys(kindCounts)" :values="Object.values(kindCounts)" />
      </div>

      <div v-if="filteredCandidates.length" class="result-stack">
        <article v-for="cand in filteredCandidates" :key="cand.id" class="card">
          <div class="row">
            <StatusBadge :label="cand.id" tone="info" />
            <StatusBadge :label="cand.kind" tone="muted" />
            <strong class="grow">{{ cand.intent || cand.kind }}</strong>
            <span v-if="cand.predictive_rank || cand.rank" class="mono">#{{ cand.predictive_rank || cand.rank }}</span>
          </div>
          <span v-for="p in filesOf(cand).slice(0, 8)" :key="p" class="path" :title="p">{{ middleTruncate(p) }}</span>

          <div class="toolbar" style="margin-top: 8px">
            <button
              type="button"
              class="button small primary"
              :disabled="verifyState[cand.id]?.loading"
              @click="verifyCandidate(cand)"
            >
              Verify in sandbox
            </button>
            <button type="button" class="button small" @click="store.openTestsFor({ candidateId: cand.id })">
              Use in Smart Test Selector
            </button>
            <button type="button" class="button small" @click="showCandidateOnGraph(cand, '2d')">Show on 2D</button>
            <button type="button" class="button small" @click="showCandidateOnGraph(cand, '3d')">Show on 3D</button>
          </div>

          <div v-if="verifyState[cand.id]" style="margin-top: 8px">
            <span v-if="verifyState[cand.id].loading" class="muted">{{ verifyState[cand.id].message }}</span>
            <div v-else-if="verifyState[cand.id].error" class="banner">{{ verifyState[cand.id].error }}</div>
            <template v-else-if="verifyState[cand.id].result">
              <div class="row">
                <VerdictBanner
                  :verdict="verifyState[cand.id].result?.verdict"
                  :detail="verifyState[cand.id].result?.reason || verifyState[cand.id].result?.summary"
                />
                <StatusBadge
                  v-if="verifyState[cand.id].result?.provenance"
                  :label="verifyState[cand.id].result!.provenance!"
                  :tone="verifyState[cand.id].result?.provenance === 'repair_converged' ? 'warn' : 'ok'"
                />
              </div>
            </template>
          </div>
        </article>
      </div>
      <div v-else class="empty">
        <strong>No candidates</strong>
        <p class="muted" style="margin: 4px 0 0">Run optimize-structure or adjust the filter.</p>
      </div>
    </template>

    <h2>Verification history</h2>
    <div v-if="historyErr" class="banner">{{ historyErr }}</div>
    <template v-else-if="history?.items?.length">
      <p class="muted mono" style="font-size: 12px">
        verdicts: {{ formatMap(history.by_verdict) }} | provenance: {{ formatMap(history.by_provenance) }} | stages: {{ formatMap(history.by_stage) }}
      </p>
      <div v-for="(item, idx) in history.items" :key="idx" class="card">
        <div class="row">
          <StatusBadge :label="item.verdict || '—'" :tone="historyTone(item.verdict)" />
          <StatusBadge
            v-if="item.provenance"
            :label="item.provenance"
            :tone="item.provenance === 'repair_converged' ? 'warn' : 'info'"
          />
          <StatusBadge :label="item.stage || 'base'" tone="muted" />
          <span class="grow mono" style="font-size: 12px">{{ String(item.candidate_id || item.verification_id || "").slice(0, 18) }}</span>
          <span class="muted" style="font-size: 12px">{{ String(item.recorded_at || "").replace("T", " ").slice(0, 19) }}</span>
        </div>
        <div class="muted" style="font-size: 13px; margin-top: 4px">
          {{ item.kind || "" }} · {{ item.intent || item.reason || "" }}
        </div>
      </div>
    </template>
    <div v-else class="empty">
      <strong>No verification history</strong>
      <p class="muted" style="margin: 4px 0 0">Run Verify in sandbox to record provenance and verdicts.</p>
    </div>
  </section>
</template>
