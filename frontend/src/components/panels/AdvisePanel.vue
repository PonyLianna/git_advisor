<script setup lang="ts">
import { computed, ref } from "vue";
import { useClipboard } from "@vueuse/core";
import { api } from "../../api/client";
import { useViewerStore } from "../../stores/viewer";
import type { AdvisePacket, ExploreResult, GraphDimension } from "../../types/api";
import { middleTruncate, pct } from "../../utils/format";
import StatusBadge from "../common/StatusBadge.vue";
import MetricCard from "../common/MetricCard.vue";
import ChartPanel from "../common/ChartPanel.vue";
import CodeViewer from "../common/CodeViewer.vue";

const store = useViewerStore();
const { copy } = useClipboard();

const intent = ref("");
const scope = ref(".");
const topK = ref(5);
const includeSnippets = ref(false);
const maxTokens = ref(2000);
const running = ref(false);
const statusMsg = ref("");
const statusErr = ref(false);
const packet = ref<AdvisePacket | null>(null);
const crossRepoItems = ref<unknown[] | null>(null);
const crossRepoErr = ref("");
const crossRepoLoading = ref(false);

const ood = computed(() => packet.value?.confidence_gate?.ood_geometry ?? packet.value?.ood_geometry ?? null);

const oodBar = computed(() => {
  if (!ood.value) return null;
  const scaleMax = Math.max(Number(ood.value.threshold || 1) * 1.4, Number(ood.value.distance || 0) * 1.1, 0.01);
  return {
    distPct: Math.max(2, Math.min(100, (Number(ood.value.distance || 0) / scaleMax) * 100)),
    thrPct: Math.max(2, Math.min(100, (Number(ood.value.threshold || 0) / scaleMax) * 100)),
  };
});

const freshnessSummary = computed(() => {
  const f = packet.value?.envelope?.freshness;
  if (!f) return "";
  const parts: string[] = [];
  if (f.commits_behind) parts.push(`${f.commits_behind} commit${f.commits_behind === 1 ? "" : "s"} behind`);
  if (f.diverged) parts.push("diverged from HEAD");
  if (f.stale_focus_files?.length) parts.push(`${f.stale_focus_files.length} dirty focus file${f.stale_focus_files.length === 1 ? "" : "s"}`);
  if (f.worktree_mismatch) parts.push("worktree mismatch");
  return parts.length ? parts.join(", ") : "out of sync with local repository";
});

const confidenceTone = computed(() => {
  const t = packet.value?.envelope?.confidence_tier;
  if (t === "high") return "ok";
  if (t === "low" || t === "speculative") return "warn";
  return "info";
});

function showOnGraph(dim: GraphDimension): void {
  if (!packet.value) return;
  const anchorPaths = (packet.value.grounding?.anchors ?? [])
    .map((a) => (typeof a === "string" ? a : a.path ?? ""))
    .filter(Boolean);
  const impactedPaths = (packet.value.impact?.files ?? []).map((f) => f.path).filter(Boolean);
  store.showMethodOverlay({
    method: "Advise",
    label: `"${middleTruncate(packet.value.intent ?? "", 34)}"`,
    primaryPaths: anchorPaths.length ? anchorPaths : impactedPaths.slice(0, 2),
    secondaryPaths: impactedPaths,
    dimension: dim,
  });
}

async function runAdvise(): Promise<void> {
  if (!intent.value.trim()) return;
  running.value = true;
  statusErr.value = false;
  statusMsg.value = "Running advise…";
  crossRepoItems.value = null;
  crossRepoErr.value = "";

  try {
    const res = await api.post<AdvisePacket>("/api/advise", {
      intent: intent.value.trim(),
      scope: scope.value.trim() || ".",
      top_k: Number(topK.value) || 5,
      llm_context: false,
      include_snippets: includeSnippets.value,
      max_tokens: Number(maxTokens.value) || 2000,
    });
    packet.value = res;
    store.ood = res.confidence_gate?.ood_geometry ?? res.ood_geometry ?? null;
    store.confidenceGateReasons = res.confidence_gate?.reasons ?? [];
    store.witnessIds = (res.grounding?.anchors ?? [])
      .map((a) => (typeof a === "string" ? "" : a.id ?? ""))
      .filter(Boolean);
    statusMsg.value = `Advise complete for base ${String(res.base_sha || "").slice(0, 8)}.`;
  } catch (error) {
    statusMsg.value = (error as Error).message;
    statusErr.value = true;
  } finally {
    running.value = false;
  }
}

async function copyLlmContext(): Promise<void> {
  if (!packet.value) return;
  try {
    const cached = packet.value.llm_context;
    const text = cached
      ? typeof cached === "string"
        ? cached
        : JSON.stringify(cached, null, 2)
      : JSON.stringify(
          {
            schema: "llm-advisory-context-v1",
            base: String(packet.value.base_sha || "").slice(0, 12),
            intent: packet.value.intent,
            gate: {
              status: packet.value.confidence_gate?.status,
              reasons: packet.value.confidence_gate?.reasons ?? [],
              ood: ood.value ? { d: ood.value.distance, thr: ood.value.threshold } : undefined,
            },
            files: (packet.value.impact?.files ?? []).slice(0, 12).map((item) => ({
              path: item.path,
              p: item.probability,
              why: item.sources ?? [],
            })),
          },
          null,
          2,
        );
    await copy(text);
    statusMsg.value = cached ? "Copied LLM context to clipboard." : "Copied compact advisory context to clipboard.";
    statusErr.value = false;
  } catch (error) {
    statusMsg.value = `Copy failed: ${(error as Error).message}`;
    statusErr.value = true;
  }
}

async function checkFederated(): Promise<void> {
  if (!store.workspace || !packet.value) return;
  crossRepoLoading.value = true;
  crossRepoErr.value = "";
  try {
    const res = await api.post<ExploreResult>("/api/explore", {
      query: packet.value.intent || intent.value,
      scope: scope.value.trim() || ".",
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
</script>

<template>
  <section class="panel" role="tabpanel" aria-labelledby="tab-advise">
    <div>
      <h1>Advise &amp; Impact</h1>
      <p class="muted">Forecast affected files, risk, and blast radius; witness paths highlight on the graph.</p>
    </div>

    <form @submit.prevent="runAdvise">
      <label for="advise-intent">Planned change or issue</label>
      <textarea id="advise-intent" v-model="intent" rows="3" placeholder="fix token refresh expiry on login" required />

      <div class="form-row" style="margin-top: 8px">
        <div>
          <label for="advise-scope">Scope</label>
          <input id="advise-scope" v-model="scope" />
        </div>
        <div>
          <label for="advise-top">Top K</label>
          <input id="advise-top" v-model.number="topK" type="number" min="1" max="20" />
        </div>
        <div>
          <label class="check-inline">
            <input v-model="includeSnippets" type="checkbox" />
            Include snippets
          </label>
        </div>
        <div :style="{ opacity: includeSnippets ? 1 : 0.55 }">
          <label for="advise-max-tokens">Budget tokens: {{ maxTokens }}</label>
          <input id="advise-max-tokens" v-model.number="maxTokens" type="range" min="500" max="4000" step="100" :disabled="!includeSnippets" />
        </div>
      </div>

      <div class="toolbar" style="margin-top: 8px">
        <button class="button primary" type="submit" :disabled="running">Run advise</button>
        <button class="button" type="button" :disabled="!packet" @click="copyLlmContext">Copy LLM context</button>
      </div>
    </form>

    <p v-if="statusMsg" class="status" :class="{ error: statusErr }">{{ statusMsg }}</p>

    <template v-if="packet">
      <!-- OOD Geometry card -->
      <div class="card">
        <template v-if="ood && oodBar">
          <div class="row">
            <strong class="grow">OOD geometry</strong>
            <StatusBadge
              :label="ood.calibrated === false ? 'Warmup' : ood.is_ood ? 'OOD · abstain' : 'In-Distribution'"
              :tone="ood.is_ood ? 'warn' : 'ok'"
            />
          </div>
          <div class="row mono" style="margin-top: 6px; font-size: 13px">
            <span>distance {{ ood.distance ?? "—" }}</span>
            <span class="muted">/ threshold {{ ood.threshold ?? "—" }}</span>
            <span class="grow" />
            <span class="muted">EIG {{ ood.eig ?? "—" }} / {{ ood.eig_threshold ?? "—" }} · alpha {{ ood.alpha ?? "—" }}</span>
          </div>
          <div class="ood-bar">
            <div class="ood-fill" :style="{ width: `${oodBar.distPct}%`, background: ood.is_ood ? 'var(--warn)' : 'var(--ok)' }" />
            <div class="ood-marker" :style="{ left: `${oodBar.thrPct}%` }" title="threshold" />
          </div>
          <div v-if="packet.confidence_gate?.reasons?.length" class="muted" style="font-size: 12px">
            abstention reasons: {{ packet.confidence_gate.reasons.join(", ") }}
          </div>
        </template>
        <span v-else class="muted">OOD geometry unavailable (insufficient snapshot history).</span>
      </div>

      <!-- Cross-repo card -->
      <div class="card">
        <div class="row">
          <strong class="grow">Cross-Repo Blast Radius</strong>
          <button class="button small" type="button" :disabled="!store.workspace || crossRepoLoading" @click="checkFederated">
            Check federated workspace
          </button>
        </div>
        <div v-if="crossRepoErr" class="banner" style="margin-top: 6px">{{ crossRepoErr }}</div>
        <template v-else-if="crossRepoItems">
          <div v-if="crossRepoItems.length" class="mono muted" style="margin-top: 6px; font-size: 12px">
            <div v-for="(item, i) in crossRepoItems.slice(0, 12)" :key="i">
              {{ typeof item === "string" ? item : JSON.stringify(item) }}
            </div>
          </div>
          <p v-else class="muted" style="margin: 6px 0 0">No cross-repo import edges reported.</p>
        </template>
        <p v-else class="muted" style="margin: 6px 0 0">
          {{ store.workspace ? `workspace: ${store.workspace}` : "Connect a workspace to inspect federated impact." }}
        </p>
      </div>

      <!-- Summary toolbar + Show on 2D/3D Graph -->
      <div class="toolbar">
        <StatusBadge :label="`confidence: ${packet.envelope?.confidence_tier || '—'}`" :tone="confidenceTone" />
        <StatusBadge :label="`ranker: ${packet.impact?.ranker_mode || '—'}`" tone="muted" />
        <StatusBadge :label="packet.envelope?.freshness ? 'index stale' : 'fresh'" :tone="packet.envelope?.freshness ? 'warn' : 'ok'" />
        <span class="grow" />
        <button type="button" class="button small primary" @click="showOnGraph('2d')">Show on 2D Graph</button>
        <button type="button" class="button small" @click="showOnGraph('3d')">Show on 3D Graph</button>
      </div>

      <div v-if="freshnessSummary" class="banner">
        Index is outdated ({{ freshnessSummary }}). Click Re-index for the latest snapshot.
      </div>

      <div class="metric-grid">
        <MetricCard label="Grounding" :value="packet.grounding?.confidence || '—'" :hint="`${packet.grounding?.candidate_pool_size ?? 0} candidates`" />
        <MetricCard
          label="Estimated changed items"
          :value="packet.blast_radius?.size_point_estimate ?? '—'"
          :hint="`90% range ${(packet.blast_radius?.size_interval ?? []).join('–') || '—'}`"
        />
        <MetricCard label="Movement probability" :value="pct(packet.blast_radius?.movement_probability)" :hint="packet.blast_radius?.status || ''" />
        <MetricCard label="Problem risk" :value="packet.problem_risk?.level || '—'" :hint="pct(packet.problem_risk?.estimated_problem_probability)" />
      </div>

      <div class="metric-grid">
        <div class="card">
          <h3>Blast radius 90% CI</h3>
          <ChartPanel
            kind="range"
            short
            :range="{
              point: packet.blast_radius?.size_point_estimate ?? 0,
              low: packet.blast_radius?.size_interval?.[0] ?? 0,
              high: packet.blast_radius?.size_interval?.[1] ?? 0,
              label: 'Changed items',
            }"
          />
        </div>
        <div class="card">
          <h3>Risk breakdown</h3>
          <ChartPanel
            kind="bar"
            short
            title="Risk"
            :labels="['history', 'churn', 'problem P']"
            :values="[
              packet.problem_risk?.history_risk ?? 0,
              packet.problem_risk?.churn_risk ?? 0,
              packet.problem_risk?.estimated_problem_probability ?? 0,
            ]"
          />
        </div>
      </div>

      <h3>Ranked impacted files</h3>
      <div class="result-stack">
        <button
          v-for="(item, idx) in packet.impact?.files ?? []"
          :key="item.path"
          class="card advise-file-row"
          type="button"
          :title="item.path"
          @click="store.selectNodeByPath(item.path)"
        >
          <strong>{{ idx + 1 }}.</strong>
          <span class="path">{{ middleTruncate(item.path) }}</span>
          <StatusBadge :label="pct(item.probability)" tone="info" />
          <span class="muted advise-sources" :title="(item.sources ?? []).join(', ') || 'history'">
            {{ (item.sources ?? []).join(", ") || "history" }}
          </span>
        </button>
      </div>

      <div v-if="packet.coverage?.dynamic_boundaries?.length" class="card">
        <h3>Dynamic boundary warnings</h3>
        <div v-for="(item, i) in packet.coverage.dynamic_boundaries.slice(0, 6)" :key="i" class="row">
          <span class="mono">{{ item.kind }}</span>
          <span class="path" :title="item.path">{{ middleTruncate(item.path, 44) }}</span>
          <span class="muted">{{ item.detail }}</span>
        </div>
      </div>

      <template v-if="packet.snippets?.length">
        <h3>Snippets</h3>
        <div v-for="(snippet, i) in packet.snippets" :key="i" class="card">
          <CodeViewer
            :text="snippet.text"
            :start-line="snippet.start_line ?? snippet.line ?? 1"
            :title="snippet.path"
            :cell="snippet.cell ?? null"
          />
        </div>
      </template>
    </template>
  </section>
</template>
