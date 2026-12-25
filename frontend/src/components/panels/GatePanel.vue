<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { useClipboard } from "@vueuse/core";
import { api } from "../../api/client";
import { useViewerStore } from "../../stores/viewer";
import type { GateResult, GraphDimension, SelectTestsResult } from "../../types/api";
import { middleTruncate } from "../../utils/format";
import StatusBadge from "../common/StatusBadge.vue";
import VerdictBanner from "../common/VerdictBanner.vue";

const store = useViewerStore();
const { copy, copied } = useClipboard();

const gateMode = ref<"staged" | "worktree" | "custom">("staged");
const gateFiles = ref("");
const gateThreshold = ref(10);
const gateRisk = ref("");
const gateStrictApi = ref(false);
const gateRunning = ref(false);
const gateStatus = ref("");
const gateErr = ref(false);
const gateResult = ref<GateResult | null>(null);

const testsFiles = ref("");
const testsSymbols = ref("");
const testsCandidate = ref("");
const testsLimit = ref(5);
const testsRunning = ref(false);
const testsStatus = ref("");
const testsErr = ref(false);
const testsResult = ref<SelectTestsResult | null>(null);
const lastTouchedFiles = ref<string[]>([]);

const gateBlastFiles = computed(() => [
  ...(gateResult.value?.risk_axes?.upstream?.files ?? []),
  ...(gateResult.value?.risk_axes?.downstream?.files ?? []),
]);

const gateCycleFiles = computed(() =>
  (gateResult.value?.new_cycles ?? []).flatMap((c) => c.files ?? []),
);

const recommendedCmd = computed(() => {
  const cmd = testsResult.value?.recommended_command;
  if (!cmd) return "";
  return Array.isArray(cmd) ? cmd.join(" ") : String(cmd);
});

async function runGate(): Promise<void> {
  const files = gateFiles.value.split(/[,\n]/).map((s) => s.trim()).filter(Boolean);
  if (gateMode.value === "custom" && !files.length) {
    gateStatus.value = "Enter changed files for custom mode.";
    gateErr.value = true;
    return;
  }
  gateRunning.value = true;
  gateErr.value = false;
  gateStatus.value = "Running pre-commit gate…";
  try {
    const body: Record<string, unknown> = {
      staged: gateMode.value === "staged",
      files: gateMode.value === "custom" ? files : [],
      threshold: Math.max(0, Number(gateThreshold.value) || 10),
      strict_api: gateStrictApi.value,
    };
    if (gateRisk.value) body.risk = gateRisk.value;
    const res = await api.post<GateResult>("/api/gate", body);
    gateResult.value = res;
    gateStatus.value = `Verdict: ${String(res.verdict || "").toUpperCase()}`;
  } catch (error) {
    gateStatus.value = (error as Error).message;
    gateErr.value = true;
  } finally {
    gateRunning.value = false;
  }
}

function showGateOnGraph(dim: GraphDimension): void {
  if (!gateResult.value) return;
  const changed = gateResult.value.changed_files ?? [];
  store.showMethodOverlay({
    method: `Gate: ${gateResult.value.verdict || "—"}`,
    label: `${changed.length} changed · ${gateBlastFiles.value.length} blast`,
    primaryPaths: changed,
    secondaryPaths: gateBlastFiles.value,
    cyclePaths: gateCycleFiles.value,
    dimension: dim,
  });
}

async function runTests(): Promise<void> {
  const files = testsFiles.value.split(/[,\n]/).map((s) => s.trim()).filter(Boolean);
  const symbols = testsSymbols.value.split(/[,\n]/).map((s) => s.trim()).filter(Boolean);
  const candidate = testsCandidate.value.trim();
  if (!files.length && !symbols.length && !candidate) {
    testsStatus.value = "Enter touched files, symbols, or a candidate ID.";
    testsErr.value = true;
    return;
  }
  testsRunning.value = true;
  testsErr.value = false;
  testsStatus.value = "Selecting minimal regression tests…";
  try {
    const res = await api.post<SelectTestsResult>("/api/select-tests", {
      touched_files: files,
      touched_symbols: symbols,
      candidate_id: candidate || null,
      limit: Math.max(1, Math.min(50, Number(testsLimit.value) || 5)),
    });
    testsResult.value = res;
    lastTouchedFiles.value = files;
    testsStatus.value = `Selected ${res.selected_count ?? 0} test file(s).`;
  } catch (error) {
    testsStatus.value = (error as Error).message;
    testsErr.value = true;
  } finally {
    testsRunning.value = false;
  }
}

function showTestsOnGraph(dim: GraphDimension): void {
  const testPaths = (testsResult.value?.selected_tests ?? []).map((t) => t.path).filter(Boolean);
  if (!testPaths.length) return;
  store.showMethodOverlay({
    method: "Select Tests",
    label: `${testPaths.length} regression test(s)`,
    primaryPaths: lastTouchedFiles.value,
    secondaryPaths: testPaths,
    dimension: dim,
  });
}

watch(
  () => store.gatePrefill.autoRun,
  (nonce) => {
    if (!nonce) return;
    if (store.gatePrefill.files) {
      gateMode.value = "custom";
      gateFiles.value = store.gatePrefill.files;
    } else {
      gateMode.value = "worktree";
    }
    void runGate();
  },
);

watch(
  () => [store.testsPrefill.files, store.testsPrefill.candidateId],
  ([files, cand]) => {
    if (files) testsFiles.value = files;
    if (cand) testsCandidate.value = cand;
  },
);
</script>

<template>
  <section class="panel" role="tabpanel" aria-labelledby="tab-gate">
    <div>
      <h1>Pre-Commit Gate &amp; Tests</h1>
      <p class="muted">Fast deterministic gate (PASS | WARN | BLOCK) and minimal targeted test selection.</p>
    </div>

    <div class="form-row">
      <div>
        <label for="gate-mode">Gate mode</label>
        <select id="gate-mode" v-model="gateMode">
          <option value="staged">Staged changes</option>
          <option value="worktree">Working tree</option>
          <option value="custom">Custom files</option>
        </select>
      </div>
      <div>
        <label for="gate-files">Changed files (custom)</label>
        <input id="gate-files" v-model="gateFiles" placeholder="path/a.py, path/b.py" />
      </div>
      <div>
        <label for="gate-threshold">Blast-radius threshold</label>
        <input id="gate-threshold" v-model.number="gateThreshold" type="number" min="0" />
      </div>
      <div>
        <label for="gate-risk">Risk override</label>
        <select id="gate-risk" v-model="gateRisk">
          <option value="">auto</option>
          <option value="low">low</option>
          <option value="medium">medium</option>
          <option value="high">high</option>
        </select>
      </div>
    </div>

    <div class="toolbar">
      <label class="check-inline">
        <input v-model="gateStrictApi" type="checkbox" />
        Strict API
      </label>
      <button class="button primary" type="button" :disabled="gateRunning" @click="runGate">Run gate</button>
    </div>

    <p v-if="gateStatus" class="status" :class="{ error: gateErr }">{{ gateStatus }}</p>

    <template v-if="gateResult">
      <VerdictBanner
        :verdict="gateResult.verdict"
        :detail="`${gateResult.elapsed_ms != null ? `${Math.round(gateResult.elapsed_ms)} ms · ` : ''}${(gateResult.reasons ?? []).length} reason(s)${gateResult.base_sha ? ` · base ${gateResult.base_sha.slice(0, 7)}` : ''}`"
      />

      <div
        v-if="(gateResult.changed_files?.length ?? 0) + gateBlastFiles.length + gateCycleFiles.length > 0"
        class="toolbar"
      >
        <button type="button" class="button small primary" @click="showGateOnGraph('2d')">Show Gate on 2D Graph</button>
        <button type="button" class="button small" @click="showGateOnGraph('3d')">Show Gate on 3D Graph</button>
      </div>

      <div v-for="(reason, i) in gateResult.reasons ?? []" :key="i" class="card">
        <div class="row">
          <StatusBadge
            :label="reason.severity || 'warn'"
            :tone="String(reason.severity || '').toLowerCase() === 'block' ? 'danger' : 'warn'"
          />
          <strong>{{ reason.code || "reason" }}</strong>
        </div>
        <p class="muted" style="margin: 6px 0 0">{{ reason.message }}</p>
      </div>

      <p v-if="gateResult.changed_files?.length" class="muted" style="font-size: 13px">
        Changed files: {{ gateResult.changed_files.join(", ") }}
      </p>

      <div v-if="gateResult.risk_axes" class="card">
        <h3>Structural risk axes</h3>
        <p class="mono" style="font-size: 13px">
          overall_risk={{ gateResult.risk_axes.overall_risk ?? "—" }} · upstream {{ gateResult.risk_axes.upstream?.file_count ?? 0 }} files · downstream {{ gateResult.risk_axes.downstream?.file_count ?? 0 }} files
        </p>
        <p :class="gateResult.risk_axes.incomplete_walk ? 'banner' : 'muted'" style="margin: 4px 0 0">
          {{ gateResult.risk_axes.incomplete_walk ? "incomplete_walk: yes (risk is a lower bound)" : "incomplete_walk: no (full walk)" }}
        </p>
      </div>

      <details v-if="gateResult.breaking_api?.issues?.length" class="card">
        <summary>Breaking API changes ({{ gateResult.breaking_api.issues.length }})</summary>
        <div v-for="(issue, i) in gateResult.breaking_api.issues" :key="i" class="muted" style="margin-top: 4px">
          {{ issue.kind || "change" }} · {{ issue.symbol || "" }} ({{ issue.path || "" }}){{ issue.detail ? ` — ${issue.detail}` : "" }}
        </div>
      </details>
    </template>

    <hr />

    <h2>Smart Test Selector</h2>
    <div class="form-row">
      <div>
        <label for="tests-files">Touched files</label>
        <input id="tests-files" v-model="testsFiles" placeholder="src/auth/session.py" />
      </div>
      <div>
        <label for="tests-symbols">Touched symbols</label>
        <input id="tests-symbols" v-model="testsSymbols" placeholder="optional, comma-separated" />
      </div>
      <div>
        <label for="tests-candidate">Or candidate ID</label>
        <input id="tests-candidate" v-model="testsCandidate" placeholder="dead-1" />
      </div>
      <div>
        <label for="tests-limit">Limit</label>
        <input id="tests-limit" v-model.number="testsLimit" type="number" min="1" max="50" />
      </div>
    </div>

    <div class="toolbar">
      <button class="button primary" type="button" :disabled="testsRunning" @click="runTests">Select tests</button>
    </div>

    <p v-if="testsStatus" class="status" :class="{ error: testsErr }">{{ testsStatus }}</p>

    <template v-if="testsResult">
      <div class="card">
        <h3>
          Selected {{ testsResult.selected_count ?? 0 }} / {{ testsResult.total_test_files ?? "—" }} tests · −{{ testsResult.suite_reduction_pct ?? 0 }}%
        </h3>
        <pre v-if="recommendedCmd" class="code">{{ recommendedCmd }}</pre>
        <div class="toolbar" style="margin-top: 8px">
          <button v-if="recommendedCmd" type="button" class="button small" @click="copy(recommendedCmd)">
            {{ copied ? "Copied" : "Copy test command" }}
          </button>
          <template v-if="testsResult.selected_tests?.length">
            <button type="button" class="button small primary" @click="showTestsOnGraph('2d')">Show Tests on 2D Graph</button>
            <button type="button" class="button small" @click="showTestsOnGraph('3d')">Show Tests on 3D Graph</button>
          </template>
        </div>
      </div>

      <div class="result-stack">
        <div v-for="item in testsResult.selected_tests ?? []" :key="item.path" class="card">
          <span class="path" :title="item.path">{{ middleTruncate(item.path) }}</span>
          <div class="muted" style="font-size: 12px; margin-top: 4px">
            {{ [...(item.reasons ?? []), `score ${Number(item.score ?? 0).toFixed(2)}`].join(" · ") }}
          </div>
        </div>
      </div>
    </template>
  </section>
</template>
