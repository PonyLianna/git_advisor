<script setup lang="ts">
import { computed, ref } from "vue";
import { useClipboard } from "@vueuse/core";
import { api } from "../../api/client";
import { useAsyncAction } from "../../composables/useAsyncAction";
import type { CensusReport } from "../../types/api";
import StatusBadge from "../common/StatusBadge.vue";
import MetricCard from "../common/MetricCard.vue";
import ChartPanel from "../common/ChartPanel.vue";

const { copy, copied } = useClipboard();
const censusAction = useAsyncAction();
const report = ref<CensusReport | null>(null);

const mcpClient = ref<"antigravity" | "codex" | "cursor" | "hermes">("antigravity");
const mcpPreset = ref<"minimal" | "review" | "refactor" | "full">("review");

const languages = computed(() => Object.entries(report.value?.languages ?? {}).slice(0, 12));
const excludesJson = computed(() =>
  report.value
    ? JSON.stringify(
        { exclude: [...(report.value.recommended_excludes ?? []), ...(report.value.optional_generated_excludes ?? [])] },
        null,
        2,
      )
    : "",
);

const mcpOutput = computed(() => {
  const presetFlag = mcpPreset.value === "full" ? [] : ["--preset", mcpPreset.value];
  const base = ["-m", "git_advisor", "mcp-serve", ...presetFlag];
  const command = `git-advisor install --target ${mcpClient.value} --preset ${mcpPreset.value}`;
  const snippet =
    mcpClient.value === "codex"
      ? `[mcp_servers.git_advisor]\ncommand = "python"\nargs = ${JSON.stringify(base)}`
      : mcpClient.value === "hermes"
        ? `mcp_servers:\n  git_advisor:\n    command: "python"\n    args:\n${base.map((a) => `      - "${a}"`).join("\n")}`
        : JSON.stringify({ mcpServers: { git_advisor: { command: "python", args: base } } }, null, 2);
  return `CLI:\n${command}\n\nConfig:\n${snippet}`;
});

async function runCensus(): Promise<void> {
  const res = await censusAction.run(
    "Scanning repository corpus…",
    () => api.get<CensusReport>("/api/census"),
    (data) => `Census ready: ${data.files ?? 0} files.`,
  );
  if (res) report.value = res;
}
</script>

<template>
  <section class="panel" role="tabpanel" aria-labelledby="tab-corpus">
    <div>
      <h1>Corpus &amp; Setup</h1>
      <p class="muted">Census roles, language hints, excludes, and MCP client setup.</p>
    </div>

    <div class="toolbar">
      <button class="button primary" type="button" :disabled="censusAction.loading.value" @click="runCensus">Load census</button>
    </div>

    <p v-if="censusAction.status.value" class="status" :class="{ error: censusAction.isError.value }">
      {{ censusAction.status.value }}
    </p>

    <template v-if="report">
      <div class="metric-grid">
        <MetricCard v-for="key in ['code', 'test', 'fixture', 'generated']" :key="key" :label="`${key} files`" :value="report.roles?.[key] ?? 0" />
        <MetricCard label="Total tracked files" :value="report.files ?? 0" />
      </div>

      <ChartPanel
        v-if="languages.length"
        kind="bar"
        horizontal
        title="Files by language"
        :labels="languages.map(([name]) => name)"
        :values="languages.map(([, count]) => count)"
      />

      <div class="card">
        <h3>Recommended excludes</h3>
        <pre class="code">{{ excludesJson }}</pre>
        <div class="row" style="margin-top: 8px">
          <StatusBadge :label="`config: ${report.config_exists ? 'present' : 'absent'}`" tone="muted" />
          <StatusBadge v-for="(tool, lang) in report.scip_hints ?? {}" :key="lang" :label="`${lang}: ${tool}`" tone="info" />
        </div>
      </div>
    </template>

    <hr />

    <h2>MCP setup</h2>
    <div class="form-row">
      <div>
        <label for="mcp-client">Client</label>
        <select id="mcp-client" v-model="mcpClient">
          <option value="antigravity">Antigravity</option>
          <option value="codex">Codex</option>
          <option value="cursor">Cursor</option>
          <option value="hermes">Hermes</option>
        </select>
      </div>
      <div>
        <label for="mcp-preset">Preset</label>
        <select id="mcp-preset" v-model="mcpPreset">
          <option value="minimal">minimal</option>
          <option value="review">review</option>
          <option value="refactor">refactor</option>
          <option value="full">full</option>
        </select>
      </div>
    </div>

    <div class="toolbar">
      <button class="button" type="button" @click="copy(mcpOutput)">{{ copied ? "Copied" : "Copy setup" }}</button>
    </div>
    <pre class="code">{{ mcpOutput }}</pre>
  </section>
</template>
