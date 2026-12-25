<script setup lang="ts">
import { computed } from "vue";
import { useClipboard } from "@vueuse/core";
import { Check, Copy } from "@lucide/vue";
import { middleTruncate } from "../../utils/format";
import StatusBadge from "./StatusBadge.vue";

const props = withDefaults(
  defineProps<{
    text: string;
    startLine?: number;
    language?: string;
    title?: string;
    cell?: number | null;
  }>(),
  { startLine: 1, language: "", title: "", cell: null },
);

const NUMBERED_RE = /^(\d+)\t(.*)$/;

const parsed = computed(() => {
  const split = String(props.text ?? "").replace(/\n$/, "").split("\n");
  const isNumbered = split.length > 0 && split.every((line) => NUMBERED_RE.test(line));
  if (isNumbered) {
    const nums: string[] = [];
    const lines: string[] = [];
    for (const line of split) {
      const m = NUMBERED_RE.exec(line)!;
      nums.push(m[1]);
      lines.push(m[2]);
    }
    return { nums: nums.join("\n"), code: lines.join("\n"), count: lines.length };
  }
  const base = Number(props.startLine) || 1;
  return {
    nums: split.map((_, i) => String(base + i)).join("\n"),
    code: split.join("\n"),
    count: split.length,
  };
});

const label = computed(() => props.title || props.language || `${parsed.value.count} line(s)`);
const isNotebook = computed(() => label.value.endsWith(".ipynb"));
const { copy, copied } = useClipboard();
</script>

<template>
  <div class="code-viewer">
    <div class="code-viewer-header">
      <span class="path grow" :title="label">{{ middleTruncate(label, 38) }}</span>
      <StatusBadge v-if="isNotebook" :label="`# cell ${cell ?? 1}`" tone="info" />
      <button type="button" class="button small" @click="copy(parsed.code)">
        <Check v-if="copied" :size="13" />
        <Copy v-else :size="13" />
        {{ copied ? "Copied" : "Copy" }}
      </button>
    </div>
    <div class="code-scroll">
      <pre class="code-gutter mono" aria-hidden="true">{{ parsed.nums }}</pre>
      <pre class="code-source mono">{{ parsed.code }}</pre>
    </div>
  </div>
</template>
