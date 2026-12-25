<script setup lang="ts">
import { computed } from "vue";

const props = defineProps<{ verdict?: string; detail?: string }>();
const toneClass = computed(() => {
  const v = String(props.verdict ?? "pass").toLowerCase();
  if (v.includes("block") || v.includes("reject")) return "block";
  if (v.includes("warn")) return "warn";
  return "pass";
});
</script>

<template>
  <div class="verdict" :class="toneClass">
    <strong>{{ (verdict || "—").toUpperCase() }}</strong>
    <p v-if="detail" class="muted" style="margin: 4px 0 0">{{ detail }}</p>
  </div>
</template>
