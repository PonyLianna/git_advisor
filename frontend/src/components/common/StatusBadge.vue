<script setup lang="ts">
import type { BadgeTone } from "../../types/api";

withDefaults(defineProps<{ label: string; tone?: BadgeTone }>(), {
  tone: "muted",
});
</script>

<template>
  <span class="badge" :class="`badge-${tone}`">{{ label }}</span>
</template>
