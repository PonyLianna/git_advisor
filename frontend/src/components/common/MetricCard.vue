<script setup lang="ts">
defineProps<{
  label: string;
  value: string | number;
  hint?: string;
  clickable?: boolean;
  title?: string;
}>();

defineEmits<{ click: [] }>();
</script>

<template>
  <component
    :is="clickable ? 'button' : 'div'"
    :type="clickable ? 'button' : undefined"
    class="metric"
    :class="{ clickable }"
    :title="title"
    @click="clickable && $emit('click')"
  >
    <span class="muted">{{ label }}</span>
    <strong>{{ value }}</strong>
    <span v-if="hint" class="muted">{{ hint }}</span>
  </component>
</template>
