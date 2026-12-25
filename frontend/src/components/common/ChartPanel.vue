<script setup lang="ts">
import { computed } from "vue";
import { Bar, Doughnut, Scatter } from "vue-chartjs";
import type { ChartData, ChartOptions, ActiveElement } from "chart.js";
import { useViewerStore } from "../../stores/viewer";
import type { EmbeddingPoint } from "../../types/api";

const PALETTE = ["#6aa9ff", "#45c98a", "#e8b54a", "#ff6b78", "#61d5e8", "#bb9eeb", "#ffc982", "#a5a3ed"];

const props = defineProps<{
  kind: "bar" | "doughnut" | "range" | "embedding" | "drift";
  title?: string;
  labels?: string[];
  values?: number[];
  horizontal?: boolean;
  short?: boolean;
  range?: { point: number; low: number; high: number; label?: string };
  points?: EmbeddingPoint[];
  activeSha?: string | null;
}>();

const emit = defineEmits<{ selectSha: [sha: string] }>();
const store = useViewerStore();

const colors = computed(() => {
  const isLight = store.theme === "light";
  return {
    muted: isLight ? "#536273" : "#95a3b5",
    border: isLight ? "#c7d2e0" : "#2b3542",
    accent: isLight ? "#1b5fd1" : "#6aa9ff",
    ok: isLight ? "#137a4b" : "#45c98a",
  };
});

const barData = computed<ChartData<"bar">>(() => {
  if (props.kind === "range") {
    const lo = Math.max(0, Number(props.range?.low) || 0);
    const hi = Math.max(lo, Number(props.range?.high) || 0);
    const pt = Math.max(0, Number(props.range?.point) || 0);
    return {
      labels: [props.range?.label ?? "Affected files"],
      datasets: [
        {
          label: `90% CI (${lo}–${hi})`,
          data: [[lo, hi]] as unknown as number[],
          backgroundColor: "rgba(106,169,255,0.28)",
          borderColor: colors.value.accent,
          borderWidth: 1.5,
          borderRadius: 4,
          borderSkipped: false,
          barThickness: 26,
        },
        {
          label: `Estimate (${pt})`,
          data: [pt],
          backgroundColor: colors.value.accent,
          borderRadius: 4,
          barThickness: 12,
        },
      ],
    };
  }
  if (props.kind === "drift") {
    const pts = props.points ?? [];
    return {
      labels: pts.map((p) => String(p.sha || "").slice(0, 7)),
      datasets: [
        {
          label: "‖Δz‖",
          data: pts.map((p) => Number(p.drift || 0)),
          backgroundColor: pts.map((p) => (p.sha === props.activeSha ? colors.value.ok : colors.value.accent)),
          borderRadius: 3,
        },
      ],
    };
  }
  const lbs = props.labels ?? [];
  return {
    labels: lbs,
    datasets: [
      {
        label: props.title ?? "",
        data: props.values ?? [],
        backgroundColor: lbs.map((_, i) => PALETTE[i % PALETTE.length]),
        borderRadius: 4,
      },
    ],
  };
});

const barOptions = computed<ChartOptions<"bar">>(() => {
  const c = colors.value;
  if (props.kind === "range") {
    const hi = Math.max(0, Number(props.range?.high) || 0);
    const pt = Math.max(0, Number(props.range?.point) || 0);
    return {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { labels: { color: c.muted } } },
      scales: {
        x: { beginAtZero: true, suggestedMax: Math.max(hi, pt, 1), ticks: { color: c.muted, precision: 0 }, grid: { color: c.border } },
        y: { ticks: { color: c.muted }, grid: { display: false } },
      },
    };
  }
  if (props.kind === "drift") {
    const pts = props.points ?? [];
    return {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      onClick: (_evt, els: ActiveElement[]) => {
        const hit = els.length ? pts[els[0].index] : null;
        if (hit?.sha) emit("selectSha", hit.sha);
      },
      plugins: {
        legend: { display: false },
        title: { display: true, text: props.title || "Structural Drift ‖Δz‖ per Commit", color: c.muted },
        tooltip: {
          callbacks: {
            title: (items) => {
              const p = pts[items[0]?.dataIndex ?? 0];
              return p ? `${String(p.sha).slice(0, 7)} — ${String(p.subject || "").slice(0, 60)}` : "";
            },
          },
        },
      },
      scales: {
        x: { ticks: { color: c.muted, maxRotation: 45, autoSkip: true }, grid: { display: false } },
        y: { beginAtZero: true, ticks: { color: c.muted }, grid: { color: c.border } },
      },
    };
  }
  return {
    indexAxis: props.horizontal ? "y" : "x",
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    plugins: {
      legend: { display: false },
      title: props.title ? { display: true, text: props.title, color: c.muted } : { display: false },
    },
    scales: {
      x: { ticks: { color: c.muted, precision: 0 }, grid: { color: c.border } },
      y: { ticks: { color: c.muted }, grid: { color: c.border } },
    },
  };
});

const doughnutData = computed<ChartData<"doughnut">>(() => {
  const lbs = props.labels ?? [];
  return {
    labels: lbs,
    datasets: [{ data: props.values ?? [], backgroundColor: lbs.map((_, i) => PALETTE[i % PALETTE.length]), borderWidth: 1 }],
  };
});

const doughnutOptions = computed<ChartOptions<"doughnut">>(() => ({
  responsive: true,
  maintainAspectRatio: false,
  animation: false,
  cutout: "62%",
  plugins: {
    legend: { position: "bottom", labels: { color: colors.value.muted } },
    title: props.title ? { display: true, text: props.title, color: colors.value.muted } : { display: false },
  },
}));

const scatterData = computed<ChartData<"scatter">>(() => {
  const pts = props.points ?? [];
  const c = colors.value;
  return {
    datasets: [
      {
        label: "Commit trajectory",
        data: pts.map((p) => ({ x: p.x, y: p.y })),
        showLine: true,
        borderColor: c.border,
        borderWidth: 1.5,
        pointRadius: pts.map((p) => (p.sha === props.activeSha ? 8 : Math.min(6, Math.max(3.5, 3 + (p.drift ?? 0) * 0.12)))),
        pointHoverRadius: 9,
        pointBackgroundColor: pts.map((p) => (p.sha === props.activeSha ? c.ok : c.accent)),
        pointBorderColor: pts.map((p) => (p.sha === props.activeSha ? c.ok : c.accent)),
      },
    ],
  };
});

const scatterOptions = computed<ChartOptions<"scatter">>(() => {
  const pts = props.points ?? [];
  const c = colors.value;
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    onClick: (_evt, els: ActiveElement[]) => {
      const hit = els.length ? pts[els[0].index] : null;
      if (hit?.sha) emit("selectSha", hit.sha);
    },
    plugins: {
      legend: { display: false },
      title: { display: true, text: props.title || "Embedding Map (2D PCA — click a commit)", color: c.muted },
      tooltip: {
        callbacks: {
          label: (ctx) => {
            const p = pts[ctx.dataIndex];
            return p ? `${String(p.sha).slice(0, 7)} · Δz=${p.drift ?? 0} · ${String(p.subject || "").slice(0, 56)}` : "";
          },
        },
      },
    },
    scales: {
      x: { ticks: { color: c.muted }, grid: { color: c.border } },
      y: { ticks: { color: c.muted }, grid: { color: c.border } },
    },
  };
});
</script>

<template>
  <div class="chart-wrap" :class="{ short }">
    <Doughnut v-if="kind === 'doughnut'" :data="doughnutData" :options="doughnutOptions" />
    <Scatter v-else-if="kind === 'embedding'" :data="scatterData" :options="scatterOptions" />
    <Bar v-else :data="barData" :options="barOptions" />
  </div>
</template>
