import { el, middleTruncate } from "./dom.js";

const charts = new WeakMap();
const palette = ["#6aa9ff", "#45c98a", "#e8b54a", "#ff6b78", "#61d5e8", "#bb9eeb", "#ffc982", "#a5a3ed"];

function ChartCtor() {
  return globalThis.Chart || null;
}

function destroyChart(canvas) {
  const existing = charts.get(canvas);
  if (existing) {
    existing.destroy();
    charts.delete(canvas);
  }
}

export function chartBox(canvas, short = false) {
  return el("div", { class: `chart-wrap${short ? " short" : ""}` }, canvas);
}

export function newCanvas(height = 180) {
  return el("canvas", { height, role: "img", "aria-label": "Chart" });
}

export function barChart(canvas, labels, values, { horizontal = true, title = "" } = {}) {
  const Ctor = ChartCtor();
  destroyChart(canvas);
  if (!Ctor) return;
  const style = getComputedStyle(document.documentElement);
  const muted = style.getPropertyValue("--muted").trim() || "#95a3b5";
  const border = style.getPropertyValue("--border").trim() || "#2b3542";
  const instance = new Ctor(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [{ label: title, data: values, backgroundColor: labels.map((_, i) => palette[i % palette.length]), borderRadius: 4 }],
    },
    options: {
      indexAxis: horizontal ? "y" : "x",
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { display: false, labels: { color: muted } }, title: title ? { display: true, text: title, color: muted } : { display: false } },
      scales: {
        x: { ticks: { color: muted, precision: 0 }, grid: { color: border } },
        y: { ticks: { color: muted }, grid: { color: border } },
      },
    },
  });
  charts.set(canvas, instance);
}

export function doughnutChart(canvas, labels, values, title = "") {
  const Ctor = ChartCtor();
  destroyChart(canvas);
  if (!Ctor) return;
  const style = getComputedStyle(document.documentElement);
  const muted = style.getPropertyValue("--muted").trim() || "#95a3b5";
  const instance = new Ctor(canvas, {
    type: "doughnut",
    data: { labels, datasets: [{ data: values, backgroundColor: labels.map((_, i) => palette[i % palette.length]), borderWidth: 1 }] },
    options: {
      responsive: true, maintainAspectRatio: false, animation: false, cutout: "62%",
      plugins: { legend: { position: "bottom", labels: { color: muted } }, title: title ? { display: true, text: title, color: muted } : { display: false } },
    },
  });
  charts.set(canvas, instance);
}

export function rangeChart(canvas, { point = 0, low = 0, high = 0, label = "Affected files" } = {}) {
  const Ctor = ChartCtor();
  destroyChart(canvas);
  if (!Ctor) return;
  const style = getComputedStyle(document.documentElement);
  const muted = style.getPropertyValue("--muted").trim() || "#95a3b5";
  const border = style.getPropertyValue("--border").trim() || "#2b3542";
  const instance = new Ctor(canvas, {
    type: "bar",
    data: {
      labels: [label],
      datasets: [
        { label: "90% CI", data: [low, Math.max(0, high - low)], backgroundColor: [ "transparent", "rgba(106,169,255,0.35)" ], borderWidth: 0, stacked: true },
        { label: "Estimate", data: [point], backgroundColor: "#6aa9ff", borderRadius: 4, stacked: false },
      ],
    },
    options: {
      indexAxis: "y", responsive: true, maintainAspectRatio: false, animation: false,
      plugins: { legend: { labels: { color: muted } } },
      scales: { x: { stacked: true, ticks: { color: muted, precision: 0 }, grid: { color: border } }, y: { stacked: true, ticks: { color: muted } } },
    },
  });
  charts.set(canvas, instance);
}

export function dataTable(headers, rows) {
  return el("div", { class: "table-scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, ...headers.map((h) => el("th", { text: h })))),
    el("tbody", {}, ...rows.map((row) => el("tr", {}, ...row.map((cell) => el("td", { title: String(cell), text: String(cell) }))))),
  ));
}

export function pathLine(path) {
  return el("span", { class: "path", title: path, text: middleTruncate(path) });
}

export function codeViewer(text) {
  return el("pre", { class: "code", text });
}
