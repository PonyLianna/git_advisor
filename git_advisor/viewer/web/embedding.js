"use strict";

const embeddingDialog = $("embedding-dialog");
const embeddingCanvas = $("embedding-canvas");
const embeddingContext = embeddingCanvas.getContext("2d");
const embeddingTimeline = $("embedding-timeline");
const embeddingTimelineContext = embeddingTimeline.getContext("2d");
const coordinateFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 });
const axisFormat = new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 2 });
const commitTimeFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short", timeZone: "UTC" });
const embeddingHome = { yaw: -.55, pitch: .38 };
const embeddingCamera = { ...embeddingHome };
const embeddingColors = { grid: "#2a3a50", label: "#adbed5", observed: "#8fb4e5", step: "#63d7b0",
  forecast: "#ffc178", actual: "#c9aaff" };
let embeddingData = null;
let embeddingRequest = 0;
let embeddingLocations = [];
let embeddingForecasts = [];
let embeddingTimeLocations = [];
let embeddingPlayback = null;
let embeddingDrag = null;
let embeddingDragged = false;

function showEmbedding(prediction, scope = ".") {
  $("embedding-title").textContent = prediction ? "Predict changes" : "Commit embedding timeline";
  $("forecast-panel").hidden = !prediction;
  embeddingDialog.classList.toggle("prediction-mode", prediction);
  $("embedding-scope").value = scope;
  $("embedding-scope").readOnly = false;
  $("embedding-focus").checked = prediction;
  if (prediction) {
    $("embedding-view").value = "3d";
    $("embedding-camera").hidden = false;
    embeddingCanvas.classList.add("rotatable");
  }
  if (!embeddingDialog.open) embeddingDialog.showModal();
}

function openEmbedding() {
  showEmbedding(false);
  loadEmbedding(state.graph?.revision);
}

function clearEmbedding(message) {
  const select = $("embedding-revision");
  const scrubber = $("embedding-scrub");
  stopEmbeddingPlayback();
  embeddingData = null;
  select.replaceChildren();
  select.disabled = true;
  scrubber.disabled = true;
  $("embedding-play").disabled = true;
  $("embedding-progress").textContent = "";
  $("embedding-open-commit").disabled = true;
  $("embedding-summary").textContent = "Principal component analysis";
  $("embedding-detail").textContent = message;
  $("embedding-status").textContent = "";
  $("embedding-actual-key").hidden = true;
  drawEmbedding();
}

function applyEmbedding(data, revision) {
  embeddingData = data;
  const select = $("embedding-revision");
  const scrubber = $("embedding-scrub");
  select.replaceChildren(...data.points.map((point) => new Option(`${point.sha.slice(0, 7)} · ${point.subject}`, point.sha)));
  const position = data.points.findIndex((point) => point.sha === revision);
  select.disabled = false;
  scrubber.max = data.points.length - 1;
  scrubber.disabled = data.points.length < 2;
  $("embedding-play").disabled = scrubber.disabled;
  $("embedding-open-commit").disabled = false;
  $("embedding-status").textContent = data.forecast_status;
  selectEmbeddingPosition(position < 0 ? data.points.length - 1 : position);
}

async function loadEmbedding(revision) {
  const request = ++embeddingRequest;
  const scope = $("embedding-scope").value.trim() || ".";
  clearEmbedding("Loading repository embeddings…");
  try {
    const data = await api(`/api/embedding-space?scope=${encodeURIComponent(scope)}`);
    if (request !== embeddingRequest) return;
    if (embeddingDialog.classList.contains("prediction-mode")) {
      data.forecasts = [];
      data.forecast_status = "";
    }
    applyEmbedding(data, revision);
  } catch (error) {
    if (request === embeddingRequest) $("embedding-detail").textContent = error.message;
  }
}

function arrows(data, selected, position, coordinate) {
  if (data.prediction) {
    const project = (xyz) => coordinate === "xyz" ? xyz : xyz.slice(0, 2);
    const origin = project(data.prediction.base_xyz);
    const expected = forecastCandidates().filter((candidate) => candidate.status === "available").map((candidate) => ({
      origin, point: project(candidate.xyz), label: candidate.candidate,
    }));
    if ($("forecast-compare").checked && data.prediction.next_observed) {
      expected.push({ origin, point: project(data.prediction.next_observed.xyz),
        label: "Recorded next commit", actual: true });
    }
    return expected;
  }
  const replay = data.forecasts.find((forecast) => forecast.sha === selected.sha);
  return replay && position > 0 ? [{ origin: data.points[position - 1][coordinate], point: replay[coordinate],
    label: "Held-out forecast", rmse: replay.rmse }] : [];
}

function plotLine(ctx, from, to, color, width = 1, dashed = false) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  if (dashed) ctx.setLineDash([6, 5]);
  ctx.beginPath();
  ctx.moveTo(...from);
  ctx.lineTo(...to);
  ctx.stroke();
  ctx.restore();
}

function plotDot(ctx, point, radius, color, fill = true) {
  ctx.beginPath();
  ctx.arc(...point, radius, 0, Math.PI * 2);
  if (fill) { ctx.fillStyle = color; ctx.fill(); }
  else { ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.stroke(); }
}

function plotArrow(ctx, from, to, color, dashed = false) {
  const distance = Math.hypot(to[0] - from[0], to[1] - from[1]);
  if (distance < 2) {
    plotDot(ctx, to, 8, color, false);
    return;
  }
  plotLine(ctx, from, to, color, 2.2, dashed);
  const angle = Math.atan2(to[1] - from[1], to[0] - from[0]);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(...to);
  for (const side of [-1, 1]) {
    const edge = angle + side * .55;
    ctx.lineTo(to[0] - 9 * Math.cos(edge), to[1] - 9 * Math.sin(edge));
  }
  ctx.fill();
}

function mapBounds(values, rect) {
  const min = [Infinity, Infinity], max = [-Infinity, -Infinity];
  for (const value of values) {
    for (let axis = 0; axis < 2; axis += 1) {
      min[axis] = Math.min(min[axis], value[axis]);
      max[axis] = Math.max(max[axis], value[axis]);
    }
  }
  const middle = min.map((value, axis) => (value + max[axis]) / 2);
  const span = max.map((value, axis) => value - min[axis]);
  const scale = Math.min(rect.width / Math.max(span[0] * 1.18, .001),
    rect.height / Math.max(span[1] * 1.18, .001), 175);
  const project = (xy) => [rect.x + rect.width / 2 + (xy[0] - middle[0]) * scale,
    rect.y + rect.height / 2 - (xy[1] - middle[1]) * scale];
  return { middle, scale, project };
}

function clearEmbeddingCanvas(canvas, context) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const density = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * density)) canvas.width = Math.round(width * density);
  if (canvas.height !== Math.round(height * density)) canvas.height = Math.round(height * density);
  context.setTransform(density, 0, 0, density, 0, 0);
  context.clearRect(0, 0, width, height);
  return { width, height };
}

function drawEmbeddingGrid(ctx, { middle, scale }, rect, height) {
  const color = embeddingColors;
  ctx.font = '11px "Segoe UI", sans-serif';
  ctx.fillStyle = color.label;
  ctx.textBaseline = "middle";
  for (let tick = 0; tick <= 4; tick += 1) {
    const x = rect.x + rect.width * tick / 4;
    const y = rect.y + rect.height * tick / 4;
    plotLine(ctx, [x, rect.y], [x, rect.y + rect.height], color.grid);
    plotLine(ctx, [rect.x, y], [rect.x + rect.width, y], color.grid);
    ctx.textAlign = "center";
    ctx.fillText(axisFormat.format(middle[0] + (x - rect.x - rect.width / 2) / scale), x, rect.y + rect.height + 15);
    ctx.textAlign = "right";
    ctx.fillText(axisFormat.format(middle[1] - (y - rect.y - rect.height / 2) / scale), rect.x - 8, y);
  }
  ctx.textAlign = "center";
  ctx.fillText("PC1", rect.x + rect.width / 2, height - 12);
  ctx.save();
  ctx.translate(13, rect.y + rect.height / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("PC2", 0, 0);
  ctx.restore();
}

function spatialProjector(values, rect, ctx) {
  const center = [0, 1, 2].map((axis) => values.reduce((sum, point) => sum + point[axis], 0) / values.length);
  const radius = values.reduce((max, point) => Math.max(max, Math.hypot(...point.map((value, axis) => value - center[axis]))), .001);
  const scale = Math.min(rect.width, rect.height) * .42 / radius;
  const { yaw, pitch } = embeddingCamera;
  const sinYaw = Math.sin(yaw), cosYaw = Math.cos(yaw), sinPitch = Math.sin(pitch), cosPitch = Math.cos(pitch);
  const rotate = ([x, y, z]) => [x * cosYaw + z * sinYaw, -y * cosPitch + (z * cosYaw - x * sinYaw) * sinPitch];
  const origin = [53, rect.y + rect.height - 26];
  ctx.font = '11px "Segoe UI", sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const [axis, direction] of [["PC1", [1, 0, 0]], ["PC2", [0, 1, 0]], ["PC3", [0, 0, 1]]]) {
    const [x, y] = rotate(direction);
    plotLine(ctx, origin, [origin[0] + 31 * x, origin[1] + 31 * y], "#6986a5", 1.25);
    ctx.fillStyle = embeddingColors.label;
    ctx.fillText(axis, origin[0] + 43 * x, origin[1] + 43 * y);
  }
  return (point) => {
    const [x, y] = rotate(point.map((value, axis) => value - center[axis]));
    return [rect.x + rect.width / 2 + x * scale, rect.y + rect.height / 2 + y * scale];
  };
}

function timeColor(timestamp, start, end) {
  const fraction = end > start ? (timestamp - start) / (end - start) : 0;
  return `rgb(${[143, 180, 229].map((channel, index) => Math.round(channel + ([96, 216, 188][index] - channel) * fraction)).join(",")})`;
}

function drawEmbedding() {
  if (!embeddingDialog.open) return;
  const { width, height } = clearEmbeddingCanvas(embeddingCanvas, embeddingContext);
  embeddingLocations = [];
  embeddingForecasts = [];
  if (!embeddingData || width < 1 || height < 1) { drawEmbeddingTimeline(); return; }
  const ctx = embeddingContext;
  const { points, trajectory } = embeddingData;
  const position = Number($("embedding-scrub").value);
  const selected = points[position];
  const previous = points[position - 1];
  const spatial = $("embedding-view").value === "3d";
  const coordinate = spatial ? "xyz" : "xy";
  const expected = arrows(embeddingData, selected, position, coordinate);
  const focused = $("embedding-focus").checked;
  const start = focused ? Math.max(0, position - 2) : 0;
  const shown = focused ? points.slice(start, position + 2) : points;
  const lens = shown.map((point) => point[coordinate]).concat(expected.flatMap((forecast) => [forecast.origin, forecast.point]));
  const rect = spatial ? { x: 12, y: 12, width: Math.max(1, width - 24), height: Math.max(1, height - 24) }
    : { x: 70, y: 20, width: Math.max(1, width - 96), height: Math.max(1, height - 72) };
  let project;
  if (spatial) project = spatialProjector(lens, rect, ctx);
  else {
    const bounds = mapBounds(lens, rect);
    drawEmbeddingGrid(ctx, bounds, rect, height);
    project = bounds.project;
  }
  const color = embeddingColors;
  ctx.save();
  ctx.beginPath();
  ctx.rect(rect.x, rect.y, rect.width, rect.height);
  ctx.clip();
  const times = points.map((point) => point.timestamp);
  const [earliest, latest] = times.reduce(([min, max], stamp) => [Math.min(min, stamp), Math.max(max, stamp)], [Infinity, -Infinity]);
  embeddingLocations = shown.map((point, offset) => ({ index: start + offset, xy: project(point[coordinate]) }));
  for (let offset = 0; offset < embeddingLocations.length; offset += 1) {
    const current = embeddingLocations[offset].xy;
    const pointColor = timeColor(shown[offset].timestamp, earliest, latest);
    ctx.globalAlpha = spatial && start + offset > position ? .27 : 1;
    if (offset) plotLine(ctx, embeddingLocations[offset - 1].xy, current, pointColor, .9);
    plotDot(ctx, current, 2.75, pointColor);
  }
  ctx.globalAlpha = 1;
  if (previous) plotArrow(ctx, project(previous[coordinate]), project(selected[coordinate]), color.step);
  embeddingForecasts = expected.map((forecast) => ({ label: forecast.label, xy: project(forecast.point) }));
  for (const forecast of expected) {
    const endpoint = project(forecast.point);
    plotArrow(ctx, project(forecast.origin), endpoint, forecast.actual ? color.actual : color.forecast, !forecast.actual);
    if (forecast.actual) plotDot(ctx, endpoint, 5, color.actual, false);
  }
  $("embedding-actual-key").hidden = !expected.some((forecast) => forecast.actual);
  const active = project(selected[coordinate]);
  plotDot(ctx, active, 5, color.step);
  plotDot(ctx, active, 7.5, "#dfebfd", false);
  ctx.restore();
  const components = spatial ? trajectory.explained_variance : embeddingData.explained_variance;
  const variance = components.reduce((total, value) => total + value, 0);
  $("embedding-summary").textContent = `${points.length} commits · ${(100 * variance).toFixed(2)}% of history variance in PC1–PC${components.length}`;
  const metric = (value) => coordinateFormat.format(value);
  const dimensions = trajectory.encoder_dimensions;
  const detail = [`${selected.sha.slice(0, 7)} · ${selected.subject} · ${commitTimeFormat.format(selected.timestamp * 1000)} UTC`,
    selected.delta_norm === null ? "First indexed commit · No previous state in this timeline"
      : `From ${selected.parent.slice(0, 7)} · ${dimensions}-D step ${metric(selected.delta_norm)} · 3D step ${metric(selected.projected_delta_norm)} · Rolling variance ${metric(selected.rolling_variance)}`];
  if (expected[0]?.rmse !== undefined) detail.push(`${dimensions}-D forecast RMSE ${metric(expected[0].rmse)}`);
  $("embedding-detail").textContent = detail.join("\n");
  drawEmbeddingTimeline(position);
}

function drawEmbeddingTimeline(position) {
  const ctx = embeddingTimelineContext;
  const { width, height } = clearEmbeddingCanvas(embeddingTimeline, ctx);
  embeddingTimeLocations = [];
  if (!embeddingData || width < 1 || height < 1) return;
  const { points, trajectory } = embeddingData;
  const left = 12, right = width - 14;
  const order = points.map((point, index) => ({ point, index }))
    .sort((a, b) => a.point.timestamp - b.point.timestamp || a.index - b.index);
  const start = order[0].point.timestamp, end = order.at(-1).point.timestamp;
  const mapTime = (stamp) => end === start ? (left + right) / 2 : left + (right - left) * (stamp - start) / (end - start);
  embeddingTimeLocations = points.map((point) => mapTime(point.timestamp));
  const active = embeddingTimeLocations[position];
  const lanes = [
    { name: "Commit step · L2", key: "delta_norm", color: embeddingColors.observed },
    { name: `Rolling variance · up to ${trajectory.variance_window} commits`, key: "rolling_variance", color: "#c2a9f3" },
  ];
  ctx.font = '11px "Segoe UI", sans-serif';
  ctx.textBaseline = "middle";
  for (const [index, lane] of lanes.entries()) {
    const top = 29 + index * 59, bottom = top + 29;
    const peak = points.reduce((max, point) => Math.max(max, point[lane.key] ?? 0), 0);
    const plotY = (value) => peak ? bottom - value * (bottom - top) / peak : bottom;
    ctx.fillStyle = embeddingColors.label;
    ctx.textAlign = "left";
    ctx.fillText(lane.name, left, top - 15);
    ctx.textAlign = "right";
    ctx.fillText(`Peak ${axisFormat.format(peak)}`, right, top - 15);
    plotLine(ctx, [left, top], [right, top], embeddingColors.grid);
    plotLine(ctx, [left, bottom], [right, bottom], embeddingColors.grid);
    plotLine(ctx, [active, top - 5], [active, bottom + 4], "#8ba1bb", 1, true);
    let prior = null;
    for (const { point, index } of order) {
      const value = point[lane.key];
      if (value === null) continue;
      const current = [embeddingTimeLocations[index], plotY(value)];
      if (prior) plotLine(ctx, prior, current, lane.color, 1.3);
      else plotDot(ctx, current, 1.8, lane.color);
      prior = current;
    }
    if (points[position][lane.key] !== null) plotDot(ctx, [active, plotY(points[position][lane.key])], 3.5, "#f1f7ff");
  }
  const compactDates = new Intl.DateTimeFormat(undefined, end - start < 86400
    ? { hour: "2-digit", minute: "2-digit", timeZone: "UTC" }
    : { month: "short", day: "numeric", timeZone: "UTC" });
  ctx.fillStyle = embeddingColors.label;
  const ticks = end === start ? 1 : width < 440 ? 3 : 5;
  for (let tick = 0; tick < ticks; tick += 1) {
    const stamp = ticks === 1 ? start : start + (end - start) * tick / (ticks - 1);
    const x = mapTime(stamp);
    ctx.textAlign = ticks === 1 ? "center" : tick === 0 ? "left" : tick === ticks - 1 ? "right" : "center";
    const label = compactDates.format(stamp * 1000) + (tick === ticks - 1 ? " UTC" : "");
    ctx.fillText(label, x, height - 15);
  }
}

function selectEmbeddingPosition(position) {
  const points = embeddingData?.points;
  const point = points?.[position];
  if (!point) return;
  const slider = $("embedding-scrub");
  slider.value = position;
  slider.setAttribute("aria-valuetext", `${position + 1} of ${points.length}, ${point.sha.slice(0, 7)}, ${point.subject}`);
  $("embedding-progress").textContent = `${position + 1} / ${points.length}`;
  $("embedding-revision").value = point.sha;
  drawEmbedding();
}

function stopEmbeddingPlayback() {
  clearInterval(embeddingPlayback);
  embeddingPlayback = null;
  $("embedding-play").textContent = "Play";
  $("embedding-detail").setAttribute("aria-live", "polite");
}

function toggleEmbeddingPlayback() {
  if (embeddingPlayback !== null) { stopEmbeddingPlayback(); return; }
  if (!embeddingData || embeddingData.points.length < 2) return;
  const slider = $("embedding-scrub");
  if (slider.value === slider.max) selectEmbeddingPosition(0);
  $("embedding-play").textContent = "Pause";
  $("embedding-detail").setAttribute("aria-live", "off");
  embeddingPlayback = setInterval(() => {
    selectEmbeddingPosition(Number(slider.value) + 1);
    if (slider.value === slider.max) stopEmbeddingPlayback();
  }, 250);
}

function changeEmbeddingYaw(delta) {
  embeddingCamera.yaw += delta;
  drawEmbedding();
}

$("embedding-toggle").addEventListener("click", () => openEmbedding());
$("embedding-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (embeddingDialog.classList.contains("prediction-mode")) {
    invalidateForecast();
    loadEmbedding($("forecast-base").value);
  } else {
    loadEmbedding($("embedding-revision").value);
  }
});
$("embedding-revision").addEventListener("change", (event) => {
  stopEmbeddingPlayback();
  selectEmbeddingPosition(embeddingData.points.findIndex((point) => point.sha === event.target.value));
});
$("embedding-scrub").addEventListener("input", (event) => {
  stopEmbeddingPlayback();
  selectEmbeddingPosition(Number(event.target.value));
});
$("embedding-view").addEventListener("change", (event) => {
  const spatial = event.target.value === "3d";
  $("embedding-camera").hidden = !spatial;
  embeddingCanvas.classList.toggle("rotatable", spatial);
  drawEmbedding();
});
$("embedding-play").addEventListener("click", toggleEmbeddingPlayback);
$("embedding-left").addEventListener("click", () => changeEmbeddingYaw(-.24));
$("embedding-right").addEventListener("click", () => changeEmbeddingYaw(.24));
$("embedding-reset").addEventListener("click", () => { Object.assign(embeddingCamera, embeddingHome); drawEmbedding(); });
$("embedding-focus").addEventListener("change", drawEmbedding);
$("embedding-open-commit").addEventListener("click", () => {
  $("show-changes").checked = true;
  embeddingDialog.close();
  loadGraph($("embedding-revision").value);
});
embeddingCanvas.addEventListener("click", (event) => {
  if (embeddingDragged) return;
  let closest = null;
  let distance = 12;
  for (const point of embeddingLocations) {
    const candidate = Math.hypot(point.xy[0] - event.offsetX, point.xy[1] - event.offsetY);
    if (candidate <= distance) { closest = point; distance = candidate; }
  }
  if (closest) {
    stopEmbeddingPlayback();
    selectEmbeddingPosition(closest.index);
  }
});
embeddingCanvas.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  embeddingDragged = false;
  if ($("embedding-view").value === "3d") {
    embeddingDrag = { id: event.pointerId, x: event.clientX, y: event.clientY, ...embeddingCamera };
    embeddingCanvas.setPointerCapture(event.pointerId);
  }
});
embeddingCanvas.addEventListener("pointermove", (event) => {
  if (embeddingDrag?.id === event.pointerId) {
    const dx = event.clientX - embeddingDrag.x, dy = event.clientY - embeddingDrag.y;
    if (!embeddingDragged && Math.hypot(dx, dy) < 4) return;
    embeddingDragged = true;
    embeddingCanvas.classList.add("dragging");
    embeddingCamera.yaw = embeddingDrag.yaw + dx * .008;
    embeddingCamera.pitch = Math.max(-1.42, Math.min(1.42, embeddingDrag.pitch + dy * .008));
    drawEmbedding();
    return;
  }
  embeddingCanvas.title = embeddingForecasts.filter((point) =>
    Math.hypot(point.xy[0] - event.offsetX, point.xy[1] - event.offsetY) <= 12).map((point) => point.label).join(" · ");
});
embeddingCanvas.addEventListener("lostpointercapture", () => {
  embeddingDrag = null;
  embeddingCanvas.classList.remove("dragging");
});
embeddingTimeline.addEventListener("click", (event) => {
  if (!embeddingTimeLocations.length) return;
  const nearest = embeddingTimeLocations.reduce((best, x, index) =>
    Math.abs(x - event.offsetX) < Math.abs(embeddingTimeLocations[best] - event.offsetX) ? index : best,
  Number($("embedding-scrub").value));
  stopEmbeddingPlayback();
  selectEmbeddingPosition(nearest);
});
embeddingDialog.addEventListener("close", () => { embeddingRequest += 1; stopEmbeddingPlayback(); });
const embeddingSizeObserver = new ResizeObserver(drawEmbedding);
embeddingSizeObserver.observe(embeddingCanvas.parentElement);
embeddingSizeObserver.observe(embeddingTimeline.parentElement);
