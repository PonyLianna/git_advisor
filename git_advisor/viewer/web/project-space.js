"use strict";

const projectDialog = $("project-space-dialog");
const projectCanvas = $("project-space-canvas");
const projectContext = projectCanvas.getContext("2d");
const projectColors = { module: "#70dcc9", document: "#c5a8ff", intent: "#ffc981" };
const clusterColors = ["#81c7ff", "#ff9780", "#8ce0af", "#d6a8ff", "#ffc074", "#ed81b8", "#67dedb",
  "#c8d77f", "#b6baff", "#f7a2a5", "#72a8e8", "#deb77c"];
const projectCamera = { yaw: -.55, pitch: .40, zoom: 1 };
const projectView = { data: null, query: null, nodes: new Map(), positions: [], selected: null, revision: null,
  request: 0, drag: null, hover: null, bounds: { center: [0, 0, 0], radius: .1 }, live: false,
  clustering: null, cluster: null, members: null, bubble: null };
let projectFrame = null;
let bubbleRequest = 0;
let motionRequest = 0;
let motionReport = null;
let motionYaw = -.55;

function projectStatus(message, error = false) {
  const status = $("project-space-status");
  status.textContent = message;
  status.classList.toggle("error", error);
}

function clusterStatus(message, error = false) {
  const status = $("project-cluster-status");
  status.textContent = message;
  status.hidden = !message;
  status.classList.toggle("error", error);
}

function validProjectClustering(payload, space) {
  if (!space || payload?.schema !== "project-clusters-v1" || payload.algorithm !== "e-means"
      || !["revision", "scope", "depth", "documents_cached"].every((key) => payload[key] === space[key])
      || !Array.isArray(payload.groups) || !payload.groups.length || !payload.assignment
      || Object.keys(payload.assignment).length !== space.entities.length) return false;
  const counts = new Map();
  for (const node of space.entities) {
    const id = payload.assignment[node.id];
    if (!Number.isInteger(id) || id < 1) return false;
    const tally = counts.get(id) || { module: 0, document: 0 };
    tally[node.kind] += 1;
    counts.set(id, tally);
  }
  const ids = new Set(payload.groups.map((group) => group?.id));
  return ids.size === payload.groups.length && ids.size === counts.size && payload.groups.every((group) => {
    const tally = counts.get(group?.id);
    return tally && typeof group.label === "string" && group.modules === tally.module && group.documents === tally.document;
  });
}

function installProjectClustering(clustering, active = null) {
  projectView.clustering = clustering;
  const select = $("project-cluster-select");
  const groups = clustering?.groups || [];
  $("project-space-legend").classList.toggle("clustered", groups.length > 0);
  $("project-cluster-color-key").hidden = !groups.length;
  select.replaceChildren(new Option("Entire space", ""), ...groups.map((group) =>
    new Option(`${group.id}. ${group.label} (${group.modules + group.documents})`, group.id)));
  select.disabled = !groups.length;
  const count = $("project-cluster-count");
  count.max = projectView.data.entities.length;
  count.value = clustering?.k || Math.min(12, Math.max(2, Math.floor(Math.sqrt(projectView.data.entities.length))));
  updateProjectClusterControls();
  setProjectCluster(groups.some((group) => group.id === active) ? active : null);
}

function updateProjectClusterControls(pending = false) {
  const disabled = pending || !projectView.live || (projectView.data?.entities.length || 0) < 2;
  $("project-cluster-fit").disabled = disabled;
  $("project-cluster-count").disabled = disabled;
  $("project-bubble-run").disabled = disabled;
  $("project-motion-run").disabled = disabled;
}

function refreshProjectSelection() {
  const select = $("project-space-entity");
  const nodes = projectView.data.entities.filter((node) => !projectView.members || projectView.members.has(node.id));
  select.replaceChildren(...nodes.map((node) => new Option(`${node.kind} · ${node.path}`, node.id)));
  select.disabled = false;
  if (!nodes.some((node) => node.id === projectView.selected)) {
    projectView.selected = nodes.find((node) => node.kind === "module" && node.files)?.id || nodes[0].id;
  }
  select.value = projectView.selected;
}

function setProjectCluster(id, selected = null) {
  projectView.cluster = id;
  projectView.members = id === null ? null : new Set(projectView.data.entities
    .filter((node) => projectView.clustering.assignment[node.id] === id).map((node) => node.id));
  $("project-cluster-select").value = id ?? "";
  $("project-cluster-boundary-label").hidden = id === null;
  $("project-space-map-mode").disabled = id !== null;
  if (selected) projectView.selected = selected;
  refreshProjectSelection();
  const group = projectView.clustering?.groups.find((item) => item.id === id);
  const links = projectView.clustering?.links?.all;
  clusterStatus(group ? `${group.modules} modules · ${group.documents} documents · Candidate search within this group`
    : links ? `${projectView.clustering.groups.length} groups · ${links.crossing} of ${links.total} dependency and reference links cross groups`
      : "");
}

function drawProjectCluster(intent = projectView.query?.intent) {
  if (intent) findProjectLocation(intent, false);
  else {
    fitProjectBounds();
    drawProjectSpace();
  }
  inspectProjectNode();
}

async function fitProjectClusters() {
  const space = projectView.data;
  if (!space || !projectView.live) return;
  clearProjectBubble();
  const token = projectView.request;
  const k = $("project-cluster-count").value;
  const query = new URLSearchParams({ revision: space.revision, scope: space.scope, depth: space.depth, k });
  updateProjectClusterControls(true);
  clusterStatus("Grouping the full embedding vectors…");
  try {
    const payload = await api(`/api/project-clusters?${query}`);
    if (token !== projectView.request || projectView.data !== space) return;
    if (!validProjectClustering(payload, space)) throw new Error("The indexed space changed. Apply the scope and try again.");
    installProjectClustering(payload);
    drawProjectCluster();
  } catch (error) {
    if (token === projectView.request && projectView.data === space) clusterStatus(error.message, true);
  } finally {
    if (token === projectView.request && projectView.data === space) updateProjectClusterControls();
  }
}

function validProjectSpace(payload) {
  const finite = (value, length) => Array.isArray(value) && value.length === length && value.every(Number.isFinite);
  if (payload?.schema !== "project-space-v1" || !Array.isArray(payload.entities) || !payload.entities.length
      || !Array.isArray(payload.links) || !Array.isArray(payload.vocabulary) || !Array.isArray(payload.stopwords)
      || typeof payload.revision !== "string" || typeof payload.scope !== "string"
      || !Number.isInteger(payload.structure_dimensions) || payload.structure_dimensions < 1 || !finite(payload.weights, 3)) return false;
  const dimensions = payload.vocabulary.length * 2 + payload.structure_dimensions;
  const ids = new Set(payload.entities.map((entity) => entity.id));
  const basis = payload.projection;
  return ids.size === payload.entities.length && finite(payload.idf, payload.vocabulary.length)
    && basis?.axes?.length === 3 && basis.axes.every((axis) => finite(axis, dimensions))
    && finite(basis.center, dimensions) && finite(basis.explained, 3)
    && payload.entities.every((node) => typeof node.id === "string" && typeof node.path === "string"
      && typeof node.name === "string" && ["module", "document"].includes(node.kind)
      && finite(node.xyz, 3) && finite(node.vector, dimensions))
    && payload.links.every((link) => ids.has(link.source) && ids.has(link.target) && typeof link.relation === "string"
      && Array.isArray(link.evidence));
}

function fitProjectBounds() {
  const coords = visibleProjectSpace().entities.map((node) => node.xyz);
  if (projectView.query) coords.push(projectView.query.xyz);
  if (!coords.length) return;
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (const coord of coords) {
    for (let dimension = 0; dimension < 3; dimension += 1) {
      low[dimension] = Math.min(low[dimension], coord[dimension]);
      high[dimension] = Math.max(high[dimension], coord[dimension]);
    }
  }
  const center = low.map((bound, dimension) => (bound + high[dimension]) / 2);
  let radius = .1;
  for (const coord of coords) radius = Math.max(radius, Math.hypot(...coord.map((value, axis) => value - center[axis])));
  projectView.bounds = { center, radius };
}

function acceptProjectSpace(space, fromSaved = false) {
  if (!validProjectSpace(space)) throw new Error("Choose a valid Project Graph space JSON file.");
  if (space.clustering && !validProjectClustering(space.clustering, space)) throw new Error("The saved groups do not match this space.");
  clearProjectBubble();
  if (fromSaved || ["revision", "scope", "depth"].some((key) => space[key] !== projectView.data?.[key])) clearProjectMotion();
  const previousIntent = projectView.data?.revision === space.revision ? projectView.query?.intent : null;
  projectView.data = space;
  projectView.nodes = new Map(space.entities.map((node) => [node.id, node]));
  projectView.query = null;
  projectView.live = !fromSaved;
  const initial = space.entities.filter((node) => node.kind === "module").sort((a, b) => b.files - a.files)[0] || space.entities[0];
  projectView.selected = initial.id;
  $("project-space-save").disabled = false;
  $("project-space-find").disabled = false;
  $("project-space-load-docs").hidden = fromSaved || space.documents_cached || !projectView.revision;
  const modules = space.entities.filter((node) => node.kind === "module").length;
  const docs = space.entities.length - modules;
  const total = space.projection.explained.reduce((sum, number) => sum + number, 0);
  $("project-space-summary").textContent = `${space.revision.slice(0, 7)} · ${modules} modules · ${docs} documents · ${(total * 100).toFixed(1)}% variance in 3D`;
  if (fromSaved) {
    $("project-space-intent").value = typeof space.proposal?.intent === "string" ? space.proposal.intent : "";
    $("project-bubble-paths").value = "";
    if ([space.view?.yaw, space.view?.pitch, space.view?.zoom].every(Number.isFinite)) {
      projectCamera.yaw = space.view.yaw;
      projectCamera.pitch = Math.max(-1.45, Math.min(1.45, space.view.pitch));
      projectCamera.zoom = Math.max(.35, Math.min(5, space.view.zoom));
    }
    if (["overview", "neighbors", "all"].includes(space.view?.map)) $("project-space-map-mode").value = space.view.map;
    $("project-cluster-boundary").checked = space.view?.linkedNeighbors !== false;
  }
  installProjectClustering(space.clustering || null, space.view?.cluster);
  renderProjectMatches();
  if ((fromSaved && $("project-space-intent").value) || (!fromSaved && previousIntent)) findProjectLocation();
  fitProjectBounds();
  inspectProjectNode();
  drawProjectSpace();
}

async function fetchProjectSpace(autoDocs = true) {
  if (!projectView.revision) return;
  clearProjectBubble();
  if (autoDocs) clearProjectMotion();
  const token = ++projectView.request;
  projectStatus("Building the project embedding…");
  $("project-space-save").disabled = true;
  $("project-space-find").disabled = true;
  updateProjectClusterControls(true);
  const query = new URLSearchParams({ revision: projectView.revision, scope: $("project-space-scope").value,
    depth: $("project-space-depth").value });
  try {
    const data = await api(`/api/project-space?${query}`);
    if (token !== projectView.request) return;
    acceptProjectSpace(data);
    if (!data.documents_cached) {
      projectStatus("Document bodies are not cached for this revision.");
      if (autoDocs) await loadProjectDocuments(token);
    } else {
      const text = data.entities.filter((node) => node.kind === "document" && node.has_text).length;
      projectStatus(`${text} documents with indexed text · ${data.links.length} links`);
    }
  } catch (error) {
    if (token === projectView.request) {
      projectStatus(error.message, true);
      $("project-space-save").disabled = !projectView.data;
      $("project-space-find").disabled = !projectView.data;
      updateProjectClusterControls();
    }
  }
}

function clearProjectMotion() {
  motionRequest += 1;
  motionReport = null;
  $("project-motion").hidden = true;
}

async function fetchGroupMotion() {
  const space = projectView.data;
  const count = $("project-cluster-count");
  if (!space || !projectView.live || !count.reportValidity()) return;
  const token = ++motionRequest;
  motionReport = null;
  const status = $("project-motion-status");
  const controls = ["project-motion-run", "project-motion-group", "project-motion-save"].map($);
  controls.forEach((control) => { control.disabled = true; });
  $("project-motion").hidden = false;
  $("project-motion-data").hidden = true;
  status.textContent = "Measuring group motion across the indexed commits…";
  const query = new URLSearchParams({ revision: space.revision, scope: space.scope, depth: space.depth, k: count.value });
  try {
    const report = await api("/api/group-motion?" + query);
    if (token !== motionRequest) return;
    motionReport = report;
    const group = $("project-motion-group");
    group.replaceChildren(...report.groups.map((item) => new Option(item.id ? item.id + ". " + item.label : item.label, item.id)));
    group.value = report.groups[1]?.id ?? 0;
    const slider = $("project-motion-time");
    slider.max = report.frames.length - 1;
    const latestChange = report.frames.findLastIndex((frame) => frame.groups[Number(group.value)].centroid_shift > 0);
    slider.value = latestChange >= 0 ? latestChange : slider.max;
    status.textContent = report.frames.length + " snapshots · fixed embedding and e-means groups · document paths";
    $("project-motion-data").hidden = false;
    renderGroupMotion();
  } catch (error) {
    if (token === motionRequest) status.textContent = error.message;
  } finally {
    if (token === motionRequest) {
      controls[0].disabled = false;
      controls.slice(1).forEach((control) => { control.disabled = !motionReport; });
    }
  }
}

function renderGroupMotion() {
  if (!motionReport || $("project-motion").hidden || !projectDialog.open) return;
  const group = Number($("project-motion-group").value);
  const slider = $("project-motion-time");
  const selected = Number(slider.value);
  const frame = motionReport.frames[selected];
  const point = frame.groups[group];
  const distance = (value) => value === null ? "—" : value.toFixed(4);
  slider.setAttribute("aria-valuetext", frame.revision.slice(0, 7) + " " + frame.subject);
  const flows = frame.transfers.filter((flow) => flow.from === group || flow.to === group)
    .map((flow) => flow.from + " → " + flow.to + " (" + flow.members + ")").join(", ");
  $("project-motion-reading").textContent = [
    frame.revision.slice(0, 7) + " " + frame.subject,
    point.members + " members",
    "+" + point.entered + " / −" + point.left + " · " + point.retained + " retained",
    "centroid " + distance(point.centroid_shift),
    "retained " + distance(point.shared_shift),
    "individual " + distance(point.mean_member_shift),
    flows ? "group transfers " + flows : ""
  ].filter(Boolean).join(" · ");

  const values = motionReport.frames.map((item) => item.groups[group]);
  drawMotionTrail(values.map((item) => item.xyz), selected);
  const surface = motionCanvas("project-motion-canvas");
  if (!surface) return;
  const { ctx, width, height } = surface;
  const series = [["centroid_shift", "#ffc981", []], ["shared_shift", "#70dcc9", [6, 3]],
    ["mean_member_shift", "#c5a8ff", [2, 3]]];
  const max = Math.max(.001, ...values.flatMap((item) => series.map(([key]) => item[key] || 0)));
  const left = 46, right = width - 8, top = 11, bottom = height - 18;
  const x = (index) => left + index / Math.max(1, values.length - 1) * (right - left);
  const y = (value) => bottom - value / max * (bottom - top);
  ctx.font = '11px "Segoe UI", sans-serif';
  ctx.fillStyle = "#b8c8de";
  ctx.fillText(max.toFixed(3), 4, top + 4);
  ctx.fillText("0", 4, bottom + 4);
  ctx.fillText(motionReport.frames[0].revision.slice(0, 7), left, height - 3);
  ctx.textAlign = "right";
  ctx.fillText(motionReport.through.slice(0, 7), right, height - 3);
  ctx.strokeStyle = "#425570";
  ctx.beginPath();
  ctx.moveTo(left, top);
  ctx.lineTo(left, bottom);
  ctx.lineTo(right, bottom);
  ctx.moveTo(x(selected), top);
  ctx.lineTo(x(selected), bottom);
  ctx.stroke();
  for (const [key, color, dash] of series) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1.5;
    ctx.setLineDash(dash);
    ctx.beginPath();
    let previous = false;
    values.forEach((item, index) => {
      const value = item[key];
      if (value !== null) {
        if (previous) ctx.lineTo(x(index), y(value));
        else ctx.moveTo(x(index), y(value));
      }
      previous = value !== null;
    });
    ctx.stroke();
    if (point[key] !== null) {
      ctx.beginPath();
      ctx.arc(x(selected), y(point[key]), 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function motionCanvas(id) {
  const canvas = $(id);
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (width < 80 || !height) return null;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  return { ctx, width, height };
}

function drawMotionTrail(centroids, selected) {
  const display = motionCanvas("project-motion-trail");
  if (!display) return;
  const { ctx, width, height } = display;
  const sinYaw = Math.sin(motionYaw), cosYaw = Math.cos(motionYaw);
  const rotate = ([x, y, z]) => [x * cosYaw + z * sinYaw, y * -.92 + (z * cosYaw - x * sinYaw) * .39];
  const points = centroids.filter(Boolean);
  ctx.font = '11px "Segoe UI", sans-serif';
  ctx.fillStyle = "#b8c8de";
  ctx.fillText("3D centroid trail", 9, 15);
  if (!points.length) return;

  const center = [0, 1, 2].map((axis) => points.reduce((sum, point) => sum + point[axis], 0) / points.length);
  const radius = Math.max(.001, ...points.map((point) => Math.hypot(...point.map((value, axis) => value - center[axis]))));
  const scale = Math.min(width - 60, height - 45) * .48 / radius;
  const projected = centroids.map((point) => {
    if (!point) return null;
    const [x, y] = rotate(point.map((value, axis) => value - center[axis]));
    return [width / 2 + x * scale, height / 2 + y * scale];
  });
  ctx.lineWidth = 1.8;
  projected.forEach((point, index) => {
    const before = projected[index - 1];
    if (!point || !before) return;
    ctx.strokeStyle = index <= selected ? "#ffc981" : "#52617b";
    ctx.beginPath();
    ctx.moveTo(...before);
    ctx.lineTo(...point);
    ctx.stroke();
  });
  if (projected[selected]) {
    ctx.fillStyle = "#ffc981";
    ctx.beginPath();
    ctx.arc(...projected[selected], 4, 0, Math.PI * 2);
    ctx.fill();
  }
  const axisOrigin = [28, height - 23];
  [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(rotate).forEach(([x, y], index) => {
    const tip = [axisOrigin[0] + x * 14, axisOrigin[1] + y * 14];
    ctx.strokeStyle = "#647a99";
    ctx.fillStyle = "#b8c8de";
    ctx.beginPath();
    ctx.moveTo(...axisOrigin);
    ctx.lineTo(...tip);
    ctx.stroke();
    ctx.fillText(String(index + 1), tip[0] + 2, tip[1]);
  });
}

function clearProjectBubble() {
  bubbleRequest += 1;
  projectView.bubble = null;
  $("project-bubble-result").replaceChildren();
  $("project-bubble-key").hidden = true;
  $("project-bubble-observed-key").hidden = true;
  $("project-bubble-run").disabled = $("project-cluster-fit").disabled;
}

function renderProjectBubble(result) {
  const output = $("project-bubble-result");
  const top = result.groups.find((group) => group.id === result.leaders[0]);
  const observed = result.observed;
  const actualGroups = new Map(observed?.groups.map((group) => [group.id, group.share]));
  const groupLabel = (group) => group.id ? `Group ${group.id} · ${group.label}` : group.label;
  const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 });
  output.replaceChildren(element("h3", top ? groupLabel(top) : "No group estimate"),
    element("p", `${result.training.moving} graph-moving commits in ${result.training.transitions} earlier transitions. `
      + `Estimated ${result.estimated_facts.toFixed(1)} changed facts given a structural change.`, "field-help"));
  if (top?.representatives.length) output.append(element("code", top.representatives.join(" · ")));
  if (result.leaders.length > 1) output.append(element("p", `${result.leaders.length} groups tied for first.`, "field-help"));
  const hurdle = result.hurdle;
  if (hurdle) {
    const interval = hurdle.size_interval.join("–");
    const support = hurdle.interval_calibration_cases
      ? `${hurdle.interval_calibration_cases} earlier cases used for interval calibration` : "empirical interval, limited history";
    output.append(element("p", `${percent.format(hurdle.movement_probability)} graph-movement probability · `
      + `median ${hurdle.size_point_estimate} changed facts · 90% target interval ${interval} · ${support}`, "field-help"));
  }
  for (const path of result.planned_path_evidence ?? []) {
    if (path.status === "outside_map") output.append(element("p", `${path.path} falls outside the mapped groups.`, "field-help"));
    if (path.status === "outside_scope") output.append(element("p", `${path.path} falls outside the indexed scope.`, "field-help"));
  }
  if (observed) {
    const outcome = observed.hit === null ? "No scored group" : observed.hit ? "Top group matched" : "Top group differed";
    output.append(element("p", `Recorded ${observed.revision.slice(0, 7)} · ${observed.changed_facts} changed facts · ${outcome}`, "field-help"));
  }
  const scores = element("div", undefined, "project-bubble-scores");
  for (const header of ["Group", "Forecast", "Recorded"]) scores.append(element("strong", header));
  const shown = result.groups.filter((group, offset) => offset < 4 || observed?.leaders.includes(group.id));
  for (const group of shown) {
    scores.append(element("span", groupLabel(group)), element("span", percent.format(group.share)),
      element("span", observed?.changed_facts ? percent.format(actualGroups.get(group.id)) : "—"));
  }
  output.append(scores);
  const save = element("button", "Save group forecast", "button small");
  save.type = "button";
  save.addEventListener("click", () => downloadProjectJSON(result, `group-forecast-${result.revision.slice(0, 7)}.json`));
  output.append(save);
}

async function forecastProjectBubble() {
  const space = projectView.data;
  const intent = $("project-space-intent");
  const count = $("project-cluster-count");
  if (!space || !projectView.live || !intent.reportValidity() || !count.reportValidity()) return;
  const token = ++bubbleRequest;
  const projectRequest = projectView.request;
  $("project-bubble-run").disabled = true;
  $("project-bubble-result").replaceChildren(element("p", "Measuring earlier graph movement by group…", "field-help"));
  try {
    const plannedPaths = $("project-bubble-paths").value.split("\n").map((path) => path.trim()).filter(Boolean);
    const result = await api("/api/bubble-forecast", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ revision: space.revision, scope: space.scope, depth: space.depth,
        clusters: Number(count.value), intent: intent.value, action: $("project-bubble-action").value,
        planned_paths: plannedPaths }) });
    if (token !== bubbleRequest || projectRequest !== projectView.request) return;
    if (!validProjectClustering(result.clustering, space)) throw new Error("The project map changed. Apply the scope and try again.");
    projectView.query = null;
    projectView.bubble = result;
    installProjectClustering(result.clustering);
    renderProjectMatches();
    renderProjectBubble(result);
    fitProjectBounds();
    drawProjectSpace();
  } catch (error) {
    if (token === bubbleRequest && projectRequest === projectView.request) {
      $("project-bubble-result").replaceChildren(element("p", error.message, "field-help error"));
    }
  } finally {
    if (token === bubbleRequest && projectRequest === projectView.request) updateProjectClusterControls();
  }
}

async function loadProjectDocuments(token = ++projectView.request) {
  try {
    $("project-space-load-docs").disabled = true;
    updateProjectClusterControls(true);
    projectStatus("Reading documents from this Git revision…");
    await api("/api/project-documents", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ revision: projectView.revision }) });
    while (projectDialog.open && token === projectView.request) {
      const job = await api("/api/status");
      if (job.kind !== "project-documents") throw new Error("Document loading was interrupted. Try again.");
      if (job.status === "failed") throw new Error(job.error);
      if (job.status === "ready") { await fetchProjectSpace(false); break; }
      await new Promise((resolve) => setTimeout(resolve, 400));
    }
  } catch (error) {
    if (token === projectView.request) projectStatus(error.message, true);
  } finally {
    $("project-space-load-docs").disabled = false;
    if (token === projectView.request) updateProjectClusterControls();
  }
}

function queryProjectSpace(data, intent, members = null) {
  const stop = new Set(data.stopwords);
  const words = (intent.normalize("NFKC").replace(/([a-z0-9])(?=[A-Z])/g, "$1 ").toLowerCase()
    .match(/[\p{L}\p{N}]{2,32}/gu) || []).filter((word) => !stop.has(word));
  const counts = new Map();
  for (const token of words) counts.set(token, (counts.get(token) || 0) + 1);
  const body = data.vocabulary.map((term, index) => Math.log1p(counts.get(term) || 0) * data.idf[index]);
  const length = Math.hypot(...body);
  if (!length) throw new Error("No indexed terms match. Try a symbol or term used by the project.");
  const [textWeight, contextWeight] = data.weights;
  const scale = length * Math.hypot(textWeight, contextWeight);
  const query = body.map((value) => textWeight * value / scale)
    .concat(body.map((value) => contextWeight * value / scale), Array(data.structure_dimensions).fill(0));
  const xyz = data.projection.axes.map((axis) => axis.reduce((sum, weight, index) =>
    sum + weight * (query[index] - data.projection.center[index]), 0));
  const entities = members ? data.entities.filter((node) => members.has(node.id)) : data.entities;
  const codeExists = entities.some((node) => node.kind === "module" && node.files);
  const documentation = ["documentation", "docs", "readme", "changelog"].some((word) => counts.has(word));
  const ranked = entities.filter((node) => node.kind === "document" || node.files || (node.documents && (documentation || !codeExists)))
    .map((node) => ({ node, score: node.vector.reduce((sum, component, index) => sum + component * query[index], 0) }))
    .filter((item) => item.score > 0).sort((left, right) => right.score - left.score || left.node.path.localeCompare(right.node.path));
  return { intent, xyz, placements: ranked.filter((item) => item.node.kind === "module").slice(0, 6),
    documents: ranked.filter((item) => item.node.kind === "document").slice(0, 6) };
}

function findProjectLocation(intent = $("project-space-intent").value.trim(), autoSelect = true) {
  if (!projectView.data) return;
  try {
    projectView.query = queryProjectSpace(projectView.data, intent, projectView.members);
    renderProjectMatches();
    fitProjectBounds();
    const candidate = autoSelect && projectView.query.placements[0]?.node;
    if (candidate) selectProjectNode(candidate.id);
    else drawProjectSpace();
  } catch (error) {
    projectView.query = null;
    renderProjectMatches(error.message);
    fitProjectBounds();
    drawProjectSpace();
  }
}

function renderProjectMatches(error) {
  const target = $("project-space-matches");
  target.replaceChildren();
  if (error) target.append(element("p", error, "field-help error"));
  if (!projectView.query) return;
  for (const [title, choices] of [["Module matches", projectView.query.placements], ["Related documents", projectView.query.documents]]) {
    target.append(element("h3", title));
    if (!choices.length) { target.append(element("p", "No matches in this scope.", "field-help")); continue; }
    const list = element("ul", undefined, "edge-list");
    for (const { node, score } of choices) {
      const entry = element("li");
      const button = element("button", node.name, "edge-item");
      button.type = "button";
      button.append(element("small", `${node.path} · Similarity ${score.toFixed(3)}`));
      button.addEventListener("click", () => selectProjectNode(node.id));
      entry.append(button);
      list.append(entry);
    }
    target.append(list);
  }
  if (state.graph?.revision === projectView.data.revision && projectView.query.placements.length >= 2) {
    const compare = element("button", "Compare with Git history", "button small");
    compare.type = "button";
    compare.addEventListener("click", () => {
      projectDialog.close();
      $("placement-intent").value = projectView.query.intent;
      $("placement-candidates").value = projectView.query.placements.slice(0, 2).map((item) => item.node.path).join("\n");
      $("placement-candidates").dispatchEvent(new Event("input", { bubbles: true }));
      openPlacement();
    });
    target.append(compare);
  }
}

function selectProjectNode(id) {
  if (!projectView.nodes.has(id)) return;
  if (projectView.members && !projectView.members.has(id)) {
    setProjectCluster(projectView.clustering.assignment[id], id);
    projectCamera.zoom = 1;
    drawProjectCluster();
    return;
  }
  projectView.selected = id;
  $("project-space-entity").value = id;
  if (projectView.members || $("project-space-map-mode").value === "neighbors") fitProjectBounds();
  inspectProjectNode();
  drawProjectSpace();
}

function inspectProjectNode() {
  const target = $("project-space-detail");
  target.replaceChildren();
  const node = projectView.nodes.get(projectView.selected);
  if (!node) return;
  target.append(element("h3", node.name), element("code", node.path));
  const group = projectView.clustering?.groups.find((item) => item.id === projectView.clustering.assignment[node.id]);
  if (group) target.append(element("p", `Group ${group.id} · ${group.label}`, "field-help"));
  if (node.kind === "module") target.append(element("p", `${node.files} tracked files · ${node.documents} documents in this module`, "field-help"));
  else target.append(element("p", node.has_text ? "Indexed document text" : "Path and graph links only", "field-help"));
  const related = projectView.data.links.filter((link) => link.source === node.id || link.target === node.id);
  const list = element("ul", undefined, "edge-list");
  for (const link of related) {
    const outgoing = link.source === node.id;
    const other = projectView.nodes.get(outgoing ? link.target : link.source);
    const item = element("li");
    const button = element("button", `${outgoing ? "→" : "←"} ${other.name}`, "edge-item");
    button.type = "button";
    const evidence = link.evidence[0];
    const location = evidence ? ` · ${evidence.path}:${evidence.line}` : "";
    const boundary = projectView.members && !projectView.members.has(other.id)
      ? ` · Open group ${projectView.clustering.assignment[other.id]}` : "";
    button.append(element("small", `${relationLabel(link.relation)} · ${link.count}${location}${boundary}`));
    button.addEventListener("click", () => selectProjectNode(other.id));
    item.append(button);
    list.append(item);
  }
  target.append(element("h3", `Links (${related.length})`), list);
}

function visibleProjectSpace() {
  if (!projectView.data) return { entities: [], links: [] };
  const { entities, links } = projectView.data;
  const mode = $("project-space-map-mode").value;
  const selected = projectView.selected;
  const members = projectView.members;
  if (members) {
    const neighbors = new Set();
    const show = $("project-cluster-boundary").checked;
    const visibleLinks = links.filter((link) => {
      if (members.has(link.source) && members.has(link.target)) return true;
      if (!show || (link.source !== selected && link.target !== selected)) return false;
      neighbors.add(link.source === selected ? link.target : link.source);
      return true;
    });
    return { entities: entities.filter((node) => members.has(node.id) || neighbors.has(node.id)), links: visibleLinks };
  }
  if (mode === "neighbors") {
    const ids = new Set([selected]);
    for (const link of links) {
      if (link.source === selected) ids.add(link.target);
      if (link.target === selected) ids.add(link.source);
    }
    for (const match of projectView.query?.placements.slice(0, 3) || []) ids.add(match.node.id);
    return { entities: entities.filter((node) => ids.has(node.id)),
      links: links.filter((link) => ids.has(link.source) && ids.has(link.target)) };
  }
  if (mode === "overview" && links.length > 900) {
    const selectedLinks = links.filter((link) => link.source === selected || link.target === selected);
    const modules = new Set(entities.filter((node) => node.kind === "module" && node.path.split("/").length <= 2).map((node) => node.id));
    const core = links.filter((link) => link.source !== selected && link.target !== selected
      && modules.has(link.source) && modules.has(link.target));
    return { entities, links: selectedLinks.concat(core.slice(0, 900)) };
  }
  return { entities, links };
}

function drawProjectSpace() {
  if (!projectDialog.open) return;
  const width = projectCanvas.clientWidth, height = projectCanvas.clientHeight;
  const density = window.devicePixelRatio || 1;
  const pixels = [Math.round(width * density), Math.round(height * density)];
  if (projectCanvas.width !== pixels[0] || projectCanvas.height !== pixels[1]) {
    [projectCanvas.width, projectCanvas.height] = pixels;
  }
  const ctx = projectContext;
  ctx.setTransform(density, 0, 0, density, 0, 0);
  ctx.clearRect(0, 0, width, height);
  projectView.positions = [];
  if (!projectView.data || width < 1 || height < 1) return;
  const { center, radius } = projectView.bounds;
  const { yaw, pitch, zoom } = projectCamera;
  const sinYaw = Math.sin(yaw), cosYaw = Math.cos(yaw), sinPitch = Math.sin(pitch), cosPitch = Math.cos(pitch);
  const scale = Math.min(width, height) * .40 * zoom / radius;

  function project(xyz) {
    const [x, y, z] = xyz.map((value, index) => value - center[index]);
    const horizontal = x * cosYaw + z * sinYaw;
    const near = z * cosYaw - x * sinYaw;
    const vertical = y * cosPitch - near * sinPitch;
    return [width * .5 + horizontal * scale, height * .49 - vertical * scale, y * sinPitch + near * cosPitch];
  }

  const visible = visibleProjectSpace();
  const projectMap = new Map(visible.entities.map((node) => [node.id, project(node.xyz)]));
  const origin = project([0, 0, 0]);
  ctx.font = '11px "Segoe UI", sans-serif';
  ctx.fillStyle = "#9eafc8";
  for (let axis = 0; axis < 3; axis += 1) {
    const tip = [0, 0, 0];
    tip[axis] = radius * .64;
    const position = project(tip);
    plotLine(ctx, origin, position, "#43607c", 1, true);
    ctx.fillText(`PC${axis + 1}`, position[0] + 4, position[1] - 3);
  }

  if ($("project-space-links").checked) {
    for (const link of visible.links) {
      const selected = link.source === projectView.selected || link.target === projectView.selected;
      const document = link.source.startsWith("doc:") || link.target.startsWith("doc:");
      const boundary = projectView.members && (!projectView.members.has(link.source) || !projectView.members.has(link.target));
      const color = boundary ? "#a6b5c5" : selected ? (document ? "#bca0f3" : "#72d2c2") : document ? "#63488580" : "#39567375";
      plotLine(ctx, projectMap.get(link.source), projectMap.get(link.target), color, selected ? 1.65 : .9,
        boundary || link.relation === "DOCUMENTS" || link.relation === "CONTAINS");
    }
  }
  const rendered = $("project-space-links").checked ? visible.links.length : 0;
  $("project-space-visible").textContent = projectView.members
    ? `${projectView.members.size} group points · ${visible.entities.length - projectView.members.size} linked neighbors · ${rendered} links`
    : `${visible.entities.length} of ${projectView.data.entities.length} points · ${rendered} of ${projectView.data.links.length} links`;
  const candidates = projectView.query?.placements.slice(0, 3) || [];
  const hits = new Set(candidates.map((item) => item.node.id));
  const query = projectView.query && project(projectView.query.xyz);
  $("project-intent-key").hidden = !query;
  if (query) {
    for (const { node } of candidates) plotLine(ctx, query, projectMap.get(node.id), "#ffc981", 1.5, true);
  }

  const nodes = visible.entities.map((node) => ({ node, coords: projectMap.get(node.id) }));
  nodes.sort((left, right) => left.coords[2] - right.coords[2]);
  for (const { node, coords } of nodes) {
    const [x, y] = coords;
    const selected = projectView.selected === node.id;
    const radius = selected ? 7 : hits.has(node.id) ? 6 : node.kind === "module" ? 5 : 4;
    const group = projectView.clustering?.assignment[node.id];
    const boundary = projectView.members && !projectView.members.has(node.id);
    const color = boundary ? "#a6b5c5" : group ? clusterColors[(group - 1) % clusterColors.length] : projectColors[node.kind];
    ctx.fillStyle = color;
    if (node.kind === "module") plotDot(ctx, [x, y], radius, color);
    else ctx.fillRect(x - radius, y - radius, radius * 2, radius * 2);
    if (selected || hits.has(node.id)) plotDot(ctx, [x, y], radius + 3, selected ? "#ecf8ff" : projectColors.intent, false);
    projectView.positions.push({ id: node.id, coords, radius });
  }
  if (query) {
    const [x, y] = query;
    ctx.fillStyle = projectColors.intent;
    ctx.beginPath(); ctx.moveTo(x, y - 8); ctx.lineTo(x + 8, y); ctx.lineTo(x, y + 8); ctx.lineTo(x - 8, y); ctx.fill();
    ctx.fillText("Proposed change", x + 11, y + 4);
  }
  const bubble = projectView.bubble;
  const expected = bubble?.groups.find((group) => group.id === bubble.leaders[0]);
  const actual = bubble?.observed?.groups.find((group) => group.id === bubble.observed.leaders[0]);
  const markers = [
    [expected, "project-bubble-key", "#ffc981", 7, "Predicted"],
    [actual, "project-bubble-observed-key", "#eda1ef", 11, "Recorded"],
  ];
  for (const [group, key, color, size, label] of markers) {
    const show = group?.xyz && (!projectView.cluster || group.id === projectView.cluster);
    $(key).hidden = !show;
    if (show) {
      const [x, y] = project(group.xyz);
      plotDot(ctx, [x, y], size, color, false);
      ctx.fillStyle = color;
      ctx.fillText(`${label} ${group.id}`, x + 12, y + (label === "Predicted" ? -11 : 18));
    }
  }
  const labels = nodes.filter(({ node }) => node.id === projectView.selected || node.id === projectView.hover
    || hits.has(node.id) || nodes.length <= 15 || (node.kind === "module" && node.path.split("/").length <= 2));
  const used = [];
  labels.sort((left, right) => Number(right.node.id === projectView.selected) - Number(left.node.id === projectView.selected));
  for (const { node, coords: [x, y] } of labels) {
    const label = node.name.length > 28 ? `${node.name.slice(0, 27)}…` : node.name;
    const box = { x: x + 9, y: y - 9, width: ctx.measureText(label).width + 3 };
    if (used.some((other) => Math.abs(other.y - box.y) < 15 && other.x < box.x + box.width && box.x < other.x + other.width)) continue;
    used.push(box);
    ctx.fillStyle = node.id === projectView.selected ? "#f3f8ff" : "#b8c9df";
    ctx.fillText(label, box.x, box.y);
  }
}

function projectHit(x, y) {
  return [...projectView.positions].reverse().find(({ coords, radius }) =>
    Math.hypot(coords[0] - x, coords[1] - y) <= radius + 5);
}

function changeProjectCamera(yaw = 0, pitch = 0, zoom = 1) {
  projectCamera.yaw += yaw;
  projectCamera.pitch = Math.max(-1.45, Math.min(1.45, projectCamera.pitch + pitch));
  projectCamera.zoom = Math.max(.35, Math.min(5, projectCamera.zoom * zoom));
  drawProjectSpace();
}

function scheduleProjectDraw() {
  if (projectFrame !== null) return;
  projectFrame = requestAnimationFrame(() => { projectFrame = null; drawProjectSpace(); });
}

$("project-space-toggle").addEventListener("click", () => {
  projectView.revision = state.graph?.revision || null;
  projectDialog.showModal();
  $("project-space-apply").disabled = !projectView.revision;
  if (projectView.revision) fetchProjectSpace();
  else projectStatus("Connect a repository or open a saved space.");
});
$("project-space-form").addEventListener("submit", (event) => { event.preventDefault(); fetchProjectSpace(); });
$("project-space-load-docs").addEventListener("click", () => loadProjectDocuments());
$("project-cluster-form").addEventListener("submit", (event) => { event.preventDefault(); fitProjectClusters(); });
$("project-cluster-select").addEventListener("change", (event) => {
  setProjectCluster(Number(event.target.value) || null);
  projectCamera.zoom = 1;
  drawProjectCluster();
});
$("project-cluster-boundary").addEventListener("change", () => { fitProjectBounds(); drawProjectSpace(); });
$("project-space-query").addEventListener("submit", (event) => {
  event.preventDefault();
  clearProjectBubble();
  findProjectLocation();
});
$("project-bubble-run").addEventListener("click", forecastProjectBubble);
$("project-motion-run").addEventListener("click", fetchGroupMotion);
$("project-motion-time").addEventListener("input", renderGroupMotion);
$("project-motion-group").addEventListener("change", renderGroupMotion);
for (const [id, rotation] of [["project-motion-left", -.35], ["project-motion-right", .35]]) {
  $(id).addEventListener("click", () => { motionYaw += rotation; renderGroupMotion(); });
}
$("project-motion-save").addEventListener("click", () => {
  if (motionReport) downloadProjectJSON(motionReport, "group-motion-" + motionReport.through.slice(0, 7) + ".json");
});
$("project-cluster-count").addEventListener("input", () => {
  clearProjectMotion();
  $("project-motion-run").disabled = !projectView.live || !projectView.data;
});
new ResizeObserver(renderGroupMotion).observe($("project-motion-canvas"));
for (const id of ["project-space-intent", "project-bubble-paths", "project-bubble-action", "project-cluster-count"]) {
  $(id).addEventListener("input", () => {
    clearProjectBubble();
    drawProjectSpace();
  });
}
$("project-space-entity").addEventListener("change", (event) => selectProjectNode(event.target.value));
$("project-space-links").addEventListener("change", drawProjectSpace);
$("project-space-map-mode").addEventListener("change", () => { projectCamera.zoom = 1; fitProjectBounds(); drawProjectSpace(); });
$("project-space-left").addEventListener("click", () => changeProjectCamera(-.24));
$("project-space-right").addEventListener("click", () => changeProjectCamera(.24));
$("project-space-in").addEventListener("click", () => changeProjectCamera(0, 0, 1.2));
$("project-space-out").addEventListener("click", () => changeProjectCamera(0, 0, 1 / 1.2));
$("project-space-reset").addEventListener("click", () => { Object.assign(projectCamera, { yaw: -.55, pitch: .40, zoom: 1 }); drawProjectSpace(); });
function downloadProjectJSON(payload, name) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload)], { type: "application/json" }));
  const link = element("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("project-space-save").addEventListener("click", () => {
  if (!projectView.data) return;
  const payload = { ...projectView.data, clustering: projectView.clustering,
    view: { ...projectCamera, map: $("project-space-map-mode").value, cluster: projectView.cluster,
      linkedNeighbors: $("project-cluster-boundary").checked },
    proposal: projectView.query ? { intent: projectView.query.intent } : null };
  downloadProjectJSON(payload, `project-space-${payload.revision.slice(0, 7)}.json`);
});
$("project-space-open").addEventListener("click", () => $("project-space-file").click());
$("project-space-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const token = ++projectView.request;
  try {
    const space = JSON.parse(await file.text());
    if (token !== projectView.request) return;
    if (space?.schema === "project-clusters-v1") {
      if (!validProjectClustering(space, projectView.data)) throw new Error("Open the matching project space before loading its groups.");
      clearProjectBubble();
      installProjectClustering(space);
      drawProjectCluster();
    } else {
      acceptProjectSpace(space, true);
    }
    projectStatus(`Opened ${file.name}`);
  } catch (error) {
    if (token === projectView.request) projectStatus(error.message, true);
  } finally {
    if (token === projectView.request) {
      $("project-space-save").disabled = !projectView.data;
      $("project-space-find").disabled = !projectView.data;
      updateProjectClusterControls();
    }
    event.target.value = "";
  }
});

projectCanvas.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  projectCanvas.setPointerCapture(event.pointerId);
  projectView.drag = { x: event.clientX, y: event.clientY, yaw: projectCamera.yaw, pitch: projectCamera.pitch };
});
projectCanvas.addEventListener("pointermove", (event) => {
  const drag = projectView.drag;
  if (!drag) {
    const hover = projectHit(event.offsetX, event.offsetY)?.id || null;
    if (hover !== projectView.hover) { projectView.hover = hover; scheduleProjectDraw(); }
    return;
  }
  const x = event.clientX - drag.x, y = event.clientY - drag.y;
  if (Math.hypot(x, y) < 4 && !drag.moved) return;
  drag.moved = true;
  projectCanvas.classList.add("dragging");
  projectCamera.yaw = drag.yaw + x * .008;
  projectCamera.pitch = Math.max(-1.45, Math.min(1.45, drag.pitch + y * .008));
  scheduleProjectDraw();
});
projectCanvas.addEventListener("pointerup", (event) => {
  if (projectView.drag && !projectView.drag.moved) {
    const hit = projectHit(event.offsetX, event.offsetY);
    if (hit) selectProjectNode(hit.id);
  }
  projectView.drag = null;
  projectCanvas.classList.remove("dragging");
});
projectCanvas.addEventListener("pointercancel", () => { projectView.drag = null; projectCanvas.classList.remove("dragging"); });
projectCanvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  changeProjectCamera(0, 0, Math.exp(-event.deltaY * .0015));
}, { passive: false });
projectDialog.addEventListener("close", () => { projectView.request += 1; clearProjectBubble(); });
new ResizeObserver(drawProjectSpace).observe(projectCanvas.parentElement);
