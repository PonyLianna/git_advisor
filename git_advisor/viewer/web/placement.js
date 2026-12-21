"use strict";

const placementDialog = $("placement-dialog");
let placementBase = null;
let placementRequest = 0;

function lines(id) {
  return $(id).value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
}

function placementStatus(message, error = false) {
  const status = $("placement-status");
  status.textContent = message;
  status.classList.toggle("error", error);
}

function clearPlacement() {
  $("placement-report").replaceChildren();
  placementStatus("Results will show historical matches and any conflicts with your rules.");
}

function openPlacement(node) {
  if (!state.graph) return;
  if (placementBase !== state.graph.revision) {
    clearPlacement();
    trainingStatus("");
  }
  placementBase = state.graph.revision;
  $("placement-base").textContent = `Base commit ${placementBase.slice(0, 7)}`;
  if (node) {
    const current = lines("placement-candidates");
    const exact = [...state.nodes.values()].filter((other) => other.path === node.path && other.name === node.name);
    const location = node.kind === "file" || node.kind === "module" ? node.path
      : exact.length === 1 ? `${node.path}::${node.name}` : node.id;
    if (!current.includes(location)) {
      $("placement-candidates").value = [...current, location].join("\n");
      clearPlacement();
    }
  }
  if (!placementDialog.open) placementDialog.showModal();
}

function readProposal() {
  const dependencies = lines("placement-dependencies").map((line) => {
    const match = line.match(/^(\w+)\s+(.+)$/);
    if (!match) throw new Error("Enter planned dependencies as RELATION target, one per line.");
    return { relation: match[1], target: match[2] };
  });
  const rules = lines("placement-rules").map((line) => {
    const parts = line.split(/\s*(?:→|->)\s*/);
    if (parts.length !== 2 || !parts[0] || !parts[1]) throw new Error("Enter each rule as source → target.");
    return { source: parts[0], target: parts[1] };
  });
  return { intent: $("placement-intent").value, component_type: $("placement-type").value,
    kind: $("placement-kind").value, action: $("placement-action").value,
    candidates: lines("placement-candidates"), dependencies, contracts: lines("placement-contracts"), rules };
}

function placementConcerns(concerns) {
  const list = element("ul", undefined, "placement-concerns");
  for (const concern of concerns) {
    const item = element("li", undefined, concern.severity === "blocked" ? "blocked" : "");
    item.append(element("span", concern.message));
    for (const node of concern.evidence) {
      item.append(element("code", sourceLocation(node)));
    }
    list.append(item);
  }
  return list;
}

function placementSignals(precedent) {
  const list = element("dl", undefined, "placement-signals");
  for (const [name, value] of [["Path overlap", precedent.path_overlap], ["Action match", precedent.action_match],
    ["Delta similarity", precedent.delta_similarity], ["Topic overlap", precedent.intent_overlap]]) {
    list.append(element("dt", name), element("dd", typeof value === "boolean" ? (value ? "Yes" : "No") : value.toFixed(2)));
  }
  return list;
}

function placementPrecedent(precedent) {
  const item = element("li", undefined, "placement-precedent");
  const link = element("button", undefined, "placement-commit");
  link.type = "button";
  link.append(element("code", precedent.sha.slice(0, 7)), element("span", precedent.subject || "Untitled commit"));
  link.title = "Open this commit in the graph";
  link.addEventListener("click", async () => {
    placementDialog.close();
    $("show-changes").checked = true;
    await loadGraph(precedent.sha);
    if (state.graph?.revision !== precedent.sha) return;
    const source = precedent.changes.find((change) => state.nodes.has(change.source.id));
    if (source) selectNode(source.source.id, true);
  });
  item.append(link);
  const evidence = element("details", undefined, "placement-evidence");
  evidence.append(element("summary", "Graph evidence"), placementSignals(precedent));
  const changes = element("ul");
  for (const change of precedent.changes) {
    const relationship = change.relation ? ` ${relationLabel(change.relation)} ${change.target.name}` : "";
    const entry = element("li", `${change.change} ${change.source.name}${relationship}`);
    entry.append(element("code", `${sourceLocation(change)} · ${(change.revision || precedent.sha).slice(0, 7)}`));
    changes.append(entry);
  }
  evidence.append(changes);
  item.append(evidence);
  return item;
}

function trainingStatus(message, error = false) {
  const target = $("train-status");
  target.textContent = message;
  target.classList.toggle("error", error);
}

function forecastEvaluation(forecast) {
  const result = element("details", undefined, "forecast-evaluation");
  result.append(element("summary", "Predictor holdout results"));
  const evaluation = forecast.evaluation;
  result.append(element("p", `${evaluation.training_samples} training · ${evaluation.holdout_samples} holdout · ${evaluation.nonzero_holdout_deltas} holdout graph changes`, "field-help"));
  if (!evaluation.training_provenance.supplied_plan) {
    result.append(element("p", "Training used commit subjects. Candidate-specific plan fields need supplied historical actions to inform the latent forecast.", "field-help"));
  }
  const table = element("table");
  const heading = table.createTHead().insertRow();
  for (const label of ["Control", "Delta RMSE", "Changed only", "Link recall@5"]) heading.append(element("th", label));
  const controls = { conditioned: "Action-conditioned", no_change: "No change", state_only: "State only",
    tag_only: "Tag only", shuffled_actions: "Shuffled actions", retrieval: "Historical retrieval" };
  const body = table.createTBody();
  for (const [key, label] of Object.entries(controls)) {
    const metrics = evaluation.controls[key];
    if (!metrics) continue;
    const row = body.insertRow();
    row.append(element("th", label));
    for (const value of [metrics.delta_rmse, metrics.nonzero_delta_rmse, metrics.attachment_recall_at_5]) {
      row.append(element("td", value === null ? "—" : value.toFixed(3)));
    }
  }
  result.append(table);
  return result;
}

function forecastCard(candidate) {
  const forecast = element("details", undefined, "forecast-card");
  forecast.append(element("summary", "Advisory forecast"));
  if (candidate.status !== "available") {
    forecast.append(element("p", candidate.reason, "field-help"));
    return forecast;
  }
  forecast.append(element("p", `Predicted change magnitude ${candidate.delta_norm.toFixed(2)} · Plan alignment ${candidate.plan_alignment.toFixed(2)}`, "field-help"));
  if (candidate.declared_links.length) {
    forecast.append(element("p", `Declared by plan: ${candidate.declared_links.map((link) => link.node.name).join(", ")}`, "field-help"));
  }
  const links = element("ul", undefined, "forecast-links");
  for (const link of candidate.attachments) {
    const item = element("li");
    const direction = link.direction === "incoming" ? "toward the new component" : "from the new component";
    const button = element("button", `${relationLabel(link.relation)} · ${link.node.name}`, "placement-commit");
    button.type = "button";
    button.addEventListener("click", () => {
      placementDialog.close();
      selectNode(link.target, true);
    });
    item.append(button, element("code", `${sourceLocation(link.node)} · ${direction}`));
    links.append(item);
  }
  forecast.append(candidate.attachments.length ? links
    : element("p", "No inferred links with learned support in this scope.", "field-help"));
  return forecast;
}

function renderPlacement(report) {
  const output = $("placement-report");
  output.replaceChildren();
  placementStatus(`${report.history_transitions} earlier transitions reviewed · ${report.structural_commits} changed the shared graph neighborhood`);
  const forecast = report.forecast;
  const predictions = new Map();
  if (forecast?.status === "available") {
    output.append(forecastEvaluation(forecast));
    if (forecast.candidates.some((candidate) => candidate.status === "available")) {
      const plot = element("button", "Compare forecasts in 3D", "button small");
      plot.type = "button";
      plot.addEventListener("click", () => {
        placementDialog.close();
        openPrediction({ revision: report.revision, scope: forecast.scope, proposal: report.proposal });
      });
      output.append(plot);
    }
    for (const candidate of forecast.candidates) predictions.set(candidate.candidate, candidate);
    for (const dependency of forecast.unresolved_dependencies) {
      output.append(element("p", `The forecast scope could not resolve ${dependency.relation} ${dependency.target}.`, "field-help"));
    }
  } else if (forecast?.status === "unavailable") {
    output.append(element("p", forecast.reason, "field-help"));
  }
  if (report.concerns.length) {
    output.append(element("h3", "Proposal concerns"), placementConcerns(report.concerns));
  }
  for (const candidate of report.candidates) {
    const card = element("article", undefined, "placement-card");
    const header = element("div", undefined, "placement-candidate-header");
    header.append(element("h3", candidate.anchor?.name || candidate.candidate));
    if (candidate.blocked) header.append(element("span", "Rule conflict", "placement-flag"));
    else if (candidate.score !== null) header.append(element("span", `Similarity ${candidate.score.toFixed(2)}`, "placement-score"));
    card.append(header);
    if (candidate.anchor) card.append(element("code", sourceLocation(candidate.anchor)));
    if (candidate.concerns.length) card.append(placementConcerns(candidate.concerns));
    if (candidate.anchor) {
      const count = candidate.matching_commits;
      const support = count ? `${count} matching ${count === 1 ? "commit" : "commits"}${candidate.evidence === "limited" ? " · Limited history" : ""}`
        : "No matching structural history for this location.";
      card.append(element("p", support, "placement-support"));
    }
    if (candidate.architecture_direction) {
      const { score, support } = candidate.architecture_direction;
      const label = score === null ? "Architecture direction unavailable" : `Architecture direction ${score.toFixed(2)}`;
      card.append(element("p", `${label} · ${support} earlier ${report.proposal.action} changes`, "field-help"));
    }
    if (candidate.precedents.length) {
      const list = element("ol", undefined, "placement-precedents");
      list.append(...candidate.precedents.map(placementPrecedent));
      card.append(list);
    }
    if (predictions.has(candidate.candidate)) card.append(forecastCard(predictions.get(candidate.candidate)));
    output.append(card);
  }
}

async function watchTraining() {
  try {
    const job = await api("/api/status");
    if (job.kind === "train-predictor" && job.status === "running") {
      setTimeout(watchTraining, 500);
      return;
    }
    if (job.kind === "train-predictor" && job.status === "ready") {
      const evaluation = job.evaluation;
      trainingStatus(`Trained on ${evaluation.training_samples} transitions using commit subjects. Holdout: ${evaluation.holdout_samples}.`);
      if (placementDialog.open && lines("placement-candidates").length >= 2 && $("placement-form").checkValidity()) {
        $("placement-form").requestSubmit();
      }
    } else if (job.kind === "train-predictor" && job.status === "failed") {
      trainingStatus(job.error, true);
    }
  } catch (error) {
    trainingStatus(error.message, true);
  }
  $("train-predictor").disabled = false;
}

$("train-predictor").addEventListener("click", async () => {
  $("train-predictor").disabled = true;
  trainingStatus("Training on earlier indexed revisions…");
  try {
    await api("/api/train-predictor", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ revision: placementBase }) });
    watchTraining();
  } catch (error) {
    trainingStatus(error.message, true);
    $("train-predictor").disabled = false;
  }
});

$("placement-toggle").addEventListener("click", () => openPlacement());
$("placement-form").addEventListener("input", () => {
  placementRequest += 1;
  $("placement-submit").disabled = false;
  clearPlacement();
});
placementDialog.addEventListener("close", () => {
  placementRequest += 1;
  $("placement-submit").disabled = false;
});
$("placement-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const request = ++placementRequest;
  $("placement-report").replaceChildren();
  $("placement-submit").disabled = true;
  placementStatus("Comparing locations with earlier Git revisions…");
  try {
    const report = await api("/api/placement", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ revision: placementBase, proposal: readProposal() }) });
    if (request === placementRequest) renderPlacement(report);
  } catch (error) {
    if (request === placementRequest) placementStatus(error.message, true);
  } finally {
    if (request === placementRequest) $("placement-submit").disabled = false;
  }
});
