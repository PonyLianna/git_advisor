"use strict";

let forecastDraft = null;
let forecastRequest = 0;

function forecastStatus(message, error = false) {
  const status = $("forecast-status");
  status.textContent = message;
  status.classList.toggle("error", error);
}

function invalidateForecast() {
  const predicting = $("forecast-run").disabled;
  forecastRequest += 1;
  $("forecast-run").disabled = false;
  $("forecast-result").hidden = true;
  forecastStatus("");
  if (embeddingData?.prediction || predicting) clearEmbedding("Run a prediction to update the 3D plot.");
}

function openPrediction(draft = null) {
  if (!state.graph) return;
  forecastDraft = draft?.proposal ?? null;
  showEmbedding(true, draft?.scope || ".");
  invalidateForecast();
  const base = $("forecast-base");
  base.replaceChildren(...state.revisions.map(({ sha, subject }) => new Option(`${sha.slice(0, 7)} · ${subject}`, sha)));
  base.value = draft?.revision || state.graph.revision;
  base.disabled = !!forecastDraft;
  $("forecast-fields").hidden = !!forecastDraft;
  $("forecast-intent").required = !forecastDraft;
  $("forecast-plan").hidden = !forecastDraft;
  $("forecast-plan").textContent = forecastDraft?.intent ?? "";
  $("embedding-scope").readOnly = !!forecastDraft;
  $("forecast-train").hidden = !forecastDraft && $("forecast-basis").value === "structure";
  if (forecastDraft) runForecast();
  else {
    loadEmbedding(base.value);
    $("forecast-intent").focus();
  }
}

function forecastInput() {
  return { revision: $("forecast-base").value, scope: $("embedding-scope").value.trim() || "." };
}

function forecastCandidates() {
  const candidates = embeddingData.prediction.candidates;
  const selected = $("forecast-candidate").value;
  return selected === "" ? candidates : [candidates[Number(selected)]];
}

function showForecastMetrics() {
  const prediction = embeddingData?.prediction;
  if (!prediction) return;
  const output = $("forecast-metrics");
  output.replaceChildren();
  const actual = $("forecast-compare").checked ? prediction.next_observed : null;
  const exact = embeddingData.encoder === "exact-structure-v1";
  if (actual) {
    const baseline = element("p", undefined, "field-help forecast-recorded");
    baseline.append(element("strong", `Recorded ${actual.sha.slice(0, 7)}`), document.createTextNode(
      ` · ${actual.subject} · No-change ${exact ? "L2" : "RMSE"} ${coordinateFormat.format(actual.no_change_l2 ?? actual.no_change_rmse)}`));
    output.append(baseline);
  }
  for (const candidate of forecastCandidates()) {
    const result = element("article", undefined, "forecast-result-card");
    result.append(element("h3", candidate.candidate));
    if (candidate.status !== "available") {
      result.append(element("p", candidate.reason, "field-help"));
    } else {
      const metrics = [["Full-vector move", candidate.delta_norm], ["3D move", candidate.projected_delta_norm]];
      if (actual) metrics.push(exact ? ["Forecast L2 error", actual.l2] : ["Forecast RMSE", candidate.actual_rmse]);
      if (actual && exact) {
        metrics.push(["3D L2 error", actual.projected_l2], ["Observed facts", actual.actual_changed], ["Direction matched", actual.matched_direction],
          ["New to history", actual.unseen_actual]);
      }
      const table = element("dl");
      for (const [label, value] of metrics) table.append(element("dt", label), element("dd", coordinateFormat.format(value)));
      result.append(table, element("p", `PC1–PC3  ${candidate.xyz.map((value) => coordinateFormat.format(value)).join(" · ")}`, "forecast-coordinates"));
      if (candidate.attachments?.length) {
        const links = element("details");
        links.append(element("summary", "Inferred links"));
        const list = element("ul");
        for (const link of candidate.attachments) {
          list.append(element("li", `${link.direction} ${link.relation} · ${link.node.path}::${link.node.name}`));
        }
        links.append(list);
        result.append(links);
      }
      if (exact && embeddingData.llm_review.forecast_facts.length) {
        const list = element("ul");
        for (const fact of embeddingData.llm_review.forecast_facts.slice(0, 4)) {
          list.append(element("li", `${fact.value > 0 ? "Add" : "Remove"} · ${fact.fact} · ${Math.round(Math.abs(fact.value) * 100)}%`));
        }
        const facts = element("details");
        facts.append(element("summary", "Forecast graph facts"), list);
        result.append(facts);
      }
    }
    output.append(result);
  }
  const holdout = prediction.holdout;
  if (holdout) {
    output.append(element("p", `Holdout RMSE over ${holdout.samples} commits · forecast ${coordinateFormat.format(holdout.forecast_rmse)}`
      + ` · no change ${coordinateFormat.format(holdout.no_change_rmse)}`, "field-help"));
  }
  drawEmbedding();
}

async function runForecast() {
  const request = ++forecastRequest;
  embeddingRequest += 1;
  $("forecast-run").disabled = true;
  $("forecast-result").hidden = true;
  forecastStatus("Running prediction…");
  clearEmbedding("Preparing the 3D projection…");
  const plan = forecastDraft ? { proposal: forecastDraft } : {
    action: $("forecast-action").value, intent: $("forecast-intent").value, basis: $("forecast-basis").value,
  };
  try {
    const data = await api("/api/forecast-space", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...forecastInput(), ...plan }) });
    if (request !== forecastRequest) return;
    const prediction = data.prediction;
    $("forecast-candidate").replaceChildren(new Option("All candidates", ""),
      ...prediction.candidates.map(({ candidate }, index) => new Option(candidate, index)));
    $("forecast-candidate-field").hidden = prediction.candidates.length < 2;
    $("forecast-compare").checked = true;
    $("forecast-compare-field").hidden = !prediction.next_observed;
    $("forecast-result").hidden = false;
    $("forecast-save-llm").hidden = !data.llm_review;
    applyEmbedding(data, prediction.revision);
    showForecastMetrics();
    const unresolved = prediction.unresolved_dependencies?.length ?? 0;
    forecastStatus(data.llm_review
      ? `${prediction.history_transitions} earlier transitions · ${prediction.references.length} matching references`
      : `Trained through ${prediction.trained_through.slice(0, 7)} · ${prediction.training_samples} transitions`
        + (unresolved ? ` · ${unresolved} unresolved dependencies` : ""));
  } catch (error) {
    if (request === forecastRequest) {
      forecastStatus(error.message, true);
      $("embedding-detail").textContent = "";
      loadEmbedding($("forecast-base").value);
    }
  } finally {
    if (request === forecastRequest) $("forecast-run").disabled = false;
  }
}

async function trainForecast() {
  const train = $("forecast-train");
  train.disabled = true;
  const input = forecastInput();
  try {
    forecastStatus("Training on history available at the selected base…");
    await api("/api/train-predictor", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input) });
    let job = await api("/api/status");
    while (job.kind === "train-predictor" && job.status === "running") {
      await new Promise((resolve) => setTimeout(resolve, 500));
      job = await api("/api/status");
    }
    if (job.kind !== "train-predictor" || job.status !== "ready") throw new Error(job.error || "Training did not finish.");
    if (embeddingDialog.open && !$("forecast-panel").hidden) {
      const current = forecastInput();
      if (current.revision === input.revision && current.scope === input.scope && $("forecast-form").checkValidity()) {
        runForecast();
      } else {
        forecastStatus(`Predictor trained on ${job.evaluation.training_samples} transitions in ${job.scope}.`);
      }
    }
  } catch (error) {
    if (embeddingDialog.open && !$("forecast-panel").hidden) forecastStatus(error.message, true);
  } finally {
    train.disabled = false;
  }
}

$("forecast-toggle").addEventListener("click", () => openPrediction());
$("forecast-form").addEventListener("submit", (event) => { event.preventDefault(); runForecast(); });
for (const id of ["forecast-intent", "forecast-action", "forecast-base", "embedding-scope"]) {
  $(id).addEventListener("input", () => { if (!$("forecast-panel").hidden) invalidateForecast(); });
}
$("forecast-basis").addEventListener("change", () => {
  $("forecast-train").hidden = $("forecast-basis").value === "structure";
  invalidateForecast();
});
$("forecast-base").addEventListener("change", () => loadEmbedding($("forecast-base").value));
$("forecast-train").addEventListener("click", trainForecast);
$("forecast-candidate").addEventListener("change", showForecastMetrics);
$("forecast-compare").addEventListener("change", showForecastMetrics);
function saveForecast(data, name) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  const link = element("a");
  link.href = url;
  link.download = `${name}-${embeddingData.prediction.revision.slice(0, 7)}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("forecast-save").addEventListener("click", () => {
  if (embeddingData?.prediction) saveForecast(embeddingData, "forecast");
});
$("forecast-save-llm").addEventListener("click", () => {
  if (embeddingData?.llm_review) saveForecast(embeddingData.llm_review, "forecast-llm");
});
embeddingDialog.addEventListener("close", () => {
  if (embeddingDialog.open) return;
  invalidateForecast();
  $("embedding-scope").readOnly = false;
});
