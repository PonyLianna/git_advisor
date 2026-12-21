"use strict";

// Audit & Refactor tab: optimize-structure candidates, filters, sandbox verification.
const auditState = { report: null, activeKind: "all", busy: false };

function auditStatus(message, error = false) {
  const target = $("audit-status");
  if (!target) return;
  target.textContent = message;
  target.classList.toggle("error", error);
}

function auditCandidates() {
  const rows = auditState.report?.candidates || [];
  return auditState.activeKind === "all" ? rows : rows.filter((row) => row.kind === auditState.activeKind);
}

function auditDeltaText(delta) {
  if (!delta) return "";
  const items = ["loc", "nodes", "edges", "new_import_cycles"];
  return items.filter((key) => delta[key] !== undefined).map((key) => `${key}: ${delta[key] >= 0 ? "+" : ""}${delta[key]}`).join(" · ");
}

function auditShowVerdict(result) {
  const card = auditEl("section", undefined, "metric-card");
  const verdict = result.verdict || "UNKNOWN";
  card.append(auditEl("h3", verdict, `badge verdict-${verdict.toLowerCase()}`));
  card.append(auditEl("p", result.reason || "", "muted"));
  if (result.graph_delta) card.append(auditEl("p", auditDeltaText(result.graph_delta), "mono"));
  const tests = result.test_selection || result.baseline_tests;
  if (tests) card.append(auditEl("p", `Tests: ${JSON.stringify(tests.selected_tests || tests.summary || tests)}`, "muted"));
  if (result.breaking_api && (result.breaking_api.issues || result.breaking_api.count)) {
    card.append(auditEl("p", `Breaking API: ${JSON.stringify(result.breaking_api)}`, "muted"));
  }
  return card;
}

function auditEl(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

function auditHighlight(candidate) {
  if (!window.viewerOverlay) return;
  const paths = candidate.details?.touched_files || [];
  window.viewerOverlay("audit", { candidate, paths });
}

async function auditVerify(candidate, strictApi = false) {
  if (auditState.busy) return;
  auditState.busy = true;
  const status = $("audit-status");
  auditStatus(`Verifying ${candidate.id} in isolated sandbox…`);
  try {
    const initial = await postAdvisor("/api/verify-refactor", {
      candidate_id: candidate.id,
      scope: $("audit-scope").value.trim() || ".",
      strict_api: Boolean(strictApi),
      async: true,
    });
    if (initial.status !== "running") throw new Error("The verifier did not start.");
    let job = initial;
    for (let i = 0; i < 240; i += 1) {
      await new Promise((resolve) => setTimeout(resolve, 500));
      job = await api("/api/status");
      if (job.status !== "running") break;
    }
    if (job.status === "running") throw new Error("Verification is still running; poll /api/status for the result.");
    if (job.status === "failed") throw new Error(job.error || "Verification failed.");
    const result = job.result || {};
    const holder = $("audit-verify-result");
    if (holder) holder.replaceChildren(auditShowVerdict(result));
    auditStatus(`${candidate.id}: ${result.verdict || "done"}`);
  } catch (error) {
    auditStatus(error.message, true);
  } finally {
    auditState.busy = false;
  }
}

function auditRenderSummary() {
  const target = $("audit-summary");
  target.replaceChildren();
  const report = auditState.report;
  if (!report) return;
  const counts = {};
  for (const row of report.candidates || []) counts[row.kind] = (counts[row.kind] || 0) + 1;
  const card = auditEl("section", undefined, "metric-card");
  card.append(auditEl("h3", "Summary"));
  card.append(auditEl("p", `${report.candidates?.length || 0} candidates · ` +
    JSON.stringify(report.summary || counts), "mono"));
  if (report.analysis_mode) card.append(auditEl("p", `Analysis mode: ${report.analysis_mode}`, "muted"));
  if (report.envelope?.confidence_tier) card.append(auditEl("p", `Confidence: ${report.envelope.confidence_tier}`, "muted"));
  target.append(card);
}

function auditRenderCandidates() {
  const target = $("audit-candidates");
  target.replaceChildren();
  const rows = auditCandidates();
  if (!rows.length) {
    target.append(auditEl("p", "No candidates match this filter.", "muted"));
    return;
  }
  for (const candidate of rows) {
    const card = auditEl("article", undefined, "metric-card candidate-card");
    const row = auditEl("div", undefined, "candidate-head");
    const button = auditEl("button", undefined, "result-button");
    button.type = "button";
    button.append(auditEl("strong", `${candidate.id} · ${candidate.kind}`));
    button.append(auditEl("small", candidate.gain_summary || candidate.intent || ""));
    button.addEventListener("click", () => auditHighlight(candidate));
    row.append(button);
    const verify = auditEl("button", "Verify in Sandbox", "button small");
    verify.type = "button";
    let strictBox = null;
    verify.addEventListener("click", () => auditVerify(candidate, Boolean(strictBox?.checked)));
    row.append(verify);
    card.append(row);
    const outcome = candidate.predicted_outcome || {};
    card.append(auditEl("p", `risk ${outcome.problem_risk ?? "—"} · benefit ${outcome.structural_benefit ?? "—"} · utility ${outcome.net_utility ?? "—"} · churn ${outcome.caller_churn_files ?? "—"}`, "mono"));
    const files = candidate.details?.touched_files || [];
    if (files.length) card.append(auditEl("p", files.join(", "), "muted"));
    const check = auditEl("label", undefined, "toggle");
    const checkbox = auditEl("input");
    checkbox.type = "checkbox";
    checkbox.className = "audit-strict-api";
    strictBox = checkbox;
    check.append(checkbox, document.createTextNode(" Strict API"));
    card.append(check);
    target.append(card);
  }
  const holder = auditEl("div");
  holder.id = "audit-verify-result";
  target.prepend(holder);
}

async function auditRun(event) {
  if (event) event.preventDefault();
  const token = Date.now();
  auditState.request = token;
  $("audit-run").disabled = true;
  auditStatus("Running optimize-structure…");
  try {
    const report = await postAdvisor("/api/optimize-structure", {
      scope: $("audit-scope").value.trim() || ".",
      limit: Math.max(1, Math.min(30, Number($("audit-limit").value) || 10)),
    });
    if (auditState.request !== token) return;
    auditState.report = report;
    auditRenderSummary();
    auditRenderCandidates();
    $("audit-export").disabled = false;
    auditStatus(`Done: ${report.candidates?.length || 0} candidates.`);
  } catch (error) {
    auditStatus(error.message, true);
  } finally {
    $("audit-run").disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $("audit-run")?.addEventListener("click", auditRun);
  $("audit-export")?.addEventListener("click", () => {
    if (!auditState.report) return;
    const blob = new Blob([JSON.stringify(auditState.report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "structure-audit.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  for (const chip of document.querySelectorAll(".filter-chip")) {
    chip.addEventListener("click", () => {
      auditState.activeKind = chip.dataset.kind || "all";
      for (const other of document.querySelectorAll(".filter-chip")) other.classList.toggle("active", other === chip);
      auditRenderCandidates();
    });
  }
});
