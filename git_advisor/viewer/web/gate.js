"use strict";

// Pre-Commit Gate & Tests tab: gate verdict, reason cards, risk axes, smart test selector.
const gateState = { gate: null, tests: null };

function gateEl(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

function gateStatus(targetId, message, error = false) {
  const target = $(targetId);
  if (!target) return;
  target.textContent = message;
  target.classList.toggle("error", error);
}

function gateReasonCard(reason) {
  const card = gateEl("article", undefined, `metric-card reason-${String(reason.severity || "warn").toLowerCase()}`);
  card.append(gateEl("strong", `${reason.code || "reason"} · ${reason.severity || ""}`));
  card.append(gateEl("p", reason.message || ""));
  return card;
}

function prettyVerdict(verdict) {
  return String(verdict || "UNKNOWN").toUpperCase();
}

function renderGateResult(result) {
  const target = $("gate-result");
  target.replaceChildren();
  const verdict = prettyVerdict(result.verdict);
  const banner = gateEl("section", undefined, `verdict-banner verdict-${verdict.toLowerCase()}`);
  banner.append(gateEl("h2", verdict));
  const elapsed = result.elapsed_ms != null ? `${Number(result.elapsed_ms).toFixed(0)} ms` : "";
  banner.append(gateEl("p", `${elapsed}${result.base_sha ? ` · base ${String(result.base_sha).slice(0, 7)}` : ""}`, "mono"));
  target.append(banner);
  if (result.reasons?.length) {
    const header = gateEl("h3", `Reasons (${result.reasons.length})`);
    target.append(header);
    for (const reason of result.reasons) target.append(gateReasonCard(reason));
  } else {
    target.append(gateEl("p", "No gate reasons reported.", "muted"));
  }
  const changing = result.changed_files || [];
  if (changing.length) target.append(gateEl("p", `Changed files: ${changing.join(", ")}`, "muted"));
  const axes = result.risk_axes;
  if (axes) {
    const card = gateEl("section", undefined, "metric-card");
    card.append(gateEl("h3", "Structural risk axes"));
    card.append(gateEl("p", `overall_risk=${axes.overall_risk ?? "—"} · upstream ${axes.upstream?.file_count ?? 0} files · downstream ${axes.downstream?.file_count ?? 0} files`, "mono"));
    card.append(gateEl("p", `incomplete_walk: ${axes.incomplete_walk ? "true (risk is a lower bound)" : "false"}`, axes.incomplete_walk ? "warning" : "muted"));
    if (axes.unused_axes?.length) card.append(gateEl("p", `unused_axes: ${JSON.stringify(axes.unused_axes)}`, "warning"));
    if (axes.upstream?.affected_files?.length) card.append(gateEl("p", `upstream: ${axes.upstream.affected_files.join(", ")}`, "muted"));
    if (axes.downstream?.affected_files?.length) card.append(gateEl("p", `downstream: ${axes.downstream.affected_files.join(", ")}`, "muted"));
    target.append(card);
  }
  const breaking = result.breaking_api;
  if (breaking && (breaking.total || breaking.issues?.length || Object.keys(breaking).length)) {
    const card = gateEl("details", undefined, "metric-card");
    card.append(gateEl("summary", "Breaking API"));
    card.append(gateEl("pre", JSON.stringify(breaking, null, 2), "code-preview"));
    target.append(card);
  }
  if (result.new_cycles?.length) {
    const card = gateEl("details", undefined, "metric-card");
    card.append(gateEl("summary", `New cycles (${result.new_cycles.length})`));
    card.append(gateEl("pre", JSON.stringify(result.new_cycles, null, 2), "code-preview"));
    target.append(card);
  }
  if (result.blast_radius) {
    target.append(gateEl("p", `Blast radius: ${result.blast_radius.count ?? result.blast_radius.affected_files?.length ?? 0} affected file(s) / threshold ${result.blast_radius.threshold ?? 10}`, "muted"));
  }
}

async function gateRun() {
  const mode = $("gate-mode").value;
  const files = $("gate-files").value.split(/[,\n]/).map((part) => part.trim()).filter(Boolean);
  if (mode === "custom" && !files.length) { gateStatus("gate-status", "Enter at least one changed file path for custom mode.", true); return; }
  $("gate-run").disabled = true;
  gateStatus("gate-status", "Running pre-commit gate…");
  try {
    const body = {
      staged: mode === "staged",
      files: mode === "custom" ? files : mode === "worktree" ? [] : [],
      threshold: Math.max(0, Number($("gate-threshold").value) || 10),
      strict_api: $("gate-strict-api").checked,
    };
    if (mode === "worktree") { body.staged = false; body.files = []; }
    const risk = $("gate-risk").value;
    if (risk) body.risk = risk;
    const result = await postAdvisor("/api/gate", body);
    gateState.gate = result;
    renderGateResult(result);
    gateStatus("gate-status", `Verdict: ${prettyVerdict(result.verdict)}`);
  } catch (error) {
    gateStatus("gate-status", error.message, true);
  } finally {
    $("gate-run").disabled = false;
  }
}

function renderTestsResult(result) {
  const target = $("tests-result");
  target.replaceChildren();
  const card = gateEl("section", undefined, "metric-card");
  card.append(gateEl("h3", `Selected ${result.selected_count ?? 0} / ${result.total_test_files ?? "—"} tests · -${result.suite_reduction_pct ?? 0}%`));
  const command = Array.isArray(result.recommended_command) ? result.recommended_command.join(" ") : String(result.recommended_command || "");
  if (command) {
    const pre = gateEl("pre", command, "code-preview");
    card.append(pre);
    const copy = gateEl("button", "Copy test command", "button small");
    copy.type = "button";
    copy.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(command); gateStatus("tests-status", "Copied test command."); }
      catch (error) { gateStatus("tests-status", `Copy failed: ${error.message}`, true); }
    });
    card.append(copy);
  }
  target.append(card);
  const list = gateEl("ol", undefined, "result-list");
  for (const item of (result.selected_tests || [])) {
    const row = gateEl("li", undefined, "result-item");
    row.append(gateEl("strong", `${item.path} — score ${item.score}`));
    const reasons = (item.reasons || []).join(", ");
    row.append(gateEl("small", `why: ${reasons || "—"} · signals ${JSON.stringify(item.signals || {})}`));
    list.append(row);
  }
  target.append(list);
}

async function testsRun() {
  const files = $("tests-files").value.split(/[,\n]/).map((part) => part.trim()).filter(Boolean);
  const symbols = $("tests-symbols").value.split(/[,\n]/).map((part) => part.trim()).filter(Boolean);
  const candidate = $("tests-candidate").value.trim();
  if (!files.length && !symbols.length && !candidate) {
    gateStatus("tests-status", "Enter touched files, symbols, or a candidate ID.", true);
    return;
  }
  $("tests-run").disabled = true;
  gateStatus("tests-status", "Selecting minimal regression tests…");
  try {
    const body = {
      touched_files: files,
      touched_symbols: symbols,
      candidate_id: candidate || null,
      limit: Math.max(1, Math.min(50, Number($("tests-limit").value) || 5)),
    };
    const result = await postAdvisor("/api/select-tests", body);
    gateState.tests = result;
    renderTestsResult(result);
    gateStatus("tests-status", `Selected ${result.selected_count ?? 0} test files.`);
  } catch (error) {
    gateStatus("tests-status", error.message, true);
  } finally {
    $("tests-run").disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $("gate-run")?.addEventListener("click", gateRun);
  $("tests-run")?.addEventListener("click", testsRun);
});
