"use strict";

// Advise & Impact tab: request, envelope, blast radius bar, ranked files, snippets, dynamic boundaries.
const adviseState = { packet: null, request: 0 };

function adviseEl(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

function adviseStatus(message, error = false) {
  const target = $("advise-status");
  if (!target) return;
  target.textContent = message;
  target.classList.toggle("error", error);
}

function advisePayload() {
  const intent = $("advise-intent").value.trim();
  if (!intent) throw new Error("Describe the planned change or issue first.");
  const snippets = $("advise-snippets").checked;
  return {
    intent,
    scope: $("advise-scope").value.trim() || ".",
    top_k: Math.max(1, Math.min(20, Number($("advise-top").value) || 5)),
    llm_context: false,
    include_snippets: snippets,
    max_tokens: Math.max(500, Math.min(4000, Number($("advise-max-tokens").value) || 18000)),
  };
}

async function postAdvisor(path, body) {
  return api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

function adviseFactorList(factors) {
  const list = adviseEl("ul", undefined, "factor-list");
  for (const factor of (factors || [])) {
    const impact = factor.impact === "negative" ? "neg" : factor.impact === "positive" ? "pos" : "neutral";
    list.append(adviseEl("li", `${factor.factor}: ${factor.status} (${impact})`, `factor-${impact}`));
  }
  return list;
}

function adviseTierBadge(envelope) {
  const tier = (envelope?.confidence_tier || "low").toLowerCase();
  const wrap = adviseEl("details", undefined, "tier-details");
  wrap.append(adviseEl("summary", `Confidence: ${tier.toUpperCase()}`, `badge tier-${tier}`));
  wrap.append(adviseFactorList(envelope?.confidence_factors));
  return wrap;
}

function adviseBlastBar(blast) {
  const box = adviseEl("section", undefined, "metric-card");
  const interval = Array.isArray(blast?.size_interval) ? blast.size_interval : [null, null];
  const point = blast?.size_point_estimate;
  const move = blast?.movement_probability;
  box.append(adviseEl("h3", "Blast Radius 90% CI"));
  const line = adviseEl("p", `[${interval[0] ?? "—"} — ${point ?? "—"} — ${interval[1] ?? "—"}] · P(move) ${move == null ? "—" : Number(move).toFixed(2)}`, "mono");
  box.append(line);
  const bar = adviseEl("progress", undefined, "ci-progress");
  bar.max = 100;
  const high = Number(interval[1]), pt = Number(point);
  bar.value = Number.isFinite(high) && high > 0 && Number.isFinite(pt) ? Math.max(0, Math.min(100, pt / high * 100)) : 0;
  if (Number.isFinite(high)) bar.title = `90% CI high ${high}`;
  box.append(bar);
  return box;
}

function adviseRiskCard(risk) {
  const level = (risk?.level || "unknown").toLowerCase();
  const box = adviseEl("section", undefined, `metric-card risk-${level}`);
  box.append(adviseEl("h3", `Problem risk: ${level}`));
  const regime = risk?.shift_regime || "unknown";
  const prob = risk?.estimated_problem_probability;
  box.append(adviseEl("p", `shift_regime: ${regime}${prob == null ? "" : ` · p=${Number(prob).toFixed(2)}`}`, "muted"));
  return box;
}

function adviseSelectOnGraph(item) {
  const graph = state.graph;
  if (!graph) return;
  const node = [...state.nodes.values()].find((candidate) => candidate.path === item.path && (candidate.kind === "file" || candidate.kind === "module"))
    || [...state.nodes.values()].find((candidate) => candidate.path === item.path);
  const witness = item.witness_path || [];
  if (!node && !witness.length) return;
  if (node) selectNode(node.id, true);
  if (window.viewerOverlay) {
    window.viewerOverlay("witness", { path: item.path, witness_path: witness, step: 0 });
  }
}

function adviseFileList(packet) {
  const list = adviseEl("ol", undefined, "result-list");
  for (const item of (packet?.impact?.files || [])) {
    const row = adviseEl("li", undefined, "result-item");
    const button = adviseEl("button", undefined, "result-button");
    button.type = "button";
    const title = `${item.path} — p=${Number(item.probability || 0).toFixed(2)}`;
    button.append(adviseEl("strong", title));
    const why = (item.sources || []).join(", ");
    button.append(adviseEl("small", `sources: ${why || "—"} · symbols: ${(item.matched_symbols || []).join(", ") || "—"}`));
    button.addEventListener("click", () => adviseSelectOnGraph(item));
    row.append(button);
    list.append(row);
  }
  return list;
}

function adviseDynamicWarnings(packet) {
  const rows = packet?.coverage?.dynamic_boundaries || [];
  if (!rows.length) return null;
  const card = adviseEl("details", undefined, "metric-card");
  card.append(adviseEl("summary", `Dynamic boundaries (${rows.length})`));
  const list = adviseEl("ul");
  for (const item of rows) {
    const li = adviseEl("li", `${item.kind} ${item.key || ""} @ ${item.path}:${item.line}`);
    list.append(li);
  }
  card.append(list);
  return card;
}

function adviseSnippets(packet) {
  const snippets = packet?.snippets || packet?.llm_context?.snippets || [];
  if (!snippets.length) return null;
  const card = adviseEl("section", undefined, "metric-card");
  card.append(adviseEl("h3", "Code snippets"));
  for (const snippet of snippets) {
    const detail = adviseEl("details", undefined, "snippet-block");
    detail.append(adviseEl("summary", snippet.path));
    const lines = adviseEl("pre", snippet.text, "code-preview");
    detail.append(lines);
    card.append(detail);
  }
  return card;
}

function renderAdvise(packet) {
  const target = $("advise-result");
  target.replaceChildren();
  const envelope = packet.envelope || {};
  const summary = adviseEl("section", undefined, "metric-card");
  summary.append(adviseTierBadge(envelope));
  if (packet.freshness && Object.keys(packet.freshness).length) {
    summary.append(adviseEl("p", `Freshness: ${JSON.stringify(packet.freshness)}`, "muted"));
  }
  target.append(summary);
  target.append(adviseEl("h3", "Ranked impacted files"));
  target.append(adviseFileList(packet));
  target.append(adviseEl("div", undefined, "card-grid"));
  const cards = target.querySelector(".card-grid");
  cards.append(adviseBlastBar(packet.blast_radius));
  cards.append(adviseRiskCard(packet.problem_risk));
  const dyn = adviseDynamicWarnings(packet);
  if (dyn) target.append(dyn);
  const snippets = adviseSnippets(packet);
  if (snippets) target.append(snippets);
  $("copy-llm-context").disabled = false;
}

async function runAdvise(event) {
  if (event) event.preventDefault();
  let payload;
  try { payload = advisePayload(); } catch (error) { adviseStatus(error.message, true); return; }
  const token = ++adviseState.request;
  $("advise-run").disabled = true;
  adviseStatus("Computing impact forecast…");
  try {
    const packet = await postAdvisor("/api/advise", payload);
    if (token !== adviseState.request) return;
    adviseState.packet = packet;
    renderAdvise(packet);
    adviseStatus(`Done: ${packet.impact?.files?.length || 0} ranked files.`);
  } catch (error) {
    if (token === adviseState.request) adviseStatus(error.message, true);
  } finally {
    if (token === adviseState.request) $("advise-run").disabled = false;
  }
}

function addFilterToken(token) {
  const field = $("advise-intent");
  if (!field) return;
  const value = field.value.trimEnd();
  field.value = value ? `${value} ${token}` : token;
  field.focus();
}

document.addEventListener("DOMContentLoaded", () => {
  $("advise-form")?.addEventListener("submit", runAdvise);
  for (const chip of document.querySelectorAll(".chip[data-filter]")) {
    chip.addEventListener("click", () => addFilterToken(chip.dataset.filter || ""));
  }
  $("advise-max-tokens")?.addEventListener("input", (event) => {
    const out = $("advise-max-tokens-out");
    if (out) out.textContent = event.target.value;
  });
  $("copy-llm-context")?.addEventListener("click", async () => {
    if (!adviseState.packet) return;
    const text = JSON.stringify(adviseState.packet.envelope ? {
      schema: "llm-advisory-context-v1",
      base: (adviseState.packet.base_sha || "").slice(0, 12),
      intent: adviseState.packet.intent,
      confidence_tier: adviseState.packet.envelope?.confidence_tier,
      files: (adviseState.packet.impact?.files || []).map((item) => ({
        path: item.path, p: item.probability, why: item.sources, syms: item.matched_symbols || [],
        path_chain: item.witness_path || [],
      })),
      blast: adviseState.packet.blast_radius,
      risk: adviseState.packet.problem_risk,
      snippets: adviseState.packet.snippets || [],
    } : adviseState.packet, null, 2);
    try {
      await navigator.clipboard.writeText(text);
      adviseStatus("Copied LLM context to clipboard.");
    } catch (error) { adviseStatus(`Copy failed: ${error.message}`, true); }
  });
});
