"use strict";

// Corpus & Setup tab: census roles/languages/excludes, SCIP hints, MCP config preview.
const corpusState = { report: null, setup: null };
const mcpClients = ["antigravity", "codex", "cursor", "hermes"];

function corpusEl(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

function corpusStatus(message, error = false) {
  const target = $("corpus-status");
  if (!target) return;
  target.textContent = message;
  target.classList.toggle("error", error);
}

function roleBar(roles) {
  const order = ["code", "test", "fixture", "generated"];
  const bar = corpusEl("div", undefined, "role-bar");
  for (const key of order) {
    const row = corpusEl("div", undefined, `role-row role-${key}`);
    const count = Number(roles?.[key] || 0);
    const meter = corpusEl("progress", undefined, "role-progress");
    meter.max = Math.max(1, ...order.map((item) => Number(roles?.[item] || 0)));
    meter.value = count;
    row.append(corpusEl("span", key, "role-label"), meter, corpusEl("span", count, "role-count"));
    bar.append(row);
  }
  return bar;
}

function corpusTable(languages) {
  const table = corpusEl("table", undefined, "data-table");
  const head = corpusEl("thead");
  const hr = corpusEl("tr");
  for (const label of ["Language", "Files"]) hr.append(corpusEl("th", label));
  head.append(hr);
  table.append(head);
  const body = corpusEl("tbody");
  for (const [language, count] of Object.entries(languages || {}).slice(0, 20)) {
    const row = corpusEl("tr");
    row.append(corpusEl("td", language), corpusEl("td", count));
    body.append(row);
  }
  table.append(body);
  return table;
}

function scipHintsCard(hints) {
  const card = corpusEl("section", undefined, "metric-card");
  card.append(corpusEl("h3", "SCIP hints"));
  const entries = Object.entries(hints || {});
  if (!entries.length) {
    card.append(corpusEl("p", "No known SCIP indexer for the dominant languages.", "muted"));
    return card;
  }
  for (const [language, tool] of entries) {
    const row = corpusEl("div", undefined, "scip-hint");
    row.append(corpusEl("strong", `${language}: ${tool}`));
    const command = corpusEl("code", `${tool} index . --output index.scip`, "code-line");
    row.append(command);
    const load = corpusEl("code", `git-advisor --db repo.sqlite index . --scip index.scip`, "code-line");
    row.append(load);
    card.append(row);
  }
  return card;
}

function excludesCard(report) {
  const card = corpusEl("section", undefined, "metric-card");
  card.append(corpusEl("h3", "Recommended excludes"));
  const recommended = report.recommended_excludes || [];
  const optional = report.optional_generated_excludes || [];
  const list = corpusEl("ul", undefined, "exclude-list");
  for (const item of recommended) list.append(corpusEl("li", `fixture: ${item}`));
  for (const item of optional) list.append(corpusEl("li", `generated (optional): ${item}`));
  if (!list.children.length) list.append(corpusEl("li", "No exclusions recommended.", "muted"));
  card.append(list);
  const preview = corpusEl("pre", JSON.stringify({ exclude: [...recommended, ...optional] }, null, 2), "code-preview");
  card.append(preview);
  const apply = corpusEl("button", "Apply .git-advisor.json", "button small");
  apply.type = "button";
  apply.disabled = !report.apply_allowed;
  apply.addEventListener("click", async () => {
    try {
      const result = await postAdvisor("/api/exclude", { exclude: [...recommended, ...optional], dry_run: false });
      corpusStatus(`Wrote ${result.path} (${result.exclude?.length || 0} patterns).`);
    } catch (error) { corpusStatus(error.message, true); }
  });
  if (!report.apply_allowed) card.append(corpusEl("p", "Read-only viewer: applying config is disabled.", "muted"));
  card.append(apply);
  if (report.config_exists) card.append(corpusEl("p", `Current config: ${JSON.stringify(report.config || {})}`, "muted"));
  return card;
}

function renderCensus(report) {
  const target = $("corpus-result");
  target.replaceChildren();
  const summary = corpusEl("section", undefined, "metric-card");
  summary.append(corpusEl("h3", `${report.files ?? 0} tracked files · revision ${String(report.revision || "").slice(0, 12)}`));
  summary.append(roleBar(report.roles));
  const rolesLine = corpusEl("p", Object.entries(report.roles || {}).map(([key, value]) => `${key}: ${value}`).join(" · "), "mono");
  summary.append(rolesLine);
  target.append(summary);
  const grid = corpusEl("div", undefined, "card-grid");
  const langCard = corpusEl("section", undefined, "metric-card");
  langCard.append(corpusEl("h3", "Languages"));
  langCard.append(corpusTable(report.languages));
  grid.append(langCard);
  grid.append(scipHintsCard(report.scip_hints));
  target.append(grid);
  target.append(excludesCard(report));
}

async function corpusLoad() {
  $("corpus-run").disabled = true;
  corpusStatus("Scanning repository corpus…");
  try {
    const report = await api("/api/census");
    corpusState.report = report;
    renderCensus(report);
    corpusStatus(`Census ready: ${report.files ?? 0} files.`);
  } catch (error) {
    corpusStatus(error.message, true);
  } finally {
    $("corpus-run").disabled = false;
  }
}

function mcpSetupText() {
  const client = $("mcp-client").value;
  const preset = $("mcp-preset").value;
  const presetArg = preset === "full" ? "" : ` --preset ${preset}`;
  const instalCmd = `git-advisor install --target ${client} --preset ${preset}`;
  let snippet;
  if (client === "codex") {
    snippet = `[mcp_servers.git_advisor]\\ncommand = "python"\\nargs = ["-m", "git_advisor", "mcp-serve"${preset === "full" ? "" : `, "--preset", "${preset}"`}]`;
  } else if (client === "hermes") {
    snippet = `mcp_servers:\\n  git_advisor:\\n    command: "python"\\n    args:\\n      - "-m"\\n      - "git_advisor"\\n      - "mcp-serve"${preset === "full" ? "" : `\\n      - "--preset"\\n      - "${preset}"`}`;
  } else {
    snippet = JSON.stringify({ mcpServers: { git_advisor: { command: "python", args: ["-m", "git_advisor", "mcp-serve", ...(preset === "full" ? [] : ["--preset", preset])] } } }, null, 2);
  }
  return { client, preset, command: instalCmd, snippet, text: `${instalCmd}\n\n${snippet}` };
}

function renderMcpSetup() {
  const setup = mcpSetupText();
  corpusState.setup = setup;
  $("mcp-output").textContent = `CLI:\n${setup.command}\n\nConfig:\n${setup.snippet}`;
}

document.addEventListener("DOMContentLoaded", () => {
  $("corpus-run")?.addEventListener("click", corpusLoad);
  $("mcp-generate")?.addEventListener("click", renderMcpSetup);
  $("mcp-client")?.addEventListener("change", renderMcpSetup);
  $("mcp-preset")?.addEventListener("change", renderMcpSetup);
  $("mcp-copy")?.addEventListener("click", async () => {
    if (!corpusState.setup) renderMcpSetup();
    try {
      await navigator.clipboard.writeText(corpusState.setup?.text || "");
      corpusStatus("Copied MCP setup.");
    } catch (error) { corpusStatus(`Copy failed: ${error.message}`, true); }
  });
  renderMcpSetup();
});
