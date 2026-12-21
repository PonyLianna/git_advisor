import { api } from "../api/client.js";
import { badge } from "../components/feedback.js";
import { barChart, newCanvas } from "../components/data.js";
import { clear, el, setStatus } from "../components/dom.js";

export function initCorpusFeature(store) {
  const $ = (id) => document.getElementById(id);
  let lastReport = null;

  function mcpSetupText() {
    const client = $("mcp-client").value;
    const preset = $("mcp-preset").value;
    const presetFlag = preset === "full" ? [] : ["--preset", preset];
    const base = ["-m", "git_advisor", "mcp-serve", ...presetFlag];
    const command = `git-advisor install --target ${client} --preset ${preset}`;
    let snippet;
    if (client === "codex") {
      snippet = `[mcp_servers.git_advisor]\ncommand = "python"\nargs = ${JSON.stringify(base)}`;
    } else if (client === "hermes") {
      snippet = `mcp_servers:\n  git_advisor:\n    command: "python"\n    args:\n${base.map((arg) => `      - "${arg}"`).join("\n")}`;
    } else {
      snippet = JSON.stringify({ mcpServers: { git_advisor: { command: "python", args: base } } }, null, 2);
    }
    return { command, snippet, text: `CLI:\n${command}\n\nConfig:\n${snippet}` };
  }

  function showSetup() {
    $("mcp-output").textContent = mcpSetupText().text;
  }

  async function runCensus() {
    $("corpus-run").disabled = true;
    setStatus($("corpus-status"), "Scanning repository corpus…");
    try {
      const report = await api.get("/api/census");
      lastReport = report;
      const result = $("corpus-result");
      clear(result);
      for (const key of ["code", "test", "fixture", "generated"]) {
        result.append(el("div", { class: "metric" },
          el("span", { class: "muted", text: `${key} files` }),
          el("strong", { text: String(report.roles?.[key] ?? 0) }),
        ));
      }
      result.append(el("div", { class: "metric" },
        el("span", { class: "muted", text: "Total tracked files" }),
        el("strong", { text: String(report.files ?? 0) }),
      ));
      const languages = Object.entries(report.languages || {}).slice(0, 12);
      barChart($("corpus-chart"), languages.map(([name]) => name), languages.map(([, count]) => count), { horizontal: true, title: "Files by language" });
      result.append(el("div", { class: "card", style: "grid-column:1/-1" },
        el("h3", { text: "Recommended excludes" }),
        el("pre", { class: "code", text: JSON.stringify({ exclude: [...(report.recommended_excludes || []), ...(report.optional_generated_excludes || [])] }, null, 2) }),
        el("div", { class: "row" },
          badge(`config: ${report.config_exists ? "present" : "absent"}`, "muted"),
          ...((report.scip_hints || {}) && Object.entries(report.scip_hints || {}).map(([lang, tool]) => badge(`${lang}: ${tool}`, "info"))),
        ),
      ));
      setStatus($("corpus-status"), `Census ready: ${report.files ?? 0} files.`);
    } catch (error) {
      setStatus($("corpus-status"), error.message, true);
    } finally {
      $("corpus-run").disabled = false;
    }
  }

  $("corpus-run")?.addEventListener("click", runCensus);
  $("mcp-generate")?.addEventListener("click", showSetup);
  $("mcp-client")?.addEventListener("change", showSetup);
  $("mcp-preset")?.addEventListener("change", showSetup);
  $("mcp-copy")?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(mcpSetupText().text);
      setStatus($("corpus-status"), "Copied MCP setup.");
    } catch (error) {
      setStatus($("corpus-status"), `Copy failed: ${error.message}`, true);
    }
  });
  showSetup();
  return { runCensus };
}
