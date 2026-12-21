import { api } from "../api/client.js";
import { badge, verdictBanner } from "../components/feedback.js";
import { pathLine } from "../components/data.js";
import { clear, el, setStatus } from "../components/dom.js";

export function initGateFeature(store) {
  const $ = (id) => document.getElementById(id);

  function renderGate(result) {
    const target = $("gate-result");
    clear(target);
    target.append(verdictBanner(result.verdict, `${result.elapsed_ms != null ? `${Number(result.elapsed_ms).toFixed(0)} ms · ` : ""}${(result.reasons || []).length} reason(s)${result.base_sha ? ` · base ${String(result.base_sha).slice(0, 7)}` : ""}`));
    for (const reason of result.reasons || []) {
      target.append(el("div", { class: "card" },
        el("div", { class: "row" }, badge(reason.severity || "warn", String(reason.severity || "").toLowerCase() === "block" ? "danger" : "warn"), el("strong", { text: reason.code || "reason" })),
        el("p", { class: "muted", text: reason.message || "" }),
      ));
    }
    if (result.changed_files?.length) {
      target.append(el("p", { class: "muted", text: `Changed files: ${result.changed_files.join(", ")}` }));
    }
    if (result.risk_axes) {
      const axes = result.risk_axes;
      target.append(el("div", { class: "card" },
        el("h3", { text: "Structural risk axes" }),
        el("p", { class: "mono", text: `overall_risk=${axes.overall_risk ?? "—"} · upstream ${axes.upstream?.file_count ?? 0} files · downstream ${axes.downstream?.file_count ?? 0} files` }),
        el("p", { class: axes.incomplete_walk ? "banner" : "muted", text: axes.incomplete_walk ? "incomplete_walk: yes (risk is a lower bound)" : "incomplete_walk: no (full walk)" }),
      ));
    }
    if (result.breaking_api?.issues?.length) {
      const details = el("details", { class: "card" }, el("summary", { text: `Breaking API changes (${result.breaking_api.issues.length})` }));
      for (const issue of result.breaking_api.issues) {
        details.append(el("div", { class: "muted", text: `${issue.kind || "change"} · ${issue.symbol || ""} (${issue.path || ""})${issue.detail ? ` — ${issue.detail}` : ""}` }));
      }
      target.append(details);
    }
  }

  async function runGate() {
    const mode = $("gate-mode").value;
    const files = $("gate-files").value.split(/[,\n]/).map((item) => item.trim()).filter(Boolean);
    if (mode === "custom" && !files.length) { setStatus($("gate-status"), "Enter changed files for custom mode.", true); return; }
    $("gate-run").disabled = true;
    setStatus($("gate-status"), "Running pre-commit gate…");
    try {
      const body = {
        staged: mode === "staged",
        files: mode === "custom" ? files : [],
        threshold: Math.max(0, Number($("gate-threshold").value) || 10),
        strict_api: $("gate-strict-api").checked,
      };
      const risk = $("gate-risk").value;
      if (risk) body.risk = risk;
      const result = await api.post("/api/gate", body);
      renderGate(result);
      setStatus($("gate-status"), `Verdict: ${String(result.verdict || "").toUpperCase()}`);
    } catch (error) {
      setStatus($("gate-status"), error.message, true);
    } finally {
      $("gate-run").disabled = false;
    }
  }

  function renderTests(result) {
    const target = $("tests-result");
    clear(target);
    const card = el("div", { class: "card" },
      el("h3", { text: `Selected ${result.selected_count ?? 0} / ${result.total_test_files ?? "—"} tests · -${result.suite_reduction_pct ?? 0}%` }),
    );
    const command = Array.isArray(result.recommended_command) ? result.recommended_command.join(" ") : String(result.recommended_command || "");
    if (command) {
      card.append(el("pre", { class: "code", text: command }));
      card.append(el("button", { type: "button", class: "button small", text: "Copy test command", onClick: () => navigator.clipboard.writeText(command) }));
    }
    target.append(card);
    const list = el("div", { class: "result-stack" });
    for (const item of result.selected_tests || []) {
      list.append(el("div", { class: "card" },
        pathLine(item.path),
        el("div", { class: "muted", text: [...(item.reasons || []), `score ${Number(item.score || 0).toFixed(2)}`].join(" · ") }),
      ));
    }
    target.append(list);
  }

  async function runTests() {
    const files = $("tests-files").value.split(/[,\n]/).map((item) => item.trim()).filter(Boolean);
    const symbols = $("tests-symbols").value.split(/[,\n]/).map((item) => item.trim()).filter(Boolean);
    const candidate = $("tests-candidate").value.trim();
    if (!files.length && !symbols.length && !candidate) {
      setStatus($("tests-status"), "Enter touched files, symbols, or a candidate ID.", true);
      return;
    }
    $("tests-run").disabled = true;
    setStatus($("tests-status"), "Selecting minimal regression tests…");
    try {
      const result = await api.post("/api/select-tests", {
        touched_files: files, touched_symbols: symbols, candidate_id: candidate || null,
        limit: Math.max(1, Math.min(50, Number($("tests-limit").value) || 5)),
      });
      renderTests(result);
      setStatus($("tests-status"), `Selected ${result.selected_count ?? 0} test file(s).`);
    } catch (error) {
      setStatus($("tests-status"), error.message, true);
    } finally {
      $("tests-run").disabled = false;
    }
  }

  $("gate-run")?.addEventListener("click", runGate);
  $("tests-run")?.addEventListener("click", runTests);
  return { runGate, runTests };
}
