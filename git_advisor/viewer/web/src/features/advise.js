import { api } from "../api/client.js";
import { badge, copyButton, metricCard, statusLine } from "../components/feedback.js";
import { barChart, chartBox, newCanvas, pathLine, rangeChart } from "../components/data.js";
import { clear, el, middleTruncate, pct, setStatus } from "../components/dom.js";

export function initAdviseFeature(store, { onSelectNode } = {}) {
  const $ = (id) => document.getElementById(id);
  let lastPacket = null;

  $("advise-max-tokens")?.addEventListener("input", (event) => {
    $("advise-max-tokens-out").textContent = event.target.value;
  });
  $("advise-snippets")?.addEventListener("change", (event) => {
    $("advise-max-tokens").disabled = !event.target.checked;
    $("advise-budget-wrap").style.opacity = event.target.checked ? "1" : "0.55";
  });
  $("advise-snippets").checked = false;
  if ($("advise-max-tokens")) $("advise-max-tokens").disabled = true;

  function renderPacket(packet) {
    const target = $("advise-result");
    clear(target);
    const envelope = packet.envelope || {};
    const blast = packet.blast_radius || {};
    const risk = packet.problem_risk || {};
    const files = packet.impact?.files || [];
    target.append(
      el("div", { class: "toolbar" },
        badge(`confidence: ${envelope.confidence_tier || "—"}`, envelope.confidence_tier === "high" ? "ok" : envelope.confidence_tier === "low" || envelope.confidence_tier === "speculative" ? "warn" : "info"),
        badge(`ranker: ${packet.impact?.ranker_mode || "—"}`, "muted"),
        envelope.freshness ? badge("index stale", "warn") : badge("fresh", "ok"),
      ),
    );
    if (envelope.freshness) {
      target.append(el("div", { class: "banner", text: `Index may be outdated: ${JSON.stringify(envelope.freshness)}. Use Re-index for latest state.` }));
    }
    target.append(el("div", { class: "metric-grid" },
      metricCard("Grounding", String(packet.grounding?.confidence || "—"), `${packet.grounding?.candidate_pool_size ?? 0} candidates`),
      metricCard("Estimated changed items", String(blast.size_point_estimate ?? "—"), `90% range ${(blast.size_interval || []).join("–") || "—"}`),
      metricCard("Movement probability", pct(blast.movement_probability), blast.status || ""),
      metricCard("Problem risk", String(risk.level || "—"), pct(risk.estimated_problem_probability)),
    ));
    const blastCanvas = newCanvas();
    const riskCanvas = newCanvas();
    const chartsRow = el("div", { class: "metric-grid" },
      el("div", { class: "card" }, el("h3", { text: "Blast radius 90% CI" }), chartBox(blastCanvas, true)),
      el("div", { class: "card" }, el("h3", { text: "Risk breakdown" }), chartBox(riskCanvas, true)),
    );
    target.append(chartsRow);
    const interval = blast.size_interval || [0, 0, 0];
    rangeChart(blastCanvas, { point: blast.size_point_estimate ?? 0, low: interval[0] ?? 0, high: interval[1] ?? 0, label: "Changed items" });
    barChart(riskCanvas, ["history", "churn", "problem P"], [risk.history_risk ?? 0, risk.churn_risk ?? 0, risk.estimated_problem_probability ?? 0], { horizontal: false, title: "Risk" });
    target.append(el("h3", { text: "Ranked impacted files" }));
    const list = el("div", { class: "result-stack" });
    files.forEach((item, index) => {
      const row = el("button", {
        class: "card row", type: "button", style: "width:100%;text-align:left;cursor:pointer",
        onClick: () => onSelectNode?.(item.path),
      },
        el("strong", { text: `${index + 1}. ` }),
        pathLine(item.path),
        el("span", { class: "grow" }),
        badge(pct(item.probability), "info"),
        el("span", { class: "muted", text: (item.sources || []).join(", ") || "history" }),
      );
      row.title = item.path;
      list.append(row);
    });
    target.append(list);
    if (packet.coverage?.dynamic_boundaries?.length) {
      target.append(el("div", { class: "card" },
        el("h3", { text: "Dynamic boundary warnings" }),
        ...packet.coverage.dynamic_boundaries.slice(0, 6).map((item) => el("div", { class: "row" }, el("span", { class: "mono", text: item.kind || "" }), el("span", { class: "path", title: item.path || "", text: middleTruncate(item.path || "", 44) }), el("span", { class: "muted", text: item.detail || "" }))),
      ));
    }
    if (packet.snippets?.length) {
      target.append(el("h3", { text: "Snippets" }));
      for (const snippet of packet.snippets) {
        target.append(el("div", { class: "card" }, el("span", { class: "path", title: snippet.path || "", text: middleTruncate(snippet.path || "", 54) }), el("pre", { class: "code", text: snippet.text || "" })));
      }
    }
    $("copy-llm-context").disabled = false;
    store.update({ witness: (packet.grounding?.anchors || []).map((item) => item.id).filter(Boolean) });
  }

  $("advise-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    clear($("advise-result"));
    setStatus($("advise-status"), "Running advise…");
    const payload = {
      intent: $("advise-intent").value.trim(),
      scope: $("advise-scope").value.trim() || ".",
      top_k: Number($("advise-top").value) || 5,
      llm_context: false,
      include_snippets: Boolean($("advise-snippets").checked),
      max_tokens: Number($("advise-max-tokens").value) || 2000,
    };
    try {
      const packet = await api.post("/api/advise", payload);
      lastPacket = packet;
      renderPacket(packet);
      setStatus($("advise-status"), `Advise complete for base ${String(packet.base_sha || "").slice(0, 8)}.`);
    } catch (error) {
      setStatus($("advise-status"), error.message, true);
    }
  });

  $("copy-llm-context")?.addEventListener("click", async () => {
    try {
      const payload = {
        intent: $("advise-intent").value.trim(),
        scope: $("advise-scope").value.trim() || ".",
        top_k: Number($("advise-top").value) || 5,
        llm_context: true,
        include_snippets: Boolean($("advise-snippets").checked),
        max_tokens: Number($("advise-max-tokens").value) || 2000,
      };
      const packet = await api.post("/api/advise", payload);
      const text = typeof packet.llm_context === "string" ? packet.llm_context : JSON.stringify(packet.llm_context || packet, null, 2);
      await navigator.clipboard.writeText(text);
      setStatus($("advise-status"), "Copied LLM context to clipboard.");
    } catch (error) {
      setStatus($("advise-status"), `Copy failed: ${error.message}`, true);
    }
  });
  return { renderPacket };
}
