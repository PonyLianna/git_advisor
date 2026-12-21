import { api } from "../api/client.js";
import { badge, emptyState, verdictBanner } from "../components/feedback.js";
import { barChart, chartBox, newCanvas, pathLine } from "../components/data.js";
import { clear, el, setStatus } from "../components/dom.js";

export function initAuditFeature(store, { onUseCandidate, onShowGraph } = {}) {
  const $ = (id) => document.getElementById(id);
  let lastPlan = null;
  let activeKind = "all";

  function candidates() {
    const list = lastPlan?.candidates || [];
    return activeKind === "all" ? list : list.filter((item) => item.kind === activeKind);
  }

  function renderCandidates() {
    const target = $("audit-candidates");
    clear(target);
    const items = candidates();
    if (!items.length) {
      target.append(emptyState("No candidates", "Run optimize-structure or adjust the filter."));
      return;
    }
    for (const candidate of items) {
      const details = candidate.details || {};
      const files = candidate.touched_files || details.touched_files || [];
      const card = el("article", { class: "card" },
        el("div", { class: "row" },
          badge(candidate.id, "info"),
          badge(candidate.kind, "muted"),
          el("strong", { class: "grow", text: candidate.intent || candidate.kind }),
          el("span", { class: "mono", text: candidate.predictive_rank || candidate.rank ? `#${candidate.predictive_rank || candidate.rank}` : "" }),
        ),
        ...files.slice(0, 8).map((path) => pathLine(path)),
        el("div", { class: "toolbar", style: "margin-top:8px" },
          el("button", {
            type: "button", class: "button small primary", text: "Verify in sandbox",
            onClick: async (event) => {
              const button = event.currentTarget;
              button.disabled = true;
              const resultBox = el("div");
              card.append(resultBox);
              try {
                const result = await api.post("/api/verify-refactor", { candidate_id: candidate.id, scope: $("audit-scope").value.trim() || "." });
                clear(resultBox);
                resultBox.append(verdictBanner(result.verdict, result.reason || result.summary || ""));
                if (result.applied_edits) resultBox.append(el("span", { class: "muted", text: `${result.applied_edits} edit(s) applied in isolated sandbox` }));
              } catch (error) {
                clear(resultBox);
                resultBox.append(el("div", { class: "banner", text: error.message }));
              } finally {
                button.disabled = false;
              }
            },
          }),
          el("button", { type: "button", class: "button small", text: "Use in Smart Test Selector", onClick: () => onUseCandidate?.(candidate.id) }),
          el("button", { type: "button", class: "button small", text: "Show on graph", onClick: () => onShowGraph?.(candidate.id, files) }),
        ),
      );
      target.append(card);
    }
  }

  async function run() {
    setStatus($("audit-status"), "Running structural audit…");
    $("audit-run").disabled = true;
    try {
      const plan = await api.post("/api/optimize-structure", {
        scope: $("audit-scope").value.trim() || ".",
        limit: Math.max(1, Math.min(30, Number($("audit-limit").value) || 10)),
        llm_context: false,
      });
      lastPlan = plan;
      $("audit-export").disabled = false;
      const items = plan.candidates || [];
      const counts = {};
      for (const item of items) counts[item.kind] = (counts[item.kind] || 0) + 1;
      const summary = $("audit-summary");
      clear(summary);
      summary.append(
        el("div", { class: "metric" }, el("span", { class: "muted", text: "Candidates" }), el("strong", { text: String(items.length) })),
        el("div", { class: "metric" }, el("span", { class: "muted", text: "Base revision" }), el("strong", { class: "mono", style: "font-size:14px", text: String(plan.base_sha || "").slice(0, 12) })),
        el("div", { class: "metric" }, el("span", { class: "muted", text: "Kinds" }), el("strong", { style: "font-size:14px", text: Object.entries(counts).map(([k, v]) => `${k}: ${v}`).join(" · ") || "—" })),
      );
      summary.append(el("div", { class: "card", style: "grid-column:1/-1" }, el("div", { class: "chart-wrap short" }, newCanvas())));
      const canvas = summary.querySelector("canvas");
      barChart(canvas, Object.keys(counts), Object.values(counts), { horizontal: false, title: "Candidates by kind" });
      renderCandidates();
      setStatus($("audit-status"), `Audit complete: ${items.length} candidate(s).`);
    } catch (error) {
      setStatus($("audit-status"), error.message, true);
    } finally {
      $("audit-run").disabled = false;
    }
  }

  $("audit-run")?.addEventListener("click", run);
  $("audit-export")?.addEventListener("click", () => {
    if (!lastPlan) return;
    const blob = new Blob([JSON.stringify(lastPlan, null, 2)], { type: "application/json" });
    const link = el("a", { href: URL.createObjectURL(blob), download: "structure-optimization.json" });
    link.click();
    URL.revokeObjectURL(link.href);
  });
  for (const chip of document.querySelectorAll(".filter-chip")) {
    chip.addEventListener("click", () => {
      activeKind = chip.dataset.kind || "all";
      document.querySelectorAll(".filter-chip").forEach((item) => item.classList.toggle("primary", item === chip));
      renderCandidates();
    });
  }
  return { run, setCandidate: (id) => { if ($("tests-candidate")) $("tests-candidate").value = id; } };
}
