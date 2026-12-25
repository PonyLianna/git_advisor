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
                const scope = $("audit-scope").value.trim() || ".";
                const started = await api.post("/api/verify-refactor", { candidate_id: candidate.id, scope, async: true });
                let job = started;
                let progress = el("span", { class: "muted", text: "Verification queued…" });
                clear(resultBox);
                resultBox.append(progress);
                const deadline = Date.now() + 180000;
                while (job.status === "running" && Date.now() < deadline) {
                  await new Promise((resolve) => setTimeout(resolve, 350));
                  job = await api.get("/api/status");
                  progress.textContent = `Verification running (${job.kind || "verify-refactor"})…`;
                }
                const result = job.result || job;
                clear(resultBox);
                if (job.status === "failed") {
                  resultBox.append(el("div", { class: "banner", text: job.error || "Verification failed." }));
                } else {
                  resultBox.append(el("div", { class: "row" },
                    verdictBanner(result.verdict, result.reason || result.summary || ""),
                    result.provenance ? badge(result.provenance, result.provenance === "repair_converged" ? "warn" : "ok") : null,
                  ));
                  if (result.applied_edits) resultBox.append(el("span", { class: "muted", text: `${Array.isArray(result.applied_edits) ? result.applied_edits.length : result.applied_edits} edit(s) applied in isolated sandbox` }));
                }
                await renderHistory();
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

  async function renderHistory() {
    const box = $("audit-history");
    if (!box) return;
    clear(box);
    try {
      const history = await api.get("/api/verifications", { limit: 20 });
      const items = history.items || [];
      if (!items.length) {
        box.append(emptyState("No verification history", "Run Verify in sandbox to record provenance and verdicts."));
        return;
      }
      const aggregates = [
        `verdicts: ${Object.entries(history.by_verdict || {}).map(([k, v]) => `${k}=${v}`).join(" · ") || "—"}`,
        `provenance: ${Object.entries(history.by_provenance || {}).map(([k, v]) => `${k}=${v}`).join(" · ") || "—"}`,
        `stages: ${Object.entries(history.by_stage || {}).map(([k, v]) => `${k}=${v}`).join(" · ") || "—"}`,
      ];
      box.append(el("p", { class: "muted mono", text: aggregates.join("  |  ") }));
      for (const item of items) {
        const stage = item.stage || (item.provenance === "repair_converged" ? "repair" : (String(item.provenance || "").startsWith("witness:") ? "witness" : "base"));
        const tone = String(item.verdict || "").includes("CERTIFIED") ? "ok" : (String(item.verdict || "").includes("REJECT") ? "danger" : "warn");
        box.append(el("div", { class: "card" },
          el("div", { class: "row" },
            badge(item.verdict || "—", tone),
            item.provenance ? badge(item.provenance, item.provenance === "repair_converged" ? "warn" : "info") : null,
            badge(stage, "muted"),
            el("span", { class: "grow mono", text: String(item.candidate_id || item.verification_id || "").slice(0, 18) }),
            el("span", { class: "muted", text: String(item.recorded_at || "").replace("T", " ").slice(0, 19) }),
          ),
          el("div", { class: "muted", text: `${item.kind || ""} · ${item.intent || item.reason || ""}` }),
        ));
      }
    } catch (error) {
      box.append(el("div", { class: "banner", text: error.message }));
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
  renderHistory();
  return { run, renderHistory, setCandidate: (id) => { if ($("tests-candidate")) $("tests-candidate").value = id; } };
}
