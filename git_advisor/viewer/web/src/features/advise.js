import { api } from "../api/client.js";
import { badge, copyButton, metricCard, statusLine } from "../components/feedback.js";
import { barChart, chartBox, newCanvas, pathLine, rangeChart } from "../components/data.js";
import { codeViewer } from "../components/codeViewer.js";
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

  function renderOod(packet) {
    const gate = packet.confidence_gate || {};
    const ood = gate.ood_geometry || packet.ood_geometry || null;
    store.update({ ood, confidenceGate: gate });
    const box = $("advise-ood");
    if (!box) return;
    clear(box);
    if (!ood) {
      box.append(el("span", { class: "muted", text: "OOD geometry unavailable (insufficient snapshot history)." }));
      return;
    }
    const isOod = Boolean(ood.is_ood);
    const scaleMax = Math.max(Number(ood.threshold || 1) * 1.4, Number(ood.distance || 0) * 1.1, 0.01);
    const distPct = Math.max(2, Math.min(100, Number(ood.distance || 0) / scaleMax * 100));
    const thrPct = Math.max(2, Math.min(100, Number(ood.threshold || 0) / scaleMax * 100));
    box.append(el("div", { class: "row" },
      el("strong", { class: "grow", text: "OOD geometry" }),
      badge(ood.calibrated === false ? "Warmup" : (isOod ? "OOD · abstain" : "In-Distribution"), isOod ? "warn" : "ok"),
    ));
    box.append(el("div", { class: "row mono", style: "margin-top:6px" },
      el("span", { text: `distance ${ood.distance ?? "—"}` }),
      el("span", { class: "muted", text: `/ threshold ${ood.threshold ?? "—"}` }),
      el("span", { class: "grow" }),
      el("span", { class: "muted", text: `EIG ${ood.eig ?? "—"} / ${ood.eig_threshold ?? "—"} · alpha ${ood.alpha ?? "—"}` }),
    ));
    const bar = el("div", { style: "position:relative;height:10px;border-radius:6px;background:var(--border);overflow:hidden;margin:8px 0" });
    bar.append(el("div", { style: `position:absolute;left:0;top:0;bottom:0;width:${distPct}%;background:${isOod ? "var(--warn,#e8b54a)" : "var(--ok,#45c98a)"}` }));
    bar.append(el("div", { style: `position:absolute;left:${thrPct}%;top:-3px;bottom:-3px;width:2px;background:var(--text,#e7edf5)`, title: "threshold" }));
    box.append(bar);
    const reasons = gate.reasons || [];
    if (reasons.length) box.append(el("div", { class: "muted", text: `abstention reasons: ${reasons.join(", ")}` }));
  }

  function renderCrossRepo(packet) {
    const box = $("advise-cross-repo");
    if (!box) return;
    clear(box);
    const workspace = store.state.workspace || "";
    box.append(el("div", { class: "row" },
      el("strong", { class: "grow", text: "Cross-Repo Blast Radius" }),
      el("button", {
        class: "button small", type: "button", text: "Check federated workspace", disabled: !workspace,
        onClick: async () => {
          clear(box);
          box.append(el("p", { class: "muted", text: "Querying federated workspace…" }));
          try {
            const result = await api.post("/api/explore", {
              query: packet.intent || $("advise-intent")?.value || "",
              scope: $("advise-scope")?.value?.trim() || ".",
              workspace, max_tokens: 2000,
            });
            clear(box);
            const federation = result.federation || result.cross_repo || {};
            const items = federation.databases || federation.imports || result.databases || [];
            box.append(el("strong", { text: "Cross-Repo Blast Radius" }),
              el("div", { class: "muted", text: `workspace: ${workspace}` }),
              ...(items.length ? items.slice(0, 12).map((item) => el("div", { class: "mono muted", text: typeof item === "string" ? item : JSON.stringify(item) }))
                : [el("div", { class: "muted", text: "No cross-repo import edges reported." })]));
          } catch (error) {
            clear(box);
            box.append(el("div", { class: "banner", text: error.message }));
          }
        },
      }),
    ));
    box.append(el("p", { class: "muted", text: workspace ? `workspace: ${workspace}` : "Connect a workspace to inspect federated impact." }));
  }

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
        target.append(el("div", { class: "card" },
          el("span", { class: "path", title: snippet.path || "", text: middleTruncate(snippet.path || "", 54) }),
          codeViewer(snippet.text || "", { startLine: snippet.start_line || snippet.line || 1, title: snippet.path || "" })));
      }
    }
    renderOod(packet);
    renderCrossRepo(packet);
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
      let text = "";
      const cached = lastPacket?.llm_context;
      if (cached) {
        text = typeof cached === "string" ? cached : JSON.stringify(cached, null, 2);
      } else if (lastPacket) {
        const compact = {
          schema: "llm-advisory-context-v1",
          base: String(lastPacket.base_sha || "").slice(0, 12),
          intent: lastPacket.intent,
          gate: {
            status: lastPacket.confidence_gate?.status,
            reasons: lastPacket.confidence_gate?.reasons || [],
            ood: lastPacket.confidence_gate?.ood_geometry ? {
              d: lastPacket.confidence_gate.ood_geometry.distance,
              thr: lastPacket.confidence_gate.ood_geometry.threshold,
            } : undefined,
          },
          files: (lastPacket.impact?.files || []).slice(0, 12).map((item) => ({
            path: item.path, p: item.probability, why: item.sources || [],
          })),
        };
        text = JSON.stringify(compact, null, 2);
      } else {
        const payload = {
          intent: $("advise-intent").value.trim(),
          scope: $("advise-scope").value.trim() || ".",
          top_k: Number($("advise-top").value) || 5,
          llm_context: true,
          include_snippets: Boolean($("advise-snippets").checked),
          max_tokens: Number($("advise-max-tokens").value) || 2000,
        };
        const packet = await api.post("/api/advise", payload);
        lastPacket = packet;
        text = typeof packet.llm_context === "string" ? packet.llm_context : JSON.stringify(packet.llm_context || packet, null, 2);
      }
      await navigator.clipboard.writeText(text);
      setStatus($("advise-status"), lastPacket?.llm_context ? "Copied LLM context to clipboard." : "Copied compact advisory context to clipboard.");
    } catch (error) {
      setStatus($("advise-status"), `Copy failed: ${error.message}`, true);
    }
  });
  return { renderPacket };
}
