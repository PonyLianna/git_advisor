import { el } from "./dom.js";

export function badge(text, tone = "muted", title = "") {
  return el("span", { class: `badge badge-${tone}`, title } , text);
}

export function metricCard(title, value, hint = "") {
  return el("div", { class: "metric" },
    el("span", { class: "muted", text: title }),
    el("strong", { text: value }),
    hint ? el("small", { class: "muted", text: hint }) : null,
  );
}

export function verdictBanner(verdict, detail = "") {
  const tone = String(verdict || "").toLowerCase();
  const cls = tone === "pass" || tone === "certified_safe" ? "pass"
    : tone.includes("block") || tone.includes("rejected") ? "block"
    : tone === "warn" || tone.includes("warn") ? "warn" : "";
  return el("div", { class: `verdict ${cls}` },
    el("strong", { text: String(verdict || "—") }),
    detail ? el("div", { class: "muted", text: detail }) : null,
  );
}

export function emptyState(title, description = "") {
  return el("div", { class: "empty" }, el("strong", { text: title }), description ? el("div", { text: description }) : null);
}

export function copyButton(label, getText) {
  const button = el("button", { class: "button small", type: "button", text: label });
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(getText());
      const original = button.textContent;
      button.textContent = "Copied";
      setTimeout(() => { button.textContent = original; }, 1200);
    } catch (error) {
      button.textContent = `Copy failed: ${error.message}`;
    }
  });
  return button;
}

export function statusLine() {
  return el("p", { class: "status", role: "status", "aria-live": "polite" });
}

export function chartBadge(value, suffix = "") {
  const text = value === null || value === undefined ? "—" : `${value}${suffix}`;
  return el("span", { class: "mono", text });
}
